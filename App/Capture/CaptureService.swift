import AVFoundation
import CoreGraphics
import CoreMedia
import Dispatch
import Foundation
import os
import UniformTypeIdentifiers

/// Bridges the actor-isolated `AVCaptureSession` to the main-actor preview layer.
/// `AVCaptureVideoPreviewLayer.session` is documented thread-safe to bind once from UI.
private final class DefaultPreviewSource: PreviewSource, @unchecked Sendable {
    private let session: AVCaptureSession

    init(session: AVCaptureSession) {
        self.session = session
    }

    @MainActor
    func connect(to target: any PreviewTarget) {
        target.setSession(session)
    }
}

/// Owns `AVCaptureSession` and all AVFoundation capture objects on a dedicated serial queue
/// via a custom actor executor (Apple AVCam Swift 6 pattern).
actor CaptureService {
    private let sessionQueue = DispatchSerialQueue(label: "dev.btuckerc.glasswork.capture.session")

    nonisolated var unownedExecutor: UnownedSerialExecutor {
        sessionQueue.asUnownedSerialExecutor()
    }

    private let session: AVCaptureSession
    nonisolated let previewSource: any PreviewSource
    nonisolated let events: AsyncStream<CaptureEvent>
    private let eventContinuation: AsyncStream<CaptureEvent>.Continuation

    private let photoOutput = AVCapturePhotoOutput()
    private var videoDeviceInput: AVCaptureDeviceInput?
    private var activeDevice: AVCaptureDevice?
    private var rotationCoordinator: AVCaptureDevice.RotationCoordinator?
    private var readinessCoordinator: AVCapturePhotoOutputReadinessCoordinator?
    private var readinessDelegate: ReadinessDelegateProxy?
    private var controlsDelegate: ControlsDelegateProxy?

    private var configuredMaxPhotoDimensions = CMVideoDimensions(width: 0, height: 0)
    private var availableLensSteps: [CaptureLensStep] = []
    private var displayZoomMultiplier: CGFloat = 1.0
    private var minimumAllowedRawZoom: CGFloat = 1.0
    private var isConfigured = false
    private var wantsRunning = false
    private var lastLifecycleVersion: UInt64 = 0
    private var isProRAWActive = false
    private var activeFormatBadge: CaptureFormatBadge = .heic

    private var activePhotoProcessors: [Int64: PhotoCaptureProcessor] = [:]
    private var systemPressureObservation: NSKeyValueObservation?
    private var zoomObservation: NSKeyValueObservation?
    private var notificationTokens: [any NSObjectProtocol] = []

    init() {
        let captureSession = AVCaptureSession()
        self.session = captureSession
        self.previewSource = DefaultPreviewSource(session: captureSession)
        let (stream, continuation) = AsyncStream.makeStream(of: CaptureEvent.self)
        self.events = stream
        self.eventContinuation = continuation
    }

    /// Checks whether a back video camera exists on this device (always `false` on Simulator).
    nonisolated static func isCameraHardwareAvailable() -> Bool {
        #if targetEnvironment(simulator)
        return false
        #else
        return discoverBestBackCamera() != nil
        #endif
    }

    private nonisolated static func discoverBestBackCamera() -> AVCaptureDevice? {
        if let triple = AVCaptureDevice.default(.builtInTripleCamera, for: .video, position: .back) {
            return triple
        }
        if let dualWide = AVCaptureDevice.default(.builtInDualWideCamera, for: .video, position: .back) {
            return dualWide
        }
        return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
    }

    // MARK: - Session Lifecycle

    /// Updates the explicit desired running state on `sessionQueue`, stopping the session
    /// immediately if `desired` is `false`. Monotonic `version` prevents stale tasks from
    /// overriding a newer stop, background, handoff, or Close transition.
    func updateWantsRunning(_ desired: Bool, version: UInt64) {
        guard version >= lastLifecycleVersion else { return }
        lastLifecycleVersion = version
        wantsRunning = desired
        if !desired, session.isRunning {
            session.stopRunning()
            eventContinuation.yield(.readinessChanged(isReady: false))
        }
    }

    /// Configures the capture session (once) and starts running only if `wantsRunning` is still
    /// `true` on `sessionQueue`. Returns `nil` when superseded by a newer stop/background/dismiss.
    func configureAndStart(version: UInt64) throws -> CaptureSessionConfiguration? {
        #if targetEnvironment(simulator)
        throw CaptureError.cameraUnavailable
        #else
        guard version >= lastLifecycleVersion else { return nil }
        lastLifecycleVersion = version
        guard wantsRunning else { return nil }

        if !isConfigured {
            try configureSession()
        }

        guard wantsRunning else { return nil }

        if !session.isRunning {
            session.startRunning()
        }

        emitReadiness()

        if let device = activeDevice {
            let level = Self.mapPressureLevel(device.systemPressureState.level)
            eventContinuation.yield(.pressureChanged(level))
        }

        let currentDisplayZoom = currentDisplayZoomFactor()
        return CaptureSessionConfiguration(
            availableLensSteps: availableLensSteps,
            displayZoomFactor: currentDisplayZoom,
            formatBadge: activeFormatBadge,
            isProRAWEnabled: isProRAWActive
        )
        #endif
    }

    /// Stops the capture session synchronously on `sessionQueue` and clears `wantsRunning` so ISP
    /// buffers are reclaimed and no background/interruption/reset path can restart it.
    func stopRunning(version: UInt64? = nil) {
        if let version {
            guard version >= lastLifecycleVersion else { return }
            lastLifecycleVersion = version
        }
        wantsRunning = false
        if session.isRunning {
            session.stopRunning()
        }
        eventContinuation.yield(.readinessChanged(isReady: false))
    }

    /// Restarts an already-configured session on `sessionQueue` only when `wantsRunning` is `true`
    /// (foreground activation, interruption end, and media-services-reset recovery).
    func restartIfConfigured() {
        guard wantsRunning, isConfigured else { return }
        if !session.isRunning {
            session.startRunning()
        }
        emitReadiness()
    }

    /// Stops the session, clears `wantsRunning`, and releases KVO/Notification observers.
    func tearDown(version: UInt64? = nil) {
        stopRunning(version: version)
        removeObservers()
    }

    private func emitReadiness() {
        if let readiness = readinessCoordinator {
            eventContinuation.yield(.readinessChanged(isReady: readiness.captureReadiness == .ready))
        } else {
            eventContinuation.yield(.readinessChanged(isReady: session.isRunning))
        }
    }

    // MARK: - Zoom Control

    func setZoom(to step: CaptureLensStep) throws -> CGFloat {
        guard let device = activeDevice else {
            throw CaptureError.cameraUnavailable
        }
        let maxRaw = min(device.activeFormat.videoMaxZoomFactor, device.maxAvailableVideoZoomFactor)
        let clampedRaw = min(max(step.rawZoomFactor, minimumAllowedRawZoom), maxRaw)
        do {
            try device.lockForConfiguration()
            device.videoZoomFactor = clampedRaw
            device.unlockForConfiguration()
        } catch {
            throw CaptureError.configurationFailed(error.localizedDescription)
        }
        return currentDisplayZoomFactor()
    }

    // MARK: - Photo Capture

    func capturePhoto() async throws -> CapturedPhoto {
        #if targetEnvironment(simulator)
        throw CaptureError.cameraUnavailable
        #else
        guard session.isRunning else {
            throw CaptureError.sessionNotRunning
        }

        if let connection = photoOutput.connection(with: .video),
           let coordinator = rotationCoordinator
        {
            let angle = coordinator.videoRotationAngleForHorizonLevelCapture
            if connection.isVideoRotationAngleSupported(angle) {
                connection.videoRotationAngle = angle
            }
        }

        let (settings, expectedType) = makePhotoSettings()
        let uniqueID = settings.uniqueID

        return try await withCheckedThrowingContinuation { continuation in
            let processor = PhotoCaptureProcessor(
                expectedType: expectedType,
                continuation: continuation,
                onDidFinish: { [weak self] finishedID in
                    Task { [weak self] in
                        await self?.finishCaptureTracking(for: finishedID)
                    }
                }
            )
            self.activePhotoProcessors[uniqueID] = processor
            self.readinessCoordinator?.startTrackingCaptureRequest(using: settings)
            self.photoOutput.capturePhoto(with: settings, delegate: processor)
        }
        #endif
    }

    private func finishCaptureTracking(for uniqueID: Int64) {
        activePhotoProcessors.removeValue(forKey: uniqueID)
        readinessCoordinator?.stopTrackingCaptureRequest(using: uniqueID)
    }

    // MARK: - Private Configuration

    private func configureSession() throws {
        guard let device = Self.discoverBestBackCamera() else {
            throw CaptureError.cameraUnavailable
        }

        let videoInput: AVCaptureDeviceInput
        do {
            videoInput = try AVCaptureDeviceInput(device: device)
        } catch {
            throw CaptureError.configurationFailed(error.localizedDescription)
        }

        // Configure inside an explicit begin/commit pair that completes before `startRunning()`.
        session.beginConfiguration()
        do {
            session.sessionPreset = .photo

            guard session.canAddInput(videoInput) else {
                throw CaptureError.configurationFailed("Cannot add camera input to session.")
            }
            session.addInput(videoInput)
            self.videoDeviceInput = videoInput
            self.activeDevice = device

            guard session.canAddOutput(photoOutput) else {
                throw CaptureError.configurationFailed("Cannot add photo output to session.")
            }
            session.addOutput(photoOutput)

            // Match 12 MP maxPhotoDimensions from activeFormat.supportedMaxPhotoDimensions.
            let targetDims = Self.selectTwelveMegapixelDimensions(
                from: device.activeFormat.supportedMaxPhotoDimensions
            )
            if targetDims.width > 0 && targetDims.height > 0 {
                photoOutput.maxPhotoDimensions = targetDims
                self.configuredMaxPhotoDimensions = targetDims
            }

            photoOutput.maxPhotoQualityPrioritization = .balanced

            // Enable Apple ProRAW BEFORE `startRunning()` when supported; else fall back to HEIC.
            if photoOutput.isAppleProRAWSupported {
                photoOutput.isAppleProRAWEnabled = true
                self.isProRAWActive = true
                self.activeFormatBadge = .proRAW12MP
            } else {
                self.isProRAWActive = false
                self.activeFormatBadge = photoOutput.availablePhotoCodecTypes.contains(.hevc) ? .heic : .jpeg
            }

            // Disable deferred photo delivery so we receive complete in-memory DNG/HEIC bytes directly.
            if photoOutput.isAutoDeferredPhotoDeliverySupported {
                photoOutput.isAutoDeferredPhotoDeliveryEnabled = false
            }

            if photoOutput.isResponsiveCaptureSupported {
                photoOutput.isResponsiveCaptureEnabled = true
            }
            if photoOutput.isZeroShutterLagSupported {
                photoOutput.isZeroShutterLagEnabled = true
            }

            // iOS 26 deferred start: bring up live preview before photo pipeline finishes warming.
            if photoOutput.isDeferredStartSupported {
                photoOutput.isDeferredStartEnabled = true
            }
            session.automaticallyRunsDeferredStart = true

            // Camera Control zoom slider when hardware controls are supported.
            if session.supportsControls {
                for existing in session.controls {
                    session.removeControl(existing)
                }
                let zoomSlider = AVCaptureSystemZoomSlider(device: device)
                if session.canAddControl(zoomSlider) {
                    session.addControl(zoomSlider)
                }
                let continuation = eventContinuation
                let controlsProxy = ControlsDelegateProxy { isFullscreen in
                    continuation.yield(.controlsFullscreenChanged(isFullscreen))
                }
                self.controlsDelegate = controlsProxy
                session.setControlsDelegate(controlsProxy, queue: sessionQueue)
            }
        } catch {
            session.commitConfiguration()
            throw error
        }
        session.commitConfiguration()

        // Compute dynamic 1× / 2× / 4× / 8× lens steps (no 0.5×) from device multiplier & switch-overs.
        let (steps, multiplier, minRaw1x) = Self.buildLensSteps(for: device)
        self.availableLensSteps = steps
        self.displayZoomMultiplier = multiplier
        self.minimumAllowedRawZoom = minRaw1x

        // Start cleanly at 1× (Wide lens on triple/dual-wide cameras, never 0.5× Ultra Wide).
        if let oneX = steps.first {
            do {
                try device.lockForConfiguration()
                let maxRaw = min(device.activeFormat.videoMaxZoomFactor, device.maxAvailableVideoZoomFactor)
                device.videoZoomFactor = min(max(oneX.rawZoomFactor, device.minAvailableVideoZoomFactor), maxRaw)
                device.unlockForConfiguration()
            } catch {
                // Non-fatal: keep default zoom if lock fails transiently.
            }
        }

        self.rotationCoordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)

        let readiness = AVCapturePhotoOutputReadinessCoordinator(photoOutput: photoOutput)
        let continuation = eventContinuation
        let readinessProxy = ReadinessDelegateProxy { isReady in
            continuation.yield(.readinessChanged(isReady: isReady))
        }
        readiness.delegate = readinessProxy
        self.readinessCoordinator = readiness
        self.readinessDelegate = readinessProxy

        installObservers(for: device)
        self.isConfigured = true
    }

    private func makePhotoSettings() -> (AVCapturePhotoSettings, UTType) {
        let settings: AVCapturePhotoSettings
        let expectedType: UTType

        if photoOutput.isAppleProRAWEnabled,
           let rawFormat = photoOutput.availableRawPhotoPixelFormatTypes.first(where: {
               AVCapturePhotoOutput.isAppleProRAWPixelFormat($0)
           })
        {
            settings = AVCapturePhotoSettings(rawPixelFormatType: rawFormat)
            expectedType = .dng
        } else if photoOutput.availablePhotoCodecTypes.contains(.hevc) {
            settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
            expectedType = .heic
        } else {
            settings = AVCapturePhotoSettings()
            expectedType = .jpeg
        }

        if configuredMaxPhotoDimensions.width > 0 && configuredMaxPhotoDimensions.height > 0 {
            settings.maxPhotoDimensions = configuredMaxPhotoDimensions
        }
        settings.photoQualityPrioritization = .balanced
        return (settings, expectedType)
    }

    private func currentDisplayZoomFactor() -> CGFloat {
        guard let device = activeDevice else { return 1.0 }
        let multiplier = device.displayVideoZoomFactorMultiplier > 0
            ? device.displayVideoZoomFactorMultiplier
            : displayZoomMultiplier
        return max(device.videoZoomFactor * multiplier, 0.25)
    }

    // MARK: - Observers (Thermal Pressure, Zoom, Interruptions, Runtime Errors)

    private func installObservers(for device: AVCaptureDevice) {
        removeObservers()
        let continuation = eventContinuation

        systemPressureObservation = device.observe(\.systemPressureState, options: [.initial, .new]) { observedDevice, _ in
            let level = Self.mapPressureLevel(observedDevice.systemPressureState.level)
            continuation.yield(.pressureChanged(level))
        }

        zoomObservation = device.observe(\.videoZoomFactor, options: [.initial, .new]) { observedDevice, _ in
            let mult = observedDevice.displayVideoZoomFactorMultiplier
            let effectiveMult = mult > 0 ? mult : 1.0
            let displayZoom = observedDevice.videoZoomFactor * effectiveMult
            continuation.yield(.zoomChanged(displayZoom: displayZoom))
        }

        let center = NotificationCenter.default

        let interruptedToken = center.addObserver(
            forName: AVCaptureSession.wasInterruptedNotification,
            object: session,
            queue: nil
        ) { notification in
            let reasonText = Self.describeInterruption(from: notification)
            continuation.yield(.interruptionChanged(.interrupted(reason: reasonText)))
        }

        let endedToken = center.addObserver(
            forName: AVCaptureSession.interruptionEndedNotification,
            object: session,
            queue: nil
        ) { [weak self] _ in
            continuation.yield(.interruptionChanged(.none))
            Task { [weak self] in
                await self?.restartIfConfigured()
            }
        }

        let runtimeErrorToken = center.addObserver(
            forName: AVCaptureSession.runtimeErrorNotification,
            object: session,
            queue: nil
        ) { [weak self] notification in
            let error = notification.userInfo?[AVCaptureSessionErrorKey] as? Error
            let message = error?.localizedDescription ?? "Camera session encountered an error."
            let isMediaReset = (error as? AVError)?.code == .mediaServicesWereReset
            continuation.yield(.sessionRuntimeError(message))
            if isMediaReset {
                Task { [weak self] in
                    await self?.restartIfConfigured()
                }
            }
        }

        notificationTokens = [interruptedToken, endedToken, runtimeErrorToken]
    }

    private func removeObservers() {
        systemPressureObservation?.invalidate()
        systemPressureObservation = nil
        zoomObservation?.invalidate()
        zoomObservation = nil
        let center = NotificationCenter.default
        for token in notificationTokens {
            center.removeObserver(token)
        }
        notificationTokens.removeAll()
    }

    // MARK: - Dynamic Zoom & Dimension Helpers

    /// Picks the best 12 MP resolution (<= 13 MP, e.g. 4032×3024) from `supportedMaxPhotoDimensions`.
    private nonisolated static func selectTwelveMegapixelDimensions(
        from supported: [CMVideoDimensions]
    ) -> CMVideoDimensions {
        guard !supported.isEmpty else {
            return CMVideoDimensions(width: 0, height: 0)
        }
        let twelveMPCeiling: Int64 = 13_000_000
        func pixelCount(_ dims: CMVideoDimensions) -> Int64 {
            Int64(dims.width) * Int64(dims.height)
        }

        let candidates = supported.filter { pixelCount($0) <= twelveMPCeiling }
        if let best12MP = candidates.max(by: { pixelCount($0) < pixelCount($1) }) {
            return best12MP
        }
        return supported.min(by: { pixelCount($0) < pixelCount($1) }) ?? supported[0]
    }

    /// Maps target display zooms (1×, 2×, 4×, 8×) to raw `videoZoomFactor` values using
    /// `displayVideoZoomFactorMultiplier` and `virtualDeviceSwitchOverVideoZoomFactors` (no hard-coded raw values).
    private nonisolated static func buildLensSteps(
        for device: AVCaptureDevice
    ) -> (steps: [CaptureLensStep], multiplier: CGFloat, minRaw1x: CGFloat) {
        let rawMultiplier = device.displayVideoZoomFactorMultiplier
        let multiplier: CGFloat = rawMultiplier > 0 ? rawMultiplier : 1.0
        let switchOvers = device.virtualDeviceSwitchOverVideoZoomFactors.map { CGFloat($0.doubleValue) }
        let hasUltraWideFirst = device.constituentDevices.first?.deviceType == .builtInUltraWideCamera

        let minRawDevice = device.minAvailableVideoZoomFactor
        let maxRawDevice = min(device.activeFormat.videoMaxZoomFactor, device.maxAvailableVideoZoomFactor)
        let minRaw1x = (hasUltraWideFirst ? switchOvers.first : nil)
            ?? max(minRawDevice, 1.0 / multiplier)

        var steps: [CaptureLensStep] = []
        for target in CaptureLensStep.targetDisplayZooms {
            let displayTarget = CGFloat(target)
            var raw = displayTarget / multiplier

            if target == 1 {
                raw = max(raw, minRaw1x)
            } else if let opticalSwitch = switchOvers.first(where: {
                abs($0 * multiplier - displayTarget) < 0.08
            }) {
                // Snap directly onto the virtual device's optical switch-over factor (e.g. 4× Telephoto).
                raw = opticalSwitch
            }

            if raw <= maxRawDevice + 1e-4 {
                let clamped = min(max(raw, minRaw1x), maxRawDevice)
                steps.append(
                    CaptureLensStep(
                        displayZoom: displayTarget,
                        rawZoomFactor: clamped,
                        label: "\(target)×"
                    )
                )
            }
        }

        if steps.isEmpty {
            steps.append(
                CaptureLensStep(
                    displayZoom: 1.0,
                    rawZoomFactor: min(max(minRaw1x, minRawDevice), maxRawDevice),
                    label: "1×"
                )
            )
        }

        return (steps, multiplier, minRaw1x)
    }

    private nonisolated static func mapPressureLevel(
        _ level: AVCaptureDevice.SystemPressureState.Level
    ) -> CaptureSystemPressureLevel {
        switch level {
        case .nominal:
            return .nominal
        case .fair:
            return .fair
        case .serious:
            return .serious
        case .critical:
            return .critical
        case .shutdown:
            return .shutdown
        default:
            return .nominal
        }
    }

    private nonisolated static func describeInterruption(from notification: Notification) -> String {
        guard let rawReason = notification.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int,
              let reason = AVCaptureSession.InterruptionReason(rawValue: rawReason)
        else {
            return "Camera paused."
        }
        switch reason {
        case .videoDeviceNotAvailableInBackground:
            return "Camera paused while in background."
        case .videoDeviceInUseByAnotherClient:
            return "Camera is in use by another app."
        case .videoDeviceNotAvailableWithMultipleForegroundApps:
            return "Camera unavailable in multitasking view."
        case .videoDeviceNotAvailableDueToSystemPressure:
            return "Camera paused until device cools down."
        case .audioDeviceInUseByAnotherClient:
            return "Camera session interrupted."
        @unknown default:
            return "Camera paused."
        }
    }
}

// MARK: - Delegate Bridges (Swift 6 Strict Concurrency)

/// Bridges `AVCapturePhotoCaptureDelegate` callbacks into a `CheckedContinuation`, copying
/// `Data` (Sendable) inside the callback and retaining no AVFoundation objects past `didFinishCaptureFor`.
private final class PhotoCaptureProcessor: NSObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {
    private struct State {
        var photoData: Data?
        var resolvedType: UTType
        var error: (any Error)?
        var continuation: CheckedContinuation<CapturedPhoto, any Error>?
    }

    private let lock: OSAllocatedUnfairLock<State>
    private let onDidFinish: @Sendable (Int64) -> Void

    init(
        expectedType: UTType,
        continuation: CheckedContinuation<CapturedPhoto, any Error>,
        onDidFinish: @escaping @Sendable (Int64) -> Void
    ) {
        self.lock = OSAllocatedUnfairLock(
            initialState: State(
                photoData: nil,
                resolvedType: expectedType,
                error: nil,
                continuation: continuation
            )
        )
        self.onDidFinish = onDidFinish
        super.init()
    }

    deinit {
        let pending = lock.withLock { state -> CheckedContinuation<CapturedPhoto, any Error>? in
            let c = state.continuation
            state.continuation = nil
            return c
        }
        pending?.resume(throwing: CaptureError.captureCancelled)
    }

    nonisolated func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: (any Error)?
    ) {
        if let error {
            lock.withLock { state in
                state.error = error
            }
            return
        }

        // Copy Sendable bytes immediately inside the delegate callback before crossing actors.
        let fileData = photo.fileDataRepresentation()
        let isRaw = photo.isRawPhoto

        lock.withLock { state in
            guard let fileData else {
                if state.photoData == nil {
                    state.error = CaptureError.noPhotoData
                }
                return
            }
            // Prefer the RAW payload if both RAW and processed callbacks ever occur.
            if isRaw || state.photoData == nil {
                state.photoData = fileData
                state.resolvedType = isRaw ? .dng : state.resolvedType
            }
        }
    }

    nonisolated func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
        error: (any Error)?
    ) {
        let uniqueID = resolvedSettings.uniqueID
        let outcome = lock.withLock { state -> (CheckedContinuation<CapturedPhoto, any Error>?, Result<CapturedPhoto, any Error>) in
            let continuation = state.continuation
            state.continuation = nil
            if let error {
                return (continuation, .failure(error))
            }
            if let processingError = state.error, state.photoData == nil {
                return (continuation, .failure(processingError))
            }
            if let data = state.photoData {
                return (continuation, .success(CapturedPhoto(data: data, contentType: state.resolvedType)))
            }
            return (continuation, .failure(CaptureError.noPhotoData))
        }

        if let continuation = outcome.0 {
            switch outcome.1 {
            case .success(let photo):
                continuation.resume(returning: photo)
            case .failure(let err):
                continuation.resume(throwing: err)
            }
        }

        onDidFinish(uniqueID)
    }
}

/// Bridges `AVCapturePhotoOutputReadinessCoordinatorDelegate` without crossing actor isolation.
private final class ReadinessDelegateProxy: NSObject, AVCapturePhotoOutputReadinessCoordinatorDelegate, @unchecked Sendable {
    private let onReadinessChange: @Sendable (Bool) -> Void

    init(onReadinessChange: @escaping @Sendable (Bool) -> Void) {
        self.onReadinessChange = onReadinessChange
        super.init()
    }

    nonisolated func readinessCoordinator(
        _ coordinator: AVCapturePhotoOutputReadinessCoordinator,
        captureReadinessDidChange captureReadiness: AVCapturePhotoOutput.CaptureReadiness
    ) {
        onReadinessChange(captureReadiness == .ready)
    }
}

/// Bridges `AVCaptureSessionControlsDelegate` for Camera Control fullscreen overlay visibility.
private final class ControlsDelegateProxy: NSObject, AVCaptureSessionControlsDelegate, @unchecked Sendable {
    private let onFullscreenChange: @Sendable (Bool) -> Void

    init(onFullscreenChange: @escaping @Sendable (Bool) -> Void) {
        self.onFullscreenChange = onFullscreenChange
        super.init()
    }

    nonisolated func sessionControlsDidBecomeActive(_ session: AVCaptureSession) {}

    nonisolated func sessionControlsWillEnterFullscreenAppearance(_ session: AVCaptureSession) {
        onFullscreenChange(true)
    }

    nonisolated func sessionControlsWillExitFullscreenAppearance(_ session: AVCaptureSession) {
        onFullscreenChange(false)
    }

    nonisolated func sessionControlsDidBecomeInactive(_ session: AVCaptureSession) {
        onFullscreenChange(false)
    }
}
