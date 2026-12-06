import AVFoundation
import CoreGraphics
import Foundation
import Observation
import UniformTypeIdentifiers

@MainActor
@Observable
final class CaptureViewModel {
    enum State: Equatable {
        case checkingPermission
        case unavailable
        case permissionDenied
        case starting
        case running
        case failed(String)
    }

    private let service = CaptureService()
    private var eventTask: Task<Void, Never>?
    private var flashDismissTask: Task<Void, Never>?
    private var isViewPresented = false
    private var isDismissed = false
    private var isBackgrounded = false
    private var isPermissionGranted = false
    private var isHandingOffToEditor = false
    private var lifecycleVersion: UInt64 = 0
    private var activeCaptureToken: UUID?

    private var desiredRunning: Bool {
        isViewPresented && !isDismissed && !isBackgrounded && isPermissionGranted && !isHandingOffToEditor
    }

    var state: State = .checkingPermission
    var lensSteps: [CaptureLensStep] = CaptureLensStep.defaultPlaceholders
    var currentDisplayZoom: CGFloat = 1.0
    var formatBadge: CaptureFormatBadge = .proRAW12MP
    var isCaptureReady: Bool = false
    var isCapturing: Bool = false
    var systemPressure: CaptureSystemPressureLevel = .nominal
    var interruption: CaptureInterruptionState = .none
    var isSystemControlsFullscreen: Bool = false
    var captureErrorMessage: String?
    var shutterFlashActive: Bool = false

    var previewSource: any PreviewSource {
        service.previewSource
    }

    var canShoot: Bool {
        state == .running
            && isCaptureReady
            && !isCapturing
            && interruption == .none
            && systemPressure != .shutdown
    }

    var pressureNote: String? {
        systemPressure.noteText
    }

    /// Highlights whichever lens chip (1×, 2×, 4×, 8×) matches the live display zoom.
    var activeLensStepID: Int? {
        guard let nearest = lensSteps.min(by: {
            abs($0.displayZoom - currentDisplayZoom) < abs($1.displayZoom - currentDisplayZoom)
        }) else {
            return nil
        }
        let tolerance = max(0.2, nearest.displayZoom * 0.12)
        return abs(nearest.displayZoom - currentDisplayZoom) <= tolerance ? nearest.id : nil
    }

    // MARK: - Lifecycle

    func start(isBackgrounded: Bool = false) async {
        guard !Task.isCancelled, !isDismissed else { return }
        isViewPresented = true
        self.isBackgrounded = isBackgrounded
        isHandingOffToEditor = false
        startListeningIfNeeded()

        guard CaptureService.isCameraHardwareAvailable() else {
            state = .unavailable
            lifecycleVersion += 1
            await service.stopRunning(version: lifecycleVersion)
            return
        }

        let status = AVCaptureDevice.authorizationStatus(for: .video)
        switch status {
        case .authorized:
            isPermissionGranted = true
            if desiredRunning {
                await configureAndStartSession()
            } else {
                state = .starting
                lifecycleVersion += 1
                await service.stopRunning(version: lifecycleVersion)
            }
        case .notDetermined:
            isPermissionGranted = false
            state = .checkingPermission
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            guard !Task.isCancelled, isViewPresented, !isDismissed, !isHandingOffToEditor else {
                return
            }
            isPermissionGranted = granted
            if granted {
                if desiredRunning {
                    await configureAndStartSession()
                } else {
                    state = .starting
                    lifecycleVersion += 1
                    await service.stopRunning(version: lifecycleVersion)
                }
            } else {
                state = .permissionDenied
            }
        case .denied, .restricted:
            isPermissionGranted = false
            state = .permissionDenied
        @unknown default:
            isPermissionGranted = false
            state = .permissionDenied
        }
    }

    func handleSceneActive() async {
        isBackgrounded = false
        guard isViewPresented, !isDismissed, !isHandingOffToEditor else { return }

        if state == .permissionDenied {
            if AVCaptureDevice.authorizationStatus(for: .video) == .authorized {
                isPermissionGranted = true
                await configureAndStartSession()
            }
            return
        }

        guard isPermissionGranted, desiredRunning else { return }

        switch state {
        case .running:
            lifecycleVersion += 1
            let version = lifecycleVersion
            await service.updateWantsRunning(true, version: version)
            guard desiredRunning, lifecycleVersion == version else { return }
            await service.restartIfConfigured()
        case .starting, .checkingPermission:
            await configureAndStartSession()
        default:
            break
        }
    }

    func handleSceneBackgrounded() async {
        isBackgrounded = true
        lifecycleVersion += 1
        let version = lifecycleVersion
        await service.stopRunning(version: version)
    }

    /// Synchronously invalidates desired-running state and any in-flight shutter token on Close/dismissal.
    func invalidateForDismissal() {
        isDismissed = true
        isViewPresented = false
        activeCaptureToken = nil
        isCapturing = false
        lifecycleVersion += 1
    }

    func shutdown() async {
        invalidateForDismissal()
        let version = lifecycleVersion
        flashDismissTask?.cancel()
        flashDismissTask = nil
        eventTask?.cancel()
        eventTask = nil
        await service.tearDown(version: version)
    }

    // MARK: - Actions

    func selectLensStep(_ step: CaptureLensStep) {
        guard state == .running, !isCapturing else { return }
        Task {
            do {
                let updatedZoom = try await service.setZoom(to: step)
                self.currentDisplayZoom = updatedZoom
            } catch {
                self.captureErrorMessage = error.localizedDescription
            }
        }
    }

    func capturePhoto(onCaptured: @escaping @MainActor (Data, UTType) -> Void) {
        guard canShoot, desiredRunning else { return }
        isCapturing = true
        captureErrorMessage = nil
        triggerShutterFlash()

        let token = UUID()
        activeCaptureToken = token
        let captureService = self.service

        Task { [weak self] in
            do {
                let photo = try await captureService.capturePhoto()
                guard let self, self.activeCaptureToken == token, self.isViewPresented, !self.isDismissed else {
                    // Close/dismissal invalidated this shutter token: drop photo so its Data is released.
                    return
                }
                self.isHandingOffToEditor = true
                self.lifecycleVersion += 1
                let stopVersion = self.lifecycleVersion
                // Stop the capture session before presenting the editor so ISP buffers do not
                // compete with Depth Pro 2 for memory.
                await captureService.stopRunning(version: stopVersion)
                guard self.activeCaptureToken == token, self.isViewPresented, !self.isDismissed else {
                    return
                }
                self.activeCaptureToken = nil
                self.isCapturing = false
                onCaptured(photo.data, photo.contentType)
            } catch {
                guard let self, self.activeCaptureToken == token else { return }
                self.activeCaptureToken = nil
                self.isCapturing = false
                if self.isViewPresented, !self.isDismissed {
                    self.captureErrorMessage = error.localizedDescription
                }
            }
        }
    }

    // MARK: - Private Helpers

    private func configureAndStartSession() async {
        guard desiredRunning else { return }
        state = .starting
        captureErrorMessage = nil
        lifecycleVersion += 1
        let version = lifecycleVersion
        await service.updateWantsRunning(true, version: version)
        guard desiredRunning, lifecycleVersion == version else { return }

        do {
            guard let config = try await service.configureAndStart(version: version) else {
                return
            }
            guard isViewPresented, !isDismissed, !isHandingOffToEditor else { return }
            self.lensSteps = config.availableLensSteps
            self.currentDisplayZoom = config.displayZoomFactor
            self.formatBadge = config.formatBadge
            if !isBackgrounded {
                self.state = .running
            }
        } catch let error as CaptureError where error == .cameraUnavailable {
            self.state = .unavailable
        } catch {
            if isViewPresented, !isDismissed {
                self.state = .failed(error.localizedDescription)
            }
        }
    }

    private func startListeningIfNeeded() {
        guard eventTask == nil else { return }
        let stream = service.events
        eventTask = Task { [weak self] in
            for await event in stream {
                guard let self, !Task.isCancelled else { break }
                self.apply(event)
            }
        }
    }

    private func apply(_ event: CaptureEvent) {
        switch event {
        case .zoomChanged(let displayZoom):
            currentDisplayZoom = displayZoom
        case .readinessChanged(let isReady):
            isCaptureReady = isReady
        case .pressureChanged(let level):
            systemPressure = level
        case .interruptionChanged(let interruptionState):
            interruption = interruptionState
        case .controlsFullscreenChanged(let isFullscreen):
            isSystemControlsFullscreen = isFullscreen
        case .sessionRuntimeError(let message):
            captureErrorMessage = message
        }
    }

    private func triggerShutterFlash() {
        flashDismissTask?.cancel()
        shutterFlashActive = true
        flashDismissTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(120))
            if !Task.isCancelled {
                self?.shutterFlashActive = false
            }
        }
    }
}
