import CoreGraphics
import Darwin
import Foundation
import GlassworkCore
import Observation
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

@MainActor
@Observable
final class EditorViewModel {
    // Engine & catalogs
    private var engine: GlassworkEngine?
    var availableLenses: [LensOption] = [.bypass]
    var availableColorProfiles: [ColorProfileOption] = [.native]

    // Session state
    var isEditorPresented: Bool = false
    var isLoadingPhoto: Bool = false
    var isRenderingPreview: Bool = false
    var isExporting: Bool = false
    var exportProgress: Double = 0.0
    var errorMessage: String?
    /// Set when the preview can't be displayed; Done stays disabled so nothing unseen gets saved.
    var displayFailed = false
    /// Set when the latest preview render failed; Done stays disabled until a render succeeds.
    var previewRenderFailed = false
    /// Every settings change requests a new preview generation; Done needs the newest one completed,
    /// and an older render finishing late never replaces a newer preview.
    private(set) var requestedPreviewGeneration = 0
    private(set) var completedPreviewGeneration = 0
    /// Settings of the preview on screen; Done compares them with the current settings, so any
    /// change (lens, stop, mapping, Reset, a focus sample still in flight) disables Done until its
    /// preview has rendered.
    private(set) var previewedSettings: RenderSettings?
    /// Done is available only when the preview of exactly the current settings rendered and displayed
    /// without error and nothing is loading or exporting.
    var canSave: Bool {
        !isLoadingPhoto && !isExporting && originalTexture != nil && !displayFailed
            && isPreviewCurrent && !previewRenderFailed
    }
    var isPreviewCurrent: Bool {
        completedPreviewGeneration == requestedPreviewGeneration
            && focusSampleTask == nil
            && previewedSettings == currentRenderSettings()
    }
    var toastMessage: String?

    // Photo & textures
    var metadata: PhotoMetadata?
    var originalTexture: TextureBox?
    var renderedTexture: TextureBox?
    var renderedIsDisplayLinear: Bool = false
    var depthTexture: TextureBox?

    // Telemetry
    var depthMilliseconds: Double = 0.0
    var renderMilliseconds: Double = 0.0

    // Interactive editor controls
    var selectedLensID: String = LensOption.bypassID
    var selectedStop: Float = 1.4
    var selectedMapping: DistanceMapping = .equivalentMagnification
    var selectedColorProfileID: String = ColorProfileOption.defaultID
    var focusPoint: CGPoint = CGPoint(x: 0.5, y: 0.5)
    var focusDistanceMeters: Float = 2.0
    var isComparingOriginal: Bool = false
    var showDepthView: Bool = false

    // Render coalescing (prevents stale queue buildup while dragging reticle)
    private var activeRenderTask: Task<Void, Never>?
    private(set) var hasPendingRender: Bool = false
    private var focusSampleTask: Task<Void, Never>?
    private var toastDismissTask: Task<Void, Never>?
    private var clearSessionTask: Task<Void, Never>?

    var selectedLens: LensOption {
        availableLenses.first(where: { $0.id == selectedLensID }) ?? .bypass
    }

    var selectedColorProfile: ColorProfileOption {
        availableColorProfiles.first(where: { $0.id == selectedColorProfileID }) ?? .native
    }

    var editorSubtitle: String {
        let base = metadata?.sourceKind.editorSubtitle ?? "LENS EMULATION"
        return "\(base) · \(selectedColorProfile.chipLabel)"
    }

    var displayedTexture: TextureBox? {
        if isComparingOriginal {
            return originalTexture
        }
        return renderedTexture ?? originalTexture
    }

    var displayedTextureIsDisplayLinear: Bool {
        !isComparingOriginal && renderedTexture != nil && renderedIsDisplayLinear
    }

    var formattedFocusDistance: String {
        if !focusDistanceMeters.isFinite || focusDistanceMeters > 99.0 {
            return "∞"
        }
        if focusDistanceMeters < 10.0 {
            return String(format: "%.2f m", focusDistanceMeters)
        }
        return String(format: "%.1f m", focusDistanceMeters)
    }

    var telemetryPillText: String {
        let ms = Int(depthMilliseconds.rounded())
        return "\(ms) ms · \(formattedFocusDistance)"
    }

    // MARK: - Boot & Engine Setup

    func bootstrap() async {
        guard engine == nil else { return }
        do {
            let eng = try GlassworkEngine()
            self.engine = eng
            let lenses = await eng.availableLenses()
            let defLens = await eng.defaultLens()
            let colors = await eng.availableColorProfiles()
            let defColor = await eng.defaultColorProfile()
            self.availableLenses = lenses
            self.selectedLensID = defLens.id
            self.selectedStop = defLens.stops.first ?? 1.4
            self.availableColorProfiles = colors
            self.selectedColorProfileID = defColor.id
        } catch {
            self.errorMessage = error.localizedDescription
        }
    }

    // MARK: - Loading Photos

    func loadPickedPhoto(_ item: PhotosPickerItem) async {
        await bootstrap()
        isLoadingPhoto = true
        errorMessage = nil
        displayFailed = false
        previewRenderFailed = false
        isEditorPresented = true

        do {
            guard let payload = try await item.loadTransferable(type: PickedPhotoPayload.self) else {
                throw PhotoLoaderError.unreadableImageData
            }
            try await loadPhotoData(payload.data, typeHint: payload.contentType, initialFocus: CGPoint(x: 0.5, y: 0.5))
            await renderPreviewNow()
        } catch {
            errorMessage = error.localizedDescription
            isLoadingPhoto = false
        }
    }

    func loadCapturedPhoto(data: Data, type: UTType?) async {
        await bootstrap()
        isLoadingPhoto = true
        errorMessage = nil
        displayFailed = false
        previewRenderFailed = false
        isEditorPresented = true

        do {
            try await loadPhotoData(data, typeHint: type, initialFocus: CGPoint(x: 0.5, y: 0.5))
            await renderPreviewNow()
        } catch {
            errorMessage = error.localizedDescription
            isLoadingPhoto = false
        }
    }

    func cancelEditor() {
        activeRenderTask?.cancel()
        activeRenderTask = nil
        hasPendingRender = false
        focusSampleTask?.cancel()
        focusSampleTask = nil

        isEditorPresented = false
        isLoadingPhoto = false
        isRenderingPreview = false
        isComparingOriginal = false
        showDepthView = false
        metadata = nil
        originalTexture = nil
        renderedTexture = nil
        renderedIsDisplayLinear = false
        depthTexture = nil
        errorMessage = nil
        displayFailed = false
        previewRenderFailed = false

        if let engine {
            let previousCleanup = clearSessionTask
            clearSessionTask = Task {
                await previousCleanup?.value
                await engine.clearSession()
            }
        }
    }

    /// Waits for any pending editor cleanup and ensures preview scratch and Depth Pro 2 model
    /// memory are released before the camera capture session starts.
    func releaseEditorResourcesBeforeCapture() async {
        if let pendingCleanup = clearSessionTask {
            await pendingCleanup.value
            clearSessionTask = nil
        }
        if let engine {
            await engine.clearSession()
        }
    }

    private func loadPhotoData(
        _ data: Data,
        typeHint: UTType?,
        initialFocus: CGPoint
    ) async throws {
        guard let engine else {
            throw MetalContextError.metalUnavailable
        }

        if let pendingCleanup = clearSessionTask {
            await pendingCleanup.value
            clearSessionTask = nil
        }

        let output = try await engine.loadAndEstimateDepth(
            data: data,
            typeHint: typeHint,
            initialFocusPoint: initialFocus
        )

        self.metadata = output.metadata
        self.originalTexture = output.previewOriginal
        self.renderedTexture = output.previewOriginal
        self.renderedIsDisplayLinear = false
        self.depthTexture = output.previewDepth
        self.depthMilliseconds = output.depthMilliseconds
        self.focusPoint = initialFocus
        self.focusDistanceMeters = output.initialFocusDistanceMeters
        self.isComparingOriginal = false
        self.showDepthView = false
        self.isLoadingPhoto = false
    }

    // MARK: - Interactive Controls

    func selectLens(_ lens: LensOption) {
        guard selectedLensID != lens.id else { return }
        selectedLensID = lens.id
        if !lens.isBypass && !lens.stops.isEmpty {
            // Keep closest valid stop when changing lenses
            selectedStop = nearestStop(to: selectedStop, in: lens.stops)
        }
        schedulePreviewRender()
    }

    func selectStop(_ stop: Float) {
        guard abs(selectedStop - stop) > 1e-4 else { return }
        selectedStop = stop
        schedulePreviewRender()
    }

    func selectMapping(_ mapping: DistanceMapping) {
        guard selectedMapping != mapping else { return }
        selectedMapping = mapping
        schedulePreviewRender()
    }

    func selectColorProfile(_ profile: ColorProfileOption) {
        guard selectedColorProfileID != profile.id else { return }
        selectedColorProfileID = profile.id
        schedulePreviewRender()
    }

    func updateFocus(normalizedPoint: CGPoint) {
        guard !isExporting else { return }
        let clamped = CGPoint(
            x: min(max(normalizedPoint.x, 0.0), 1.0),
            y: min(max(normalizedPoint.y, 0.0), 1.0)
        )
        focusPoint = clamped

        guard let engine else { return }
        focusSampleTask?.cancel()
        focusSampleTask = Task { [weak self] in
            let sampledM = await engine.sampleFocusDistanceMeters(at: clamped)
            guard let self, !Task.isCancelled, self.focusPoint == clamped else { return }
            self.focusDistanceMeters = sampledM
            self.focusSampleTask = nil
            if !self.isExporting {
                self.schedulePreviewRender()
            }
        }
    }

    func resetControls() {
        let defLens = LensOption.defaultOption(in: availableLenses)
        let defColor = ColorProfileOption.defaultOption(in: availableColorProfiles)
        selectedLensID = defLens.id
        selectedStop = defLens.stops.first ?? 1.4
        selectedMapping = .equivalentMagnification
        selectedColorProfileID = defColor.id
        showDepthView = false
        isComparingOriginal = false
        updateFocus(normalizedPoint: CGPoint(x: 0.5, y: 0.5))
    }

    // MARK: - Coalesced Preview Rendering

    func schedulePreviewRender() {
        guard originalTexture != nil, !isExporting else { return }
        requestedPreviewGeneration += 1
        if activeRenderTask != nil {
            hasPendingRender = true
            return
        }

        activeRenderTask = Task { [weak self] in
            guard let self else { return }
            repeat {
                self.hasPendingRender = false
                await self.renderPreviewNow()
            } while self.hasPendingRender && !Task.isCancelled
            self.activeRenderTask = nil
        }
    }

    /// Renders the newest requested generation (direct callers, like the initial load, request one).
    private func renderPreviewNow() async {
        guard let engine, originalTexture != nil else { return }
        if completedPreviewGeneration == requestedPreviewGeneration { requestedPreviewGeneration += 1 }
        let generation = requestedPreviewGeneration
        let settings = currentRenderSettings()
        isRenderingPreview = true
        defer { isRenderingPreview = !isPreviewCurrent && !previewRenderFailed }
        do {
            let out = try await engine.renderPreview(settings: settings)
            // A render that finishes after a newer one must not replace it.
            guard generation > completedPreviewGeneration else { return }
            self.renderedTexture = out.renderedTexture
            self.renderedIsDisplayLinear = out.isDisplayLinear
            self.renderMilliseconds = out.renderMilliseconds
            self.completedPreviewGeneration = generation
            self.previewedSettings = settings
            self.previewRenderFailed = false
        } catch {
            // Always report the error; only the newest generation's failure blocks Done (a newer
            // render in flight already keeps Done disabled until it succeeds).
            self.errorMessage = error.localizedDescription
            if generation >= requestedPreviewGeneration { self.previewRenderFailed = true }
        }
    }

    // MARK: - Full-Res Export

    func exportAndSaveToPhotos() {
        guard canSave, let engine else { return }
        isExporting = true
        exportProgress = 0.0
        errorMessage = nil
        hasPendingRender = false

        let targetFocusPoint = focusPoint
        let pendingFocusTask = focusSampleTask

        Task {
            do {
                if let pendingFocusTask {
                    await pendingFocusTask.value
                }
                let resolvedFocusM = await engine.sampleFocusDistanceMeters(at: targetFocusPoint)
                if self.focusPoint == targetFocusPoint {
                    self.focusDistanceMeters = resolvedFocusM
                }
                var settings = self.currentRenderSettings()
                settings.focusDistanceMeters = resolvedFocusM

                let result = try await engine.exportFullResolution(
                    settings: settings,
                    skipPhotosSave: false,
                    progress: { [weak self] p in
                        Task { @MainActor [weak self] in
                            self?.exportProgress = p
                        }
                    }
                )
                self.isExporting = false
                self.exportProgress = 1.0
                if result.savedToPhotos {
                    self.showToast("Saved to Photos")
                }
            } catch {
                self.isExporting = false
                self.errorMessage = error.localizedDescription
            }
        }
    }

    func showToast(_ message: String) {
        toastDismissTask?.cancel()
        toastMessage = message
        toastDismissTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2.5))
            if !Task.isCancelled {
                self?.toastMessage = nil
            }
        }
    }

    private func currentRenderSettings() -> RenderSettings {
        RenderSettings(
            lensID: selectedLensID,
            stop: selectedStop,
            focusDistanceMeters: focusDistanceMeters,
            mapping: selectedMapping,
            colorProfileID: selectedColorProfileID
        )
    }

    private func nearestStop(to target: Float, in stops: [Float]) -> Float {
        guard var best = stops.first else { return target }
        var bestDist = abs(best - target)
        for s in stops.dropFirst() {
            let d = abs(s - target)
            if d < bestDist {
                bestDist = d
                best = s
            }
        }
        return best
    }

    // MARK: - DEBUG Simulator Smoke Hook

    #if DEBUG
    func runSmokeHook(_ config: SmokeHookConfig) async {
        await bootstrap()

        if config.runColorSelfTest {
            guard let engine else {
                print("GW error=\(errorMessage ?? "GlassworkEngine unavailable")")
                fflush(stdout)
                exit(1)
            }
            do {
                let results = try await engine.runColorSelfTest()
                var allPassed = !results.isEmpty
                for result in results {
                    let renderedFlag = result.renderedInput ? 1 : 0
                    print(
                        String(
                            format: "GW colortest profile=%@ rendered=%d maxAbs=%.6f maxRel=%.6f",
                            result.profileID,
                            renderedFlag,
                            result.maxAbs,
                            result.maxNormalizedError
                        )
                    )
                    if !result.maxAbs.isFinite
                        || !result.maxNormalizedError.isFinite
                        || result.maxNormalizedError >= 2e-3
                    {
                        allPassed = false
                    }
                }
                if allPassed {
                    print("GW colortest ok")
                    fflush(stdout)
                    exit(0)
                } else {
                    print("GW error=colortest failed (maxRel >= 2e-3)")
                    fflush(stdout)
                    exit(1)
                }
            } catch {
                print("GW error=\(error.localizedDescription)")
                fflush(stdout)
                exit(1)
            }
        }

        guard let fixturePath = config.fixturePath else { return }

        isEditorPresented = true
        isLoadingPhoto = true
        errorMessage = nil

        do {
            let url = URL(fileURLWithPath: fixturePath)
            let data = try Data(contentsOf: url)
            let extType = UTType(filenameExtension: url.pathExtension)
            let focus = config.focusPoint ?? CGPoint(x: 0.5, y: 0.5)

            if let mapping = config.mapping {
                selectedMapping = mapping
            }

            if let requestedColor = config.colorProfileID {
                guard let match = availableColorProfiles.first(where: { $0.id == requestedColor }) else {
                    throw ColorProfileBankError.unknownProfile(requestedColor)
                }
                selectedColorProfileID = match.id
            } else {
                // Default to native in smoke runs so optics-only oracle comparisons stay isolated.
                selectedColorProfileID = ColorProfileOption.nativeID
            }

            if let requestedLens = config.lensID {
                if requestedLens.lowercased() == LensOption.bypassID {
                    selectedLensID = LensOption.bypassID
                } else if let match = availableLenses.first(where: { $0.id == requestedLens }) {
                    selectedLensID = match.id
                    selectedStop = config.stop.map { nearestStop(to: $0, in: match.stops) }
                        ?? (match.stops.first ?? 1.4)
                }
            } else if let stop = config.stop, !selectedLens.stops.isEmpty {
                selectedStop = nearestStop(to: stop, in: selectedLens.stops)
            }

            try await loadPhotoData(data, typeHint: extType, initialFocus: focus)
            if let meters = config.focusMeters {
                focusDistanceMeters = meters
            }
            await renderPreviewNow()

            let focusFormatted = focusDistanceMeters.isFinite
                ? String(format: "%.2f", focusDistanceMeters)
                : "inf"
            print(
                String(
                    format: "GW depth_ms=%.1f render_ms=%.1f focus_m=%@ lens=%@ stop=%.1f color=%@",
                    depthMilliseconds,
                    renderMilliseconds,
                    focusFormatted,
                    selectedLensID,
                    selectedStop,
                    selectedColorProfileID
                )
            )

            if let engine {
                let (renderURL, depthURL) = try await engine.writeSmokePNGs(
                    focusDistanceMeters: focusDistanceMeters
                )
                print("GW render_png=\(renderURL.path)")
                print("GW depth_png=\(depthURL.path)")
                fflush(stdout)

                if config.runExport {
                    let skipPhotos: Bool
                    #if targetEnvironment(simulator)
                    skipPhotos = !config.saveToPhotos
                    #else
                    skipPhotos = false
                    #endif
                    let exportResult = try await engine.exportFullResolution(
                        settings: currentRenderSettings(),
                        skipPhotosSave: skipPhotos,
                        progress: { _ in }
                    )
                    print(String(format: "GW export_ms=%.1f saved=%@", exportResult.exportMilliseconds, exportResult.savedToPhotos ? "1" : "0"))
                    fflush(stdout)
                    if let tempURL = exportResult.exportedFileURL {
                        try? FileManager.default.removeItem(at: tempURL)
                    }
                }
            }
        } catch {
            print("GW error=\(error.localizedDescription)")
            fflush(stdout)
            errorMessage = error.localizedDescription
            isLoadingPhoto = false
        }
    }
    #endif
}
