import CoreGraphics
import Darwin
import Foundation
import GlassworkCore
import ImageIO
import Observation
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

@MainActor
@Observable
final class EditorViewModel {
    /// Shared defaults for every newly picked or captured session (and the capture framing guide).
    struct SessionDefaults: Sendable, Equatable {
        let lens: LensOption
        let stop: Float
        let mapping: DistanceMapping
        let colorProfile: ColorProfileOption
    }

    struct UnopenableDraftAlert: Identifiable, Equatable {
        let id: UUID
        let reason: String
    }

    // Engine, catalogs & draft store
    private var engine: GlassworkEngine?
    private let draftStore: DraftStore
    var availableLenses: [LensOption] = [.bypass]
    var availableColorProfiles: [ColorProfileOption] = [.native]
    var draftEntries: [DraftEntry] = []
    var draftsTotalSizeBytes: Int64?
    var unopenableDraftAlert: UnopenableDraftAlert?

    // Active session draft & source file reference (never holds original source bytes in memory)
    private(set) var activeDraftID: UUID?
    private var activeSourceFileURL: URL?
    private var activeSourceFileIsTemporary: Bool = false
    private var activeSourceUTTypeIdentifier: String?
    private var protectedDraftSourceURLs: Set<URL> = []

    // Session state
    private(set) var editorSessionID = UUID()
    var isEditorPresented: Bool = false
    var isLoadingPhoto: Bool = false
    var isRenderingPreview: Bool = false
    var isExporting: Bool = false
    var isSavingDraft: Bool = false
    var exportProgress: Double = 0.0
    var errorMessage: String?
    /// Set when the preview can't be displayed; Export and Done stay disabled so nothing unseen gets saved.
    var displayFailed = false
    /// Set when the latest preview render failed; Export and Done stay disabled until a render succeeds.
    var previewRenderFailed = false
    /// Every settings change requests a new preview generation (strictly monotonic for the app's
    /// lifetime, never reset across cancel/reopen); Export and Done need the newest one completed.
    private(set) var requestedPreviewGeneration = 0
    private(set) var completedPreviewGeneration = 0
    /// Settings of the preview on screen; Export and Done compare them with the current settings, so any
    /// change (lens, stop, mapping, Reset, a focus sample still in flight) disables both until its
    /// preview has rendered.
    private(set) var previewedSettings: RenderSettings?
    var isSavingOrExporting: Bool {
        isExporting || isSavingDraft
    }
    /// Export and Done are available only when the preview of exactly the current settings rendered
    /// and displayed without error, and nothing is loading, exporting, or saving a draft.
    var canSave: Bool {
        !isLoadingPhoto && !isExporting && !isSavingDraft
            && originalTexture != nil && !displayFailed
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
    var selectedStop: Float = LensOption.defaultStop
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
    private var exportTask: Task<ExportRenderOutput?, any Error>?
    private var saveDraftTask: Task<Draft?, any Error>?
    private var toastDismissTask: Task<Void, Never>?
    private var clearSessionTask: Task<Void, Never>?
    private var refreshDraftsTask: Task<Void, Never>?
    private var refreshDraftsGeneration: Int = 0

    init(draftStore: DraftStore? = nil) {
        self.draftStore = draftStore ?? Self.makeDefaultDraftStore()
        Self.cleanupStalePendingSourcesDirectory()
    }

    private static func makeDefaultDraftStore() -> DraftStore {
        let baseURL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let draftsURL = baseURL.appendingPathComponent("Drafts", isDirectory: true)
        return DraftStore(rootURL: draftsURL)
    }

    nonisolated private static func pendingSourcesDirectoryURL() -> URL {
        let cachesURL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return cachesURL.appendingPathComponent("GlassworkPendingSources", isDirectory: true)
    }

    private static func cleanupStalePendingSourcesDirectory() {
        let dir = pendingSourcesDirectoryURL()
        try? FileManager.default.removeItem(at: dir)
    }

    /// Single shared definition of the defaults a newly picked or captured session opens with
    /// (Summilux 35, f/2.8, Leica, Equiv. Mag).
    var defaultSessionSettings: SessionDefaults {
        let defLens = LensOption.defaultOption(in: availableLenses)
        let defColor = ColorProfileOption.defaultOption(in: availableColorProfiles)
        return SessionDefaults(
            lens: defLens,
            stop: defLens.preferredDefaultStop(),
            mapping: .equivalentMagnification,
            colorProfile: defColor
        )
    }

    /// The lens a new captured session will open with; read by `CaptureView`'s framing guide.
    var defaultSessionLens: LensOption {
        defaultSessionSettings.lens
    }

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
        refreshDrafts()
        guard engine == nil else { return }
        do {
            let eng = try GlassworkEngine()
            self.engine = eng
            let lenses = await eng.availableLenses()
            let colors = await eng.availableColorProfiles()
            self.availableLenses = lenses
            self.availableColorProfiles = colors
            if !isEditorPresented {
                self.applyDefaultControls()
            }
        } catch {
            self.errorMessage = error.localizedDescription
        }
    }

    // MARK: - Drafts

    func refreshDrafts() {
        _ = startRefreshDraftsTask()
    }

    func reloadDrafts() async {
        await startRefreshDraftsTask().value
    }

    private func startRefreshDraftsTask() -> Task<Void, Never> {
        refreshDraftsTask?.cancel()
        refreshDraftsGeneration += 1
        let generation = refreshDraftsGeneration
        let store = draftStore
        let task = Task { [weak self] in
            let (entries, totalBytes) = await Task.detached(priority: .userInitiated) {
                (store.listEntries(), store.totalSizeBytes())
            }.value
            guard let self, !Task.isCancelled, self.refreshDraftsGeneration == generation else {
                return
            }
            self.draftEntries = entries
            self.draftsTotalSizeBytes = totalBytes
            self.refreshDraftsTask = nil
        }
        refreshDraftsTask = task
        return task
    }

    func thumbnailURL(for entry: DraftEntry) -> URL? {
        guard case .valid(let draft) = entry else { return nil }
        return draftStore.thumbnailURL(for: draft)
    }

    func draftCaption(for draft: Draft) -> String {
        let lensText: String
        if draft.settings.lensID == LensOption.bypassID {
            lensText = "BYPASS"
        } else {
            let shortName = availableLenses.first(where: { $0.id == draft.settings.lensID })?.headerShortName
                ?? LensOption.fallbackShortName(for: draft.settings.lensID)
            lensText = "\(shortName) · \(LensOption.formatStop(draft.settings.stop))"
        }
        let colorLabel = availableColorProfiles.first(where: { $0.id == draft.settings.colorProfileID })?.chipLabel
            ?? ColorProfileOption.chipLabel(for: draft.settings.colorProfileID)
        return "\(lensText) · \(colorLabel)"
    }

    func draftCaption(for entry: DraftEntry) -> String {
        if let draft = entry.draft {
            return draftCaption(for: draft)
        }
        return "UNREADABLE DRAFT"
    }

    func deleteDraft(id: UUID) {
        do {
            try draftStore.delete(id: id)
            if unopenableDraftAlert?.id == id {
                unopenableDraftAlert = nil
            }
            if activeDraftID == id {
                activeDraftID = nil
            }
            refreshDrafts()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func openDraft(id: UUID) async {
        guard !isLoadingPhoto && !isSavingOrExporting else { return }
        let sessionID = beginNewEditorSession()
        isLoadingPhoto = true
        errorMessage = nil
        displayFailed = false
        previewRenderFailed = false
        unopenableDraftAlert = nil
        activeDraftID = id

        await bootstrap()
        guard sessionID == editorSessionID else { return }

        do {
            try Task.checkCancellation()
            let store = draftStore
            let (draft, sourceURL, depthCache) = try await Task.detached(priority: .userInitiated) {
                let loaded = try store.load(id: id)
                let srcURL = try store.validatedSourceURL(for: loaded)
                let thumbURL = store.thumbnailURL(for: loaded)
                guard Self.isDecodableImageFile(thumbURL) else {
                    throw DraftError.invalidDraftMetadata("Draft thumbnail is unreadable.")
                }
                let cache = store.loadDepthCache(for: loaded)
                return (loaded, srcURL, cache)
            }.value

            guard sessionID == editorSessionID else { return }
            isEditorPresented = true

            let clampedFocus = CGPoint(
                x: min(max(draft.settings.focusPointX, 0.0), 1.0),
                y: min(max(draft.settings.focusPointY, 0.0), 1.0)
            )
            let typeHint = UTType(draft.sourceUTTypeIdentifier)

            try await loadPhotoFile(
                sourceURL,
                isTemporarySpool: false,
                typeHint: typeHint,
                initialFocus: clampedFocus,
                savedFocusDistanceMeters: draft.settings.focusDistanceMeters,
                cachedDepth: depthCache,
                sessionID: sessionID
            )
            guard sessionID == editorSessionID else { return }
            applyDraftSettings(draft.settings, clampedFocusPoint: clampedFocus)
            await renderPreviewNow(sessionID: sessionID)
        } catch is CancellationError {
            if sessionID == editorSessionID {
                closeEditor(clearToast: false)
            }
        } catch {
            guard sessionID == editorSessionID else { return }
            let reason = error.localizedDescription
            closeEditor(clearToast: false)
            refreshDrafts()
            unopenableDraftAlert = UnopenableDraftAlert(id: id, reason: reason)
        }
    }

    // MARK: - Loading Photos

    func loadPickedPhoto(_ item: PhotosPickerItem) async {
        await bootstrap()
        let sessionID = beginNewEditorSession()
        activeDraftID = nil
        applyDefaultControls()
        isLoadingPhoto = true
        errorMessage = nil
        displayFailed = false
        previewRenderFailed = false
        isEditorPresented = true

        var spooledURL: URL?
        do {
            let spooled = try await loadAndSpoolPickedPhoto(item)
            spooledURL = spooled.url
            guard sessionID == editorSessionID else {
                try? FileManager.default.removeItem(at: spooled.url)
                return
            }
            try await loadPhotoFile(
                spooled.url,
                isTemporarySpool: true,
                typeHint: spooled.typeHint,
                initialFocus: CGPoint(x: 0.5, y: 0.5),
                sessionID: sessionID
            )
            spooledURL = nil
            guard sessionID == editorSessionID else { return }
            await renderPreviewNow(sessionID: sessionID)
        } catch {
            if let spooledURL {
                try? FileManager.default.removeItem(at: spooledURL)
            }
            guard sessionID == editorSessionID else { return }
            errorMessage = error.localizedDescription
            isLoadingPhoto = false
        }
    }

    func loadCapturedPhoto(data: Data, type: UTType?) async {
        await bootstrap()
        let sessionID = beginNewEditorSession()
        activeDraftID = nil
        applyDefaultControls()
        isLoadingPhoto = true
        errorMessage = nil
        displayFailed = false
        previewRenderFailed = false
        isEditorPresented = true

        var spooledURL: URL?
        do {
            let spooled = try await Self.spoolSourceDataToCaches(data, typeHint: type)
            spooledURL = spooled.url
            guard sessionID == editorSessionID else {
                try? FileManager.default.removeItem(at: spooled.url)
                return
            }
            try await loadPhotoFile(
                spooled.url,
                isTemporarySpool: true,
                typeHint: spooled.typeHint,
                initialFocus: CGPoint(x: 0.5, y: 0.5),
                sessionID: sessionID
            )
            spooledURL = nil
            guard sessionID == editorSessionID else { return }
            await renderPreviewNow(sessionID: sessionID)
        } catch {
            if let spooledURL {
                try? FileManager.default.removeItem(at: spooledURL)
            }
            guard sessionID == editorSessionID else { return }
            errorMessage = error.localizedDescription
            isLoadingPhoto = false
        }
    }

    private func loadAndSpoolPickedPhoto(_ item: PhotosPickerItem) async throws -> (url: URL, typeHint: UTType?) {
        guard let payload = try await item.loadTransferable(type: PickedPhotoPayload.self) else {
            throw PhotoLoaderError.unreadableImageData
        }
        return try await Self.spoolSourceDataToCaches(payload.data, typeHint: payload.contentType)
    }

    nonisolated private static func spoolSourceDataToCaches(
        _ data: Data,
        typeHint: UTType?
    ) async throws -> (url: URL, typeHint: UTType?) {
        try await Task.detached(priority: .userInitiated) {
            guard !data.isEmpty else {
                throw PhotoLoaderError.unreadableImageData
            }
            let detectedType = CGImageSourceCreateWithData(data as CFData, nil)
                .flatMap { CGImageSourceGetType($0) as String? }
                .flatMap(UTType.init)
            let resolvedType = detectedType ?? typeHint
            let ext = resolvedType?.preferredFilenameExtension
                ?? ((resolvedType?.conforms(to: .rawImage) == true) ? "dng" : nil)
                ?? "img"

            let dir = pendingSourcesDirectoryURL()
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let fileURL = dir.appendingPathComponent("\(UUID().uuidString).\(ext)", isDirectory: false)
            try data.write(to: fileURL)
            return (url: fileURL, typeHint: resolvedType)
        }.value
    }

    nonisolated private static func isDecodableImageFile(_ url: URL) -> Bool {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              CGImageSourceGetCount(source) > 0,
              CGImageSourceCreateImageAtIndex(source, 0, nil) != nil
        else {
            return false
        }
        return true
    }

    private func removeActiveTemporarySourceFile() {
        if activeSourceFileIsTemporary,
           let url = activeSourceFileURL,
           !protectedDraftSourceURLs.contains(url)
        {
            try? FileManager.default.removeItem(at: url)
        }
        activeSourceFileURL = nil
        activeSourceFileIsTemporary = false
        activeSourceUTTypeIdentifier = nil
    }

    private func beginNewEditorSession() -> UUID {
        activeRenderTask?.cancel()
        activeRenderTask = nil
        hasPendingRender = false
        focusSampleTask?.cancel()
        focusSampleTask = nil
        exportTask?.cancel()
        exportTask = nil
        saveDraftTask?.cancel()
        saveDraftTask = nil
        removeActiveTemporarySourceFile()

        let newID = UUID()
        editorSessionID = newID
        requestedPreviewGeneration += 1
        isExporting = false
        isSavingDraft = false
        exportProgress = 0.0
        isRenderingPreview = false
        displayFailed = false
        previewRenderFailed = false
        metadata = nil
        originalTexture = nil
        renderedTexture = nil
        renderedIsDisplayLinear = false
        depthTexture = nil
        previewedSettings = nil
        return newID
    }

    func cancelEditor() {
        guard !isSavingOrExporting else { return }
        closeEditor(clearToast: true)
    }

    private func closeEditor(clearToast: Bool) {
        activeRenderTask?.cancel()
        activeRenderTask = nil
        hasPendingRender = false
        focusSampleTask?.cancel()
        focusSampleTask = nil
        exportTask?.cancel()
        exportTask = nil
        saveDraftTask?.cancel()
        saveDraftTask = nil
        editorSessionID = UUID()
        if clearToast {
            self.clearToast()
        }

        isEditorPresented = false
        isLoadingPhoto = false
        isRenderingPreview = false
        isExporting = false
        isSavingDraft = false
        exportProgress = 0.0
        isComparingOriginal = false
        showDepthView = false
        metadata = nil
        originalTexture = nil
        renderedTexture = nil
        renderedIsDisplayLinear = false
        depthTexture = nil
        previewedSettings = nil
        activeDraftID = nil
        removeActiveTemporarySourceFile()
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

    private func loadPhotoFile(
        _ fileURL: URL,
        isTemporarySpool: Bool,
        typeHint: UTType?,
        initialFocus: CGPoint,
        savedFocusDistanceMeters: Float? = nil,
        cachedDepth: DraftDepthCache? = nil,
        sessionID: UUID
    ) async throws {
        guard let engine else {
            throw MetalContextError.metalUnavailable
        }

        if let pendingCleanup = clearSessionTask {
            await pendingCleanup.value
            clearSessionTask = nil
        }

        guard sessionID == editorSessionID else {
            if isTemporarySpool {
                try? FileManager.default.removeItem(at: fileURL)
            }
            return
        }

        let output = try await engine.loadAndEstimateDepth(
            fileURL: fileURL,
            typeHint: typeHint,
            initialFocusPoint: initialFocus,
            cachedDepth: cachedDepth
        )

        guard sessionID == editorSessionID else {
            if isTemporarySpool {
                try? FileManager.default.removeItem(at: fileURL)
            }
            return
        }

        self.activeSourceFileURL = fileURL
        self.activeSourceFileIsTemporary = isTemporarySpool
        self.activeSourceUTTypeIdentifier = output.resolvedUTTypeIdentifier
        self.metadata = output.metadata
        self.originalTexture = output.previewOriginal
        self.renderedTexture = output.previewOriginal
        self.renderedIsDisplayLinear = false
        self.depthTexture = output.previewDepth
        self.depthMilliseconds = output.depthMilliseconds
        self.focusPoint = initialFocus
        if let savedFocusDistanceMeters,
           savedFocusDistanceMeters.isInfinite || (savedFocusDistanceMeters.isFinite && savedFocusDistanceMeters > 0)
        {
            self.focusDistanceMeters = savedFocusDistanceMeters
        } else {
            self.focusDistanceMeters = output.initialFocusDistanceMeters
        }
        self.isComparingOriginal = false
        self.showDepthView = false
        self.isLoadingPhoto = false
    }

    // MARK: - Interactive Controls

    func selectLens(_ lens: LensOption) {
        guard !isSavingOrExporting, selectedLensID != lens.id else { return }
        selectedLensID = lens.id
        if !lens.isBypass && !lens.stops.isEmpty {
            // Keep closest valid stop when changing lenses
            selectedStop = LensOption.nearestStop(to: selectedStop, in: lens.stops)
        }
        schedulePreviewRender()
    }

    func selectStop(_ stop: Float) {
        guard !isSavingOrExporting, abs(selectedStop - stop) > 1e-4 else { return }
        selectedStop = stop
        schedulePreviewRender()
    }

    func selectMapping(_ mapping: DistanceMapping) {
        guard !isSavingOrExporting, selectedMapping != mapping else { return }
        selectedMapping = mapping
        schedulePreviewRender()
    }

    func selectColorProfile(_ profile: ColorProfileOption) {
        guard !isSavingOrExporting, selectedColorProfileID != profile.id else { return }
        selectedColorProfileID = profile.id
        schedulePreviewRender()
    }

    func updateFocus(normalizedPoint: CGPoint) {
        guard !isSavingOrExporting else { return }
        let clamped = CGPoint(
            x: min(max(normalizedPoint.x, 0.0), 1.0),
            y: min(max(normalizedPoint.y, 0.0), 1.0)
        )
        focusPoint = clamped

        guard let engine else { return }
        let sessionID = editorSessionID
        focusSampleTask?.cancel()
        focusSampleTask = Task { [weak self] in
            let sampledM = await engine.sampleFocusDistanceMeters(at: clamped)
            guard let self,
                  !Task.isCancelled,
                  self.editorSessionID == sessionID,
                  self.focusPoint == clamped
            else {
                return
            }
            self.focusDistanceMeters = sampledM
            self.focusSampleTask = nil
            if !self.isSavingOrExporting {
                self.schedulePreviewRender()
            }
        }
    }

    func resetControls() {
        guard !isSavingOrExporting else { return }
        applyDefaultControls()
        updateFocus(normalizedPoint: CGPoint(x: 0.5, y: 0.5))
    }

    private func applyDefaultControls() {
        let defaults = defaultSessionSettings
        selectedLensID = defaults.lens.id
        selectedStop = defaults.stop
        selectedMapping = defaults.mapping
        selectedColorProfileID = defaults.colorProfile.id
        showDepthView = false
        isComparingOriginal = false
    }

    private func applyDraftSettings(_ settings: DraftSettings, clampedFocusPoint: CGPoint) {
        if settings.lensID == LensOption.bypassID {
            selectedLensID = LensOption.bypassID
            selectedStop = settings.stop
        } else if let match = availableLenses.first(where: { $0.id == settings.lensID }) {
            selectedLensID = match.id
            selectedStop = match.stops.isEmpty
                ? settings.stop
                : LensOption.nearestStop(to: settings.stop, in: match.stops)
        } else {
            let defaults = defaultSessionSettings
            selectedLensID = defaults.lens.id
            selectedStop = defaults.stop
        }

        selectedMapping = settings.mapping

        if availableColorProfiles.contains(where: { $0.id == settings.colorProfileID }) {
            selectedColorProfileID = settings.colorProfileID
        } else {
            selectedColorProfileID = defaultSessionSettings.colorProfile.id
        }

        focusPoint = clampedFocusPoint
        if settings.focusDistanceMeters.isInfinite || (settings.focusDistanceMeters.isFinite && settings.focusDistanceMeters > 0) {
            focusDistanceMeters = settings.focusDistanceMeters
        }
        showDepthView = false
        isComparingOriginal = false
    }

    // MARK: - Coalesced Preview Rendering

    func schedulePreviewRender() {
        guard originalTexture != nil, !isSavingOrExporting else { return }
        let sessionID = editorSessionID
        requestedPreviewGeneration += 1
        if activeRenderTask != nil {
            hasPendingRender = true
            return
        }

        activeRenderTask = Task { [weak self] in
            guard let self else { return }
            repeat {
                guard self.editorSessionID == sessionID, !Task.isCancelled else { break }
                self.hasPendingRender = false
                await self.renderPreviewNow(sessionID: sessionID)
            } while self.hasPendingRender && !Task.isCancelled && self.editorSessionID == sessionID
            if self.editorSessionID == sessionID {
                self.activeRenderTask = nil
            }
        }
    }

    /// Renders the newest requested generation for `sessionID` (direct callers, like initial load,
    /// request a generation via `beginNewEditorSession()` or this guard).
    private func renderPreviewNow(sessionID: UUID) async {
        guard sessionID == editorSessionID, let engine, originalTexture != nil else { return }
        if completedPreviewGeneration >= requestedPreviewGeneration {
            requestedPreviewGeneration += 1
        }
        let generation = requestedPreviewGeneration
        let settings = currentRenderSettings()
        isRenderingPreview = true
        defer {
            if sessionID == self.editorSessionID {
                isRenderingPreview = !isPreviewCurrent && !previewRenderFailed
            }
        }
        do {
            let out = try await engine.renderPreview(settings: settings)
            // Discard completions from another session or older than an already-completed generation.
            guard sessionID == self.editorSessionID, generation > completedPreviewGeneration else { return }
            self.renderedTexture = out.renderedTexture
            self.renderedIsDisplayLinear = out.isDisplayLinear
            self.renderMilliseconds = out.renderMilliseconds
            self.completedPreviewGeneration = generation
            self.previewedSettings = settings
            self.previewRenderFailed = false
        } catch {
            guard sessionID == self.editorSessionID else { return }
            // Always report the error; only the newest generation's failure blocks Export/Done
            // (a newer render in flight already keeps them disabled until it succeeds).
            self.errorMessage = error.localizedDescription
            if generation >= requestedPreviewGeneration { self.previewRenderFailed = true }
        }
    }

    // MARK: - Export to Photos & Done (Save Draft)

    private struct DraftPersistenceSnapshot: Sendable {
        let existingDraftID: UUID?
        let sourceFileURL: URL?
        let isTemporarySource: Bool
        let utTypeID: String
    }

    private func currentDraftPersistenceSnapshot() -> DraftPersistenceSnapshot {
        DraftPersistenceSnapshot(
            existingDraftID: activeDraftID,
            sourceFileURL: activeSourceFileURL,
            isTemporarySource: activeSourceFileIsTemporary,
            utTypeID: activeSourceUTTypeIdentifier ?? UTType.data.identifier
        )
    }

    /// Renders full-resolution output and saves it to Photos without touching drafts; stays in the editor.
    func exportToPhotos() {
        _ = startExportTask(skipPhotosSave: false)
    }

    private func startExportTask(skipPhotosSave: Bool) -> Task<ExportRenderOutput?, any Error>? {
        guard canSave, let settings = previewedSettings, let engine else { return nil }
        let sessionID = editorSessionID

        isExporting = true
        exportProgress = 0.0
        errorMessage = nil
        hasPendingRender = false
        clearToast()

        let task = Task<ExportRenderOutput?, any Error> { [weak self] in
            guard let self else { return nil }
            return try await self.runExportFlow(
                engine: engine,
                settings: settings,
                sessionID: sessionID,
                skipPhotosSave: skipPhotosSave
            )
        }
        exportTask = task
        return task
    }

    private func runExportFlow(
        engine: GlassworkEngine,
        settings: RenderSettings,
        sessionID: UUID,
        skipPhotosSave: Bool
    ) async throws -> ExportRenderOutput? {
        defer {
            if self.editorSessionID == sessionID {
                self.isExporting = false
                self.exportTask = nil
            }
        }

        guard self.editorSessionID == sessionID, !Task.isCancelled else {
            return nil
        }

        do {
            let result = try await engine.exportFullResolution(
                settings: settings,
                skipPhotosSave: skipPhotosSave,
                progress: { [weak self] p in
                    Task { @MainActor [weak self] in
                        guard let self, self.editorSessionID == sessionID, self.isExporting else { return }
                        self.exportProgress = p
                    }
                }
            )

            guard self.editorSessionID == sessionID else {
                if let tempURL = result.exportedFileURL {
                    try? FileManager.default.removeItem(at: tempURL)
                }
                return nil
            }

            self.exportProgress = 1.0
            if result.savedToPhotos {
                self.showToast("Saved to Photos")
            }
            return result
        } catch is CancellationError {
            return nil
        } catch {
            guard self.editorSessionID == sessionID else { return nil }
            self.errorMessage = error.localizedDescription
            throw error
        }
    }

    /// Creates (or updates, for a reopened draft) the draft with the current previewed settings and
    /// preview thumbnail, then returns to the start screen. Does not save to Photos.
    func saveDraftAndClose() {
        _ = startSaveDraftTask()
    }

    private func startSaveDraftTask() -> Task<Draft?, any Error>? {
        guard canSave, let settings = previewedSettings, let engine else { return nil }
        let sessionID = editorSessionID
        let targetFocusPoint = focusPoint
        let persistenceSnapshot = currentDraftPersistenceSnapshot()
        let draftSettings = DraftSettings(
            lensID: settings.lensID,
            stop: settings.stop,
            focusPointX: Double(targetFocusPoint.x),
            focusPointY: Double(targetFocusPoint.y),
            focusDistanceMeters: settings.focusDistanceMeters,
            mapping: settings.mapping,
            colorProfileID: settings.colorProfileID
        )

        isSavingDraft = true
        errorMessage = nil
        hasPendingRender = false
        clearToast()
        if persistenceSnapshot.isTemporarySource, let tempURL = persistenceSnapshot.sourceFileURL {
            protectedDraftSourceURLs.insert(tempURL)
        }

        let task = Task<Draft?, any Error> { [weak self] in
            guard let self else { return nil }
            return try await self.runSaveDraftFlow(
                engine: engine,
                draftSettings: draftSettings,
                persistenceSnapshot: persistenceSnapshot,
                sessionID: sessionID
            )
        }
        saveDraftTask = task
        return task
    }

    private func runSaveDraftFlow(
        engine: GlassworkEngine,
        draftSettings: DraftSettings,
        persistenceSnapshot: DraftPersistenceSnapshot,
        sessionID: UUID
    ) async throws -> Draft? {
        var didConsumeTemporarySource = false
        defer {
            if persistenceSnapshot.isTemporarySource, let tempURL = persistenceSnapshot.sourceFileURL {
                self.protectedDraftSourceURLs.remove(tempURL)
                if !didConsumeTemporarySource && self.activeSourceFileURL != tempURL {
                    try? FileManager.default.removeItem(at: tempURL)
                }
            }
            if self.editorSessionID == sessionID {
                self.isSavingDraft = false
                self.saveDraftTask = nil
            }
        }

        guard self.editorSessionID == sessionID, !Task.isCancelled else {
            return nil
        }

        do {
            let artifacts = try await engine.makeDraftArtifacts(thumbnailMaxLongEdge: 512.0)

            guard self.editorSessionID == sessionID, !Task.isCancelled else {
                return nil
            }

            let savedDraft = try await self.persistDraft(
                settings: draftSettings,
                artifacts: artifacts,
                snapshot: persistenceSnapshot,
                sessionID: sessionID
            )
            if persistenceSnapshot.existingDraftID == nil && persistenceSnapshot.isTemporarySource {
                didConsumeTemporarySource = true
            }

            await self.reloadDrafts()
            if self.editorSessionID == sessionID {
                self.saveDraftTask = nil
                self.isSavingDraft = false
                self.closeEditor(clearToast: false)
            }
            self.showToast("Draft saved")
            return savedDraft
        } catch is CancellationError {
            return nil
        } catch {
            guard self.editorSessionID == sessionID else { return nil }
            self.errorMessage = error.localizedDescription
            throw error
        }
    }

    @discardableResult
    private func persistDraft(
        settings: DraftSettings,
        artifacts: DraftArtifacts,
        snapshot: DraftPersistenceSnapshot,
        sessionID: UUID
    ) async throws -> Draft {
        let store = draftStore
        let existingID = snapshot.existingDraftID
        let sourceFileURL = snapshot.sourceFileURL
        let isTemporarySource = snapshot.isTemporarySource
        let utTypeID = snapshot.utTypeID
        let sourceExt = UTType(utTypeID)?.preferredFilenameExtension ?? "bin"

        let saved = try await Task.detached(priority: .userInitiated) {
            if let existingID {
                return try store.update(
                    id: existingID,
                    settings: settings,
                    thumbnailJPEG: artifacts.thumbnailJPEG,
                    depthCache: artifacts.depthCache
                )
            }

            guard let sourceFileURL else {
                throw DraftError.emptySourceData
            }
            return try store.create(
                sourceFileURL: sourceFileURL,
                moveSource: isTemporarySource,
                sourceExtension: sourceExt,
                sourceUTTypeIdentifier: utTypeID,
                settings: settings,
                thumbnailJPEG: artifacts.thumbnailJPEG,
                depthCache: artifacts.depthCache
            )
        }.value

        if self.editorSessionID == sessionID && existingID == nil && isTemporarySource {
            self.activeSourceFileIsTemporary = false
        }
        return saved
    }

    private func clearToast() {
        toastDismissTask?.cancel()
        toastDismissTask = nil
        toastMessage = nil
    }

    func showToast(_ message: String, duration: Duration = .seconds(2.5)) {
        toastDismissTask?.cancel()
        toastMessage = message
        toastDismissTask = Task { [weak self] in
            try? await Task.sleep(for: duration)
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

    // MARK: - DEBUG Simulator Smoke Hook

    #if DEBUG
    private enum SmokeHookError: Error, LocalizedError {
        case actionUnavailable(String)

        var errorDescription: String? {
            switch self {
            case .actionUnavailable(let reason):
                return reason
            }
        }
    }

    @discardableResult
    private func persistCurrentDraft(
        settings: DraftSettings,
        artifacts: DraftArtifacts,
        sessionID: UUID
    ) async throws -> Draft {
        try await persistDraft(
            settings: settings,
            artifacts: artifacts,
            snapshot: currentDraftPersistenceSnapshot(),
            sessionID: sessionID
        )
    }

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

        guard let fixturePath = config.fixturePath else {
            if config.runDraftSelfTest {
                print("GW error=-GWDraftSelfTest requires -GWFixture")
                fflush(stdout)
                exit(1)
            }
            return
        }

        let sessionID = beginNewEditorSession()
        isEditorPresented = true
        isLoadingPhoto = true
        errorMessage = nil
        activeDraftID = nil

        do {
            let url = URL(fileURLWithPath: fixturePath)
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
                    selectedStop = config.stop.map { LensOption.nearestStop(to: $0, in: match.stops) }
                        ?? match.preferredDefaultStop()
                }
            } else if let stop = config.stop, !selectedLens.stops.isEmpty {
                selectedStop = LensOption.nearestStop(to: stop, in: selectedLens.stops)
            }

            try await loadPhotoFile(
                url,
                isTemporarySpool: false,
                typeHint: extType,
                initialFocus: focus,
                savedFocusDistanceMeters: config.focusMeters,
                sessionID: sessionID
            )
            await renderPreviewNow(sessionID: sessionID)

            if config.runDraftSelfTest {
                await runDraftSelfTestFlow(sessionID: sessionID)
                return
            }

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
                    guard let task = startExportTask(skipPhotosSave: skipPhotos) else {
                        throw SmokeHookError.actionUnavailable("Export unavailable (canSave=false)")
                    }
                    guard let exportResult = try await task.value else {
                        throw CancellationError()
                    }
                    print(String(format: "GW export_ms=%.1f saved=%@", exportResult.exportMilliseconds, exportResult.savedToPhotos ? "1" : "0"))
                    fflush(stdout)
                    if let tempURL = exportResult.exportedFileURL {
                        try? FileManager.default.removeItem(at: tempURL)
                    }
                }

                if config.runDone {
                    guard let task = startSaveDraftTask() else {
                        throw SmokeHookError.actionUnavailable("Done unavailable (canSave=false)")
                    }
                    guard let savedDraft = try await task.value else {
                        throw CancellationError()
                    }
                    print("GW done draft=\(savedDraft.id.uuidString)")
                    fflush(stdout)
                }
            }
        } catch {
            print("GW error=\(error.localizedDescription)")
            fflush(stdout)
            errorMessage = error.localizedDescription
            isLoadingPhoto = false
            if config.runDraftSelfTest {
                exit(1)
            }
        }
    }

    private func runDraftSelfTestFlow(sessionID: UUID) async {
        guard let engine else {
            print("GW error=GlassworkEngine unavailable")
            fflush(stdout)
            exit(1)
        }

        let expected = DraftSettings(
            lensID: selectedLensID,
            stop: selectedStop,
            focusPointX: Double(focusPoint.x),
            focusPointY: Double(focusPoint.y),
            focusDistanceMeters: focusDistanceMeters,
            mapping: selectedMapping,
            colorProfileID: selectedColorProfileID
        )

        var createdDraftID: UUID?
        do {
            let artifacts = try await engine.makeDraftArtifacts(thumbnailMaxLongEdge: 512.0)
            let created = try await persistCurrentDraft(
                settings: expected,
                artifacts: artifacts,
                sessionID: sessionID
            )
            createdDraftID = created.id

            let listed = draftStore.list()
            guard let found = listed.first(where: { $0.id == created.id }) else {
                throw DraftError.draftNotFound(created.id)
            }

            // Close and perturb controls so reload must genuinely restore every saved setting.
            closeEditor(clearToast: true)
            if let pendingCleanup = clearSessionTask {
                await pendingCleanup.value
                clearSessionTask = nil
            }
            selectedLensID = LensOption.bypassID
            selectedStop = 5.6
            selectedMapping = (expected.mapping == .realDistance) ? .equivalentMagnification : .realDistance
            selectedColorProfileID = (expected.colorProfileID == ColorProfileOption.nativeID)
                ? ColorProfileOption.leicaStandardID
                : ColorProfileOption.nativeID
            focusPoint = CGPoint(x: 0.1, y: 0.1)
            focusDistanceMeters = 9.9

            await openDraft(id: found.id)

            guard errorMessage == nil, unopenableDraftAlert == nil else {
                throw DraftError.invalidDraftMetadata("reopen failed: \(unopenableDraftAlert?.reason ?? errorMessage ?? "unknown")")
            }
            let focusDistanceMatches: Bool
            if expected.focusDistanceMeters.isInfinite {
                focusDistanceMatches = focusDistanceMeters.isInfinite
            } else {
                focusDistanceMatches = focusDistanceMeters.isFinite
                    && abs(focusDistanceMeters - expected.focusDistanceMeters) < 1e-3
            }

            let allMatched = activeDraftID == created.id
                && originalTexture != nil
                && selectedLensID == expected.lensID
                && abs(selectedStop - expected.stop) < 1e-3
                && selectedMapping == expected.mapping
                && selectedColorProfileID == expected.colorProfileID
                && abs(Double(focusPoint.x) - expected.focusPointX) < 1e-5
                && abs(Double(focusPoint.y) - expected.focusPointY) < 1e-5
                && focusDistanceMatches

            try draftStore.delete(id: created.id)
            createdDraftID = nil
            refreshDrafts()

            guard allMatched else {
                print("GW error=draft settings mismatch after reload")
                fflush(stdout)
                exit(1)
            }

            print(
                String(
                    format: "GW draft ok id=%@ lens=%@ stop=%.1f color=%@",
                    created.id.uuidString,
                    selectedLensID,
                    selectedStop,
                    selectedColorProfileID
                )
            )
            fflush(stdout)
            exit(0)
        } catch {
            if let id = createdDraftID {
                try? draftStore.delete(id: id)
            }
            print("GW error=\(error.localizedDescription)")
            fflush(stdout)
            exit(1)
        }
    }
    #endif
}
