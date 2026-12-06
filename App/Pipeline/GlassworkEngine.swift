import CoreGraphics
import Foundation
import GlassworkCore
import Metal
import UniformTypeIdentifiers

enum GlassworkEngineError: Error, LocalizedError {
    case noPhotoLoaded
    case depthUnavailable

    var errorDescription: String? {
        switch self {
        case .noPhotoLoaded:
            return "No photo is currently loaded."
        case .depthUnavailable:
            return "Depth map has not been computed yet."
        }
    }
}

/// Dedicated actor owning all Metal, Core Image, and Core ML resources for strict Swift 6 safety.
actor GlassworkEngine {
    private let metal: MetalContext
    private let psfBank: PSFBankGPU
    private let colorBank: ColorProfileBankGPU
    private let depthEstimator: DepthEstimator
    private let upsampler: GuidedFilterUpsampler
    private let renderer: BokehRenderer

    private var activePhoto: LoadedPhoto?
    private var activeDepth: GuidedDepthResult?
    private var activeDepthCache: DraftDepthCache?
    private var lastPreviewRendered: (any MTLTexture)?
    private var lastPreviewIsDisplayLinear: Bool = false

    init() throws {
        let metal = try MetalContext()
        self.metal = metal
        self.psfBank = try PSFBankGPU(metal: metal)
        self.colorBank = try ColorProfileBankGPU(metal: metal)
        self.depthEstimator = try DepthEstimator(metal: metal)
        self.upsampler = GuidedFilterUpsampler(metal: metal)
        self.renderer = BokehRenderer(metal: metal)
    }

    func availableLenses() -> [LensOption] {
        psfBank.lensOptions
    }

    func defaultLens() -> LensOption {
        psfBank.defaultLensOption
    }

    func availableColorProfiles() -> [ColorProfileOption] {
        colorBank.colorOptions
    }

    func defaultColorProfile() -> ColorProfileOption {
        colorBank.defaultColorOption
    }

    func clearSession() {
        activePhoto = nil
        activeDepth = nil
        activeDepthCache = nil
        lastPreviewRendered = nil
        lastPreviewIsDisplayLinear = false
        renderer.releaseScratchResources()
        depthEstimator.unloadModel()
    }

    func loadAndEstimateDepth(
        fileURL: URL,
        typeHint: UTType?,
        initialFocusPoint: CGPoint = CGPoint(x: 0.5, y: 0.5),
        cachedDepth: DraftDepthCache? = nil
    ) throws -> SessionLoadOutput {
        let photo = try PhotoLoader.load(fileURL: fileURL, typeHint: typeHint, metal: metal)
        return try estimateDepthAndStoreSession(
            photo: photo,
            initialFocusPoint: initialFocusPoint,
            cachedDepth: cachedDepth
        )
    }

    func loadAndEstimateDepth(
        data: Data,
        typeHint: UTType?,
        initialFocusPoint: CGPoint = CGPoint(x: 0.5, y: 0.5),
        cachedDepth: DraftDepthCache? = nil
    ) throws -> SessionLoadOutput {
        let photo = try PhotoLoader.load(data: data, typeHint: typeHint, metal: metal)
        return try estimateDepthAndStoreSession(
            photo: photo,
            initialFocusPoint: initialFocusPoint,
            cachedDepth: cachedDepth
        )
    }

    private func estimateDepthAndStoreSession(
        photo: LoadedPhoto,
        initialFocusPoint: CGPoint,
        cachedDepth: DraftDepthCache?
    ) throws -> SessionLoadOutput {
        let modelOutput: DepthModelOutput
        if let cachedDepth,
           let restored = try? depthEstimator.makeModelOutput(
               from: cachedDepth,
               sourceTexture: photo.previewTexture,
               expectedFPxSource: photo.fPxPreview
           )
        {
            modelOutput = restored
        } else {
            modelOutput = try depthEstimator.estimate(
                sourceTexture: photo.previewTexture,
                fPxSource: photo.fPxPreview
            )
        }
        let guided = try upsampler.upsamplePreview(
            previewLinearRGB: photo.previewTexture,
            modelOutput: modelOutput
        )

        self.activePhoto = photo
        self.activeDepth = guided
        self.activeDepthCache = modelOutput.depthCache
        self.lastPreviewRendered = photo.previewTexture
        self.lastPreviewIsDisplayLinear = false

        let initialFocusM = GuidedFilterUpsampler.sampleMedianDepthMeters(
            from: guided.previewDepthTexture,
            normalizedPoint: initialFocusPoint
        )

        return SessionLoadOutput(
            metadata: photo.metadata,
            previewOriginal: TextureBox(texture: photo.previewTexture),
            previewDepth: TextureBox(texture: guided.previewDepthTexture),
            depthMilliseconds: guided.depthMilliseconds,
            initialFocusDistanceMeters: initialFocusM,
            resolvedUTTypeIdentifier: photo.resolvedUTTypeIdentifier
        )
    }

    func makeDraftArtifacts(thumbnailMaxLongEdge: CGFloat = 512.0) throws -> DraftArtifacts {
        guard let rendered = lastPreviewRendered ?? activePhoto?.previewTexture else {
            throw GlassworkEngineError.noPhotoLoaded
        }
        let thumbnailJPEG = try PhotoExporter.renderThumbnailJPEG(
            renderedTexture: rendered,
            metal: metal,
            skipToneMap: lastPreviewRendered != nil ? lastPreviewIsDisplayLinear : false,
            maxLongEdge: thumbnailMaxLongEdge
        )
        return DraftArtifacts(
            thumbnailJPEG: thumbnailJPEG,
            depthCache: activeDepthCache
        )
    }

    func sampleFocusDistanceMeters(at normalizedPoint: CGPoint) -> Float {
        guard let depth = activeDepth else { return 2.0 }
        return GuidedFilterUpsampler.sampleMedianDepthMeters(
            from: depth.previewDepthTexture,
            normalizedPoint: normalizedPoint
        )
    }

    func renderPreview(settings: RenderSettings) throws -> PreviewRenderOutput {
        guard let photo = activePhoto else {
            throw GlassworkEngineError.noPhotoLoaded
        }
        guard let depth = activeDepth else {
            throw GlassworkEngineError.depthUnavailable
        }

        let gpuLens: PSFLensGPU? = (settings.lensID == LensOption.bypassID)
            ? nil
            : psfBank.lens(id: settings.lensID)

        let (bokehTex, bokehMS) = try renderer.render(
            sourceTexture: photo.previewTexture,
            depthTexture: depth.previewDepthTexture,
            fPx: photo.fPxPreview,
            lens: gpuLens,
            stop: settings.stop,
            focusDistanceMeters: settings.focusDistanceMeters,
            mapping: settings.mapping,
            isExport: false
        )

        let colorStart = CFAbsoluteTimeGetCurrent()
        let (finalTex, isDisplayLinear) = try colorBank.apply(
            profileID: settings.colorProfileID,
            sourceTexture: bokehTex,
            renderedInput: photo.metadata.sourceKind.isRenderedInput
        )
        let totalMS = bokehMS + (CFAbsoluteTimeGetCurrent() - colorStart) * 1000.0

        self.lastPreviewRendered = finalTex
        self.lastPreviewIsDisplayLinear = isDisplayLinear
        return PreviewRenderOutput(
            renderedTexture: TextureBox(texture: finalTex),
            renderMilliseconds: totalMS,
            isDisplayLinear: isDisplayLinear
        )
    }

    func exportFullResolution(
        settings: RenderSettings,
        skipPhotosSave: Bool = false,
        progress: @escaping @Sendable (Double) -> Void
    ) async throws -> ExportRenderOutput {
        guard let photo = activePhoto else {
            throw GlassworkEngineError.noPhotoLoaded
        }
        guard let depth = activeDepth else {
            throw GlassworkEngineError.depthUnavailable
        }

        let startTime = CFAbsoluteTimeGetCurrent()
        // Release Depth Pro 2 before 12 MP export; full-res depth reuses guided filter coefficients.
        depthEstimator.unloadModel()
        progress(0.05)

        let fullDepthTex = try upsampler.evaluateFullResDepth(
            exportLinearRGB: photo.exportTexture,
            guided: depth
        )
        progress(0.12)

        let gpuLens: PSFLensGPU? = (settings.lensID == LensOption.bypassID)
            ? nil
            : psfBank.lens(id: settings.lensID)

        let (bokehTex, _) = try renderer.render(
            sourceTexture: photo.exportTexture,
            depthTexture: fullDepthTex,
            fPx: photo.fPxExport,
            lens: gpuLens,
            stop: settings.stop,
            focusDistanceMeters: settings.focusDistanceMeters,
            mapping: settings.mapping,
            isExport: true,
            progress: { layerProgress in
                progress(0.12 + layerProgress * 0.76)
            }
        )
        renderer.releaseScratchResources()

        progress(0.90)
        let (finalTex, isDisplayLinear) = try colorBank.apply(
            profileID: settings.colorProfileID,
            sourceTexture: bokehTex,
            renderedInput: photo.metadata.sourceKind.isRenderedInput
        )

        progress(0.93)
        let (saved, fileURL) = try await PhotoExporter.exportHEIC10(
            renderedTexture: finalTex,
            sourceProperties: photo.sourceProperties,
            metal: metal,
            skipToneMap: isDisplayLinear,
            skipPhotosSave: skipPhotosSave
        )
        progress(1.0)

        let elapsedMS = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        return ExportRenderOutput(
            exportMilliseconds: elapsedMS,
            savedToPhotos: saved,
            exportedFileURL: fileURL
        )
    }

    #if DEBUG
    func writeSmokePNGs(focusDistanceMeters: Float) throws -> (renderURL: URL, depthURL: URL) {
        guard let rendered = lastPreviewRendered else {
            throw GlassworkEngineError.noPhotoLoaded
        }
        guard let depth = activeDepth else {
            throw GlassworkEngineError.depthUnavailable
        }
        return try PhotoExporter.writeDebugSmokePNGs(
            renderedTexture: rendered,
            depthTexture: depth.previewDepthTexture,
            focusDistanceMeters: focusDistanceMeters,
            metal: metal,
            skipToneMap: lastPreviewIsDisplayLinear
        )
    }

    func runColorSelfTest() throws -> [ColorSelfTestResult] {
        try colorBank.runSelfTest()
    }
    #endif
}
