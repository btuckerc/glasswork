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
    private let depthEstimator: DepthEstimator
    private let upsampler: GuidedFilterUpsampler
    private let renderer: BokehRenderer

    private var activePhoto: LoadedPhoto?
    private var activeDepth: GuidedDepthResult?
    private var lastPreviewRendered: (any MTLTexture)?

    init() throws {
        let metal = try MetalContext()
        self.metal = metal
        self.psfBank = try PSFBankGPU(metal: metal)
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

    func clearSession() {
        activePhoto = nil
        activeDepth = nil
        lastPreviewRendered = nil
    }

    func loadAndEstimateDepth(
        data: Data,
        typeHint: UTType?,
        initialFocusPoint: CGPoint = CGPoint(x: 0.5, y: 0.5)
    ) throws -> SessionLoadOutput {
        let photo = try PhotoLoader.load(data: data, typeHint: typeHint, metal: metal)
        let modelOutput = try depthEstimator.estimate(
            sourceTexture: photo.previewTexture,
            fPxSource: photo.fPxPreview
        )
        let guided = try upsampler.upsamplePreview(
            previewLinearRGB: photo.previewTexture,
            modelOutput: modelOutput
        )

        self.activePhoto = photo
        self.activeDepth = guided
        self.lastPreviewRendered = photo.previewTexture

        let initialFocusM = GuidedFilterUpsampler.sampleMedianDepthMeters(
            from: guided.previewDepthTexture,
            normalizedPoint: initialFocusPoint
        )

        return SessionLoadOutput(
            metadata: photo.metadata,
            previewOriginal: TextureBox(texture: photo.previewTexture),
            previewDepth: TextureBox(texture: guided.previewDepthTexture),
            depthMilliseconds: guided.depthMilliseconds,
            initialFocusDistanceMeters: initialFocusM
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

        let (tex, ms) = try renderer.render(
            sourceTexture: photo.previewTexture,
            depthTexture: depth.previewDepthTexture,
            fPx: photo.fPxPreview,
            lens: gpuLens,
            stop: settings.stop,
            focusDistanceMeters: settings.focusDistanceMeters,
            mapping: settings.mapping,
            isExport: false
        )

        self.lastPreviewRendered = tex
        return PreviewRenderOutput(
            renderedTexture: TextureBox(texture: tex),
            renderMilliseconds: ms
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
        progress(0.05)

        let fullDepthTex = try upsampler.evaluateFullResDepth(
            exportLinearRGB: photo.exportTexture,
            guided: depth
        )
        progress(0.12)

        let gpuLens: PSFLensGPU? = (settings.lensID == LensOption.bypassID)
            ? nil
            : psfBank.lens(id: settings.lensID)

        let (renderedTex, _) = try renderer.render(
            sourceTexture: photo.exportTexture,
            depthTexture: fullDepthTex,
            fPx: photo.fPxExport,
            lens: gpuLens,
            stop: settings.stop,
            focusDistanceMeters: settings.focusDistanceMeters,
            mapping: settings.mapping,
            isExport: true,
            progress: { layerProgress in
                progress(0.12 + layerProgress * 0.78)
            }
        )

        progress(0.92)
        let (saved, fileURL) = try await PhotoExporter.exportHEIC10(
            renderedTexture: renderedTex,
            sourceProperties: photo.sourceProperties,
            metal: metal,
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
            metal: metal
        )
    }
    #endif
}
