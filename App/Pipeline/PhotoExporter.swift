import CoreImage
import Foundation
import ImageIO
import Metal
import Photos

enum PhotoExporterError: Error, LocalizedError {
    case ciImageCreationFailed
    case thumbnailEncodingFailed
    case photoLibraryPermissionDenied
    case saveFailed(String)

    var errorDescription: String? {
        switch self {
        case .ciImageCreationFailed:
            return "Failed to convert rendered Metal texture to Core Image."
        case .thumbnailEncodingFailed:
            return "Failed to encode draft JPEG thumbnail."
        case .photoLibraryPermissionDenied:
            return "Photo Library add permission was denied."
        case .saveFailed(let reason):
            return "Failed to save photo: \(reason)."
        }
    }
}

enum PhotoExporter {
    /// Exports a Display P3 `MTLTexture` to a 10-bit Display P3 HEIC file preserving source EXIF/GPS
    /// with orientation set to 1, and saves to Photos via `PHAssetCreationRequest` (unless
    /// `skipPhotosSave` is true). When `skipToneMap` is true, a non-native colour profile's tone curve
    /// already produced SDR display-linear Display P3 `[0, 1]` (`renderedInput == false`) so export skips
    /// highlight rolloff; native and rendered inputs (`renderedInput == true`) keep `export_tonemap_p3`.
    nonisolated(nonsending) static func exportHEIC10(
        renderedTexture: any MTLTexture,
        sourceProperties: ImagePropertiesBox,
        metal: MetalContext,
        skipToneMap: Bool = false,
        skipPhotosSave: Bool = false
    ) async throws -> (savedToPhotos: Bool, fileURL: URL?) {
        let width = renderedTexture.width
        let height = renderedTexture.height

        let exportInputTexture: any MTLTexture
        if skipToneMap {
            exportInputTexture = renderedTexture
        } else {
            // Apply gentle highlight rolloff into [0, 1] linear Display P3 before 10-bit HEIC encoding
            let tonemapped = try metal.makeTexture2D(
                width: width,
                height: height,
                pixelFormat: .rgba16Float,
                usage: [.shaderRead, .shaderWrite],
                storageMode: .private
            )

            guard let cb = metal.commandQueue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                throw MetalContextError.commandQueueUnavailable
            }

            var params = ExportToneMapParams(width: UInt32(width), height: UInt32(height), applySRGBOETF: 0)
            enc.setComputePipelineState(metal.exportToneMapP3PSO)
            enc.setTexture(renderedTexture, index: 0)
            enc.setTexture(tonemapped, index: 1)
            enc.setBytes(&params, length: MemoryLayout<ExportToneMapParams>.stride, index: 0)
            MetalContext.dispatch2D(encoder: enc, pipeline: metal.exportToneMapP3PSO, width: width, height: height)
            enc.endEncoding()
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                cb.addCompletedHandler { _ in cont.resume() }
                cb.commit()
            }
            try MetalContext.checkCommandBuffer(cb, label: "PhotoExporter.exportHEIC10")
            exportInputTexture = tonemapped
        }

        guard let rawCI = CIImage(
            mtlTexture: exportInputTexture,
            options: [.colorSpace: metal.extendedLinearP3]
        ) else {
            throw PhotoExporterError.ciImageCreationFailed
        }

        // Metal top-left origin -> upright Core Image orientation
        let uprightCI = rawCI.oriented(.downMirrored)
        let mergedProperties = buildExportProperties(
            source: sourceProperties.properties,
            width: width,
            height: height
        )
        let finalCI = uprightCI.settingProperties(mergedProperties)

        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("Glasswork-\(UUID().uuidString).heic")

        let qualityKey = CIImageRepresentationOption(
            rawValue: kCGImageDestinationLossyCompressionQuality as String
        )
        try metal.ciContext.writeHEIF10Representation(
            of: finalCI,
            to: tempURL,
            colorSpace: metal.displayP3,
            options: [qualityKey: 0.92]
        )

        if skipPhotosSave {
            return (false, tempURL)
        }

        defer {
            try? FileManager.default.removeItem(at: tempURL)
        }

        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw PhotoExporterError.photoLibraryPermissionDenied
        }

        try Task.checkCancellation()

        do {
            try await PHPhotoLibrary.shared().performChanges {
                let request = PHAssetCreationRequest.forAsset()
                let resourceOptions = PHAssetResourceCreationOptions()
                resourceOptions.shouldMoveFile = false
                request.addResource(with: .photo, fileURL: tempURL, options: resourceOptions)
            }
        } catch {
            throw PhotoExporterError.saveFailed(error.localizedDescription)
        }

        return (true, nil)
    }

    /// Renders an sRGB JPEG thumbnail (capped at `maxLongEdge` px on the long edge) from a rendered
    /// preview Metal texture (extended linear Display P3).
    static func renderThumbnailJPEG(
        renderedTexture: any MTLTexture,
        metal: MetalContext,
        skipToneMap: Bool = false,
        maxLongEdge: CGFloat = 512.0,
        quality: CGFloat = 0.85
    ) throws -> Data {
        let w = renderedTexture.width
        let h = renderedTexture.height

        let renderInputTexture: any MTLTexture
        if skipToneMap {
            renderInputTexture = renderedTexture
        } else {
            let tonemapped = try metal.makeTexture2D(
                width: w,
                height: h,
                pixelFormat: .rgba16Float,
                usage: [.shaderRead, .shaderWrite],
                storageMode: .private
            )
            guard let cb = metal.commandQueue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                throw MetalContextError.commandQueueUnavailable
            }

            var params = ExportToneMapParams(width: UInt32(w), height: UInt32(h), applySRGBOETF: 0)
            enc.setComputePipelineState(metal.exportToneMapP3PSO)
            enc.setTexture(renderedTexture, index: 0)
            enc.setTexture(tonemapped, index: 1)
            enc.setBytes(&params, length: MemoryLayout<ExportToneMapParams>.stride, index: 0)
            MetalContext.dispatch2D(encoder: enc, pipeline: metal.exportToneMapP3PSO, width: w, height: h)
            enc.endEncoding()
            try MetalContext.commitAndWait(cb, label: "PhotoExporter.renderThumbnailJPEG")
            renderInputTexture = tonemapped
        }

        guard let rawCI = CIImage(
            mtlTexture: renderInputTexture,
            options: [.colorSpace: metal.extendedLinearP3]
        )?.oriented(.downMirrored) else {
            throw PhotoExporterError.ciImageCreationFailed
        }

        let origin = rawCI.extent.origin
        let normalizedCI: CIImage
        if origin.x == 0 && origin.y == 0 {
            normalizedCI = rawCI
        } else {
            normalizedCI = rawCI.transformed(by: CGAffineTransform(translationX: -origin.x, y: -origin.y))
        }

        let longEdge = max(CGFloat(w), CGFloat(h))
        let scale = longEdge > maxLongEdge ? (maxLongEdge / longEdge) : 1.0
        let thumbW = max(2, Int((CGFloat(w) * scale).rounded()))
        let thumbH = max(2, Int((CGFloat(h) * scale).rounded()))
        let sx = CGFloat(thumbW) / CGFloat(w)
        let sy = CGFloat(thumbH) / CGFloat(h)

        let scaledCI = normalizedCI
            .samplingLinear()
            .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            .cropped(to: CGRect(x: 0, y: 0, width: thumbW, height: thumbH))

        let qualityKey = CIImageRepresentationOption(
            rawValue: kCGImageDestinationLossyCompressionQuality as String
        )
        guard let jpegData = metal.ciContext.jpegRepresentation(
            of: scaledCI,
            colorSpace: metal.sRGB,
            options: [qualityKey: quality]
        ), !jpegData.isEmpty else {
            throw PhotoExporterError.thumbnailEncodingFailed
        }
        return jpegData
    }

    #if DEBUG
    /// Writes 8-bit sRGB `GW-render.png` and Turbo-colormapped `GW-depth.png`
    /// into the app's Documents directory for simulator smoke verification.
    static func writeDebugSmokePNGs(
        renderedTexture: any MTLTexture,
        depthTexture: any MTLTexture,
        focusDistanceMeters: Float,
        metal: MetalContext,
        skipToneMap: Bool = false
    ) throws -> (renderURL: URL, depthURL: URL) {
        let docsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let renderURL = docsURL.appendingPathComponent("GW-render.png")
        let depthURL = docsURL.appendingPathComponent("GW-depth.png")

        let w = renderedTexture.width
        let h = renderedTexture.height

        // 1. Optional tone-map for native and rendered inputs; non-native RAW renders already ran the profile tone curve into [0, 1]
        let renderInputTexture: any MTLTexture
        let tonemapped: (any MTLTexture)?
        if skipToneMap {
            tonemapped = nil
            renderInputTexture = renderedTexture
        } else {
            let tm = try metal.makeTexture2D(
                width: w,
                height: h,
                pixelFormat: .rgba16Float,
                usage: [.shaderRead, .shaderWrite],
                storageMode: .private
            )
            tonemapped = tm
            renderInputTexture = tm
        }
        // 2. Render Turbo depth colormap (already sRGB-encoded in [0, 1])
        let turboTex = try metal.makeTexture2D(
            width: depthTexture.width,
            height: depthTexture.height,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead, .shaderWrite],
            storageMode: .private
        )

        guard let cb = metal.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            throw MetalContextError.commandQueueUnavailable
        }

        if let tonemapped {
            var tmParams = ExportToneMapParams(width: UInt32(w), height: UInt32(h), applySRGBOETF: 0)
            enc.setComputePipelineState(metal.exportToneMapP3PSO)
            enc.setTexture(renderedTexture, index: 0)
            enc.setTexture(tonemapped, index: 1)
            enc.setBytes(&tmParams, length: MemoryLayout<ExportToneMapParams>.stride, index: 0)
            MetalContext.dispatch2D(encoder: enc, pipeline: metal.exportToneMapP3PSO, width: w, height: h)
        }

        var turboParams = DepthTurboParams(
            width: UInt32(depthTexture.width),
            height: UInt32(depthTexture.height),
            focusDistanceMeters: focusDistanceMeters
        )
        enc.setComputePipelineState(metal.depthRenderTurboPSO)
        enc.setTexture(depthTexture, index: 0)
        enc.setTexture(turboTex, index: 1)
        enc.setBytes(&turboParams, length: MemoryLayout<DepthTurboParams>.stride, index: 0)
        MetalContext.dispatch2D(
            encoder: enc,
            pipeline: metal.depthRenderTurboPSO,
            width: depthTexture.width,
            height: depthTexture.height
        )

        enc.endEncoding()
        try MetalContext.commitAndWait(cb, label: "PhotoExporter.writeDebugSmokePNGs")

        guard let renderCI = CIImage(
            mtlTexture: renderInputTexture,
            options: [.colorSpace: metal.extendedLinearP3]
        )?.oriented(.downMirrored) else {
            throw PhotoExporterError.ciImageCreationFailed
        }
        try metal.ciContext.writePNGRepresentation(
            of: renderCI,
            to: renderURL,
            format: .RGBA8,
            colorSpace: metal.sRGB,
            options: [:]
        )

        guard let depthCI = CIImage(
            mtlTexture: turboTex,
            options: [.colorSpace: metal.sRGB]
        )?.oriented(.downMirrored) else {
            throw PhotoExporterError.ciImageCreationFailed
        }
        try metal.ciContext.writePNGRepresentation(
            of: depthCI,
            to: depthURL,
            format: .RGBA8,
            colorSpace: metal.sRGB,
            options: [:]
        )

        return (renderURL, depthURL)
    }
    #endif

    private static func buildExportProperties(
        source: [CFString: Any],
        width: Int,
        height: Int
    ) -> [String: Any] {
        var props: [String: Any] = [:]
        for (k, v) in source {
            props[k as String] = v
        }

        // Preserve EXIF/GPS while setting orientation = 1 and matching rendered pixel dimensions
        props[kCGImagePropertyOrientation as String] = 1
        props[kCGImagePropertyPixelWidth as String] = width
        props[kCGImagePropertyPixelHeight as String] = height

        if var tiff = props[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
            tiff[kCGImagePropertyTIFFOrientation as String] = 1
            tiff[kCGImagePropertyTIFFSoftware as String] = "Glasswork"
            props[kCGImagePropertyTIFFDictionary as String] = tiff
        } else {
            props[kCGImagePropertyTIFFDictionary as String] = [
                kCGImagePropertyTIFFOrientation as String: 1,
                kCGImagePropertyTIFFSoftware as String: "Glasswork",
            ]
        }

        if var exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] {
            exif[kCGImagePropertyExifPixelXDimension as String] = width
            exif[kCGImagePropertyExifPixelYDimension as String] = height
            props[kCGImagePropertyExifDictionary as String] = exif
        }

        // Remove stale embedded thumbnail/maker metadata keys that can conflict with new dimensions
        props.removeValue(forKey: "ProfileName")
        return props
    }
}
