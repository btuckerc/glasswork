import CoreImage
import CoreTransferable
import Foundation
import GlassworkCore
import ImageIO
import Metal
import UniformTypeIdentifiers

/// Preserves original raw DNG or HDR HEIC bytes when picking from `PhotosPicker`.
struct PickedPhotoPayload: Transferable, Sendable {
    let data: Data
    let contentType: UTType

    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(importedContentType: .rawImage) { data in
            PickedPhotoPayload(data: data, contentType: .rawImage)
        }
        DataRepresentation(importedContentType: .heic) { data in
            PickedPhotoPayload(data: data, contentType: .heic)
        }
        DataRepresentation(importedContentType: .jpeg) { data in
            PickedPhotoPayload(data: data, contentType: .jpeg)
        }
        DataRepresentation(importedContentType: .png) { data in
            PickedPhotoPayload(data: data, contentType: .png)
        }
        DataRepresentation(importedContentType: .image) { data in
            PickedPhotoPayload(data: data, contentType: .image)
        }
    }
}

enum PhotoLoaderError: Error, LocalizedError {
    case unreadableImageData
    case decodeFailed
    case invalidDimensions

    var errorDescription: String? {
        switch self {
        case .unreadableImageData:
            return "Could not read image data."
        case .decodeFailed:
            return "Failed to decode photo into linear Display P3."
        case .invalidDimensions:
            return "Photo has invalid dimensions."
        }
    }
}

struct LoadedPhoto {
    let previewTexture: any MTLTexture // rgba16Float, scene-linear extended Display P3, long edge <= 2048
    let exportTexture: any MTLTexture  // rgba16Float, scene-linear extended Display P3, <= 12 MP
    let fPxPreview: Float
    let fPxExport: Float
    let metadata: PhotoMetadata
    let sourceProperties: ImagePropertiesBox
    let resolvedUTTypeIdentifier: String
}

enum PhotoLoader {
    static let previewMaxLongEdge: CGFloat = 2048.0
    static let exportMaxPixels: CGFloat = 12_000_000.0
    static let maxTextureDimension: CGFloat = 16_384.0
    static let validFocalLength35mmRange: ClosedRange<Float> = 8.0 ... 1200.0

    static func load(
        fileURL: URL,
        typeHint: UTType?,
        metal: MetalContext
    ) throws -> LoadedPhoto {
        guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              values.isRegularFile == true,
              let size = values.fileSize,
              size > 0
        else {
            throw PhotoLoaderError.unreadableImageData
        }

        let source = CGImageSourceCreateWithURL(fileURL as CFURL, nil)
        return try decodePhoto(
            source: source,
            typeHint: typeHint,
            makeRAWFilter: { _ in CIRAWFilter(imageURL: fileURL) },
            makeCIImage: { options in CIImage(contentsOf: fileURL, options: options) },
            metal: metal
        )
    }

    static func load(
        data: Data,
        typeHint: UTType?,
        metal: MetalContext
    ) throws -> LoadedPhoto {
        guard !data.isEmpty else {
            throw PhotoLoaderError.unreadableImageData
        }

        let source = CGImageSourceCreateWithData(data as CFData, nil)
        return try decodePhoto(
            source: source,
            typeHint: typeHint,
            makeRAWFilter: { resolvedType in CIRAWFilter(imageData: data, identifierHint: resolvedType?.identifier) },
            makeCIImage: { options in CIImage(data: data, options: options) },
            metal: metal
        )
    }

    private static func decodePhoto(
        source: CGImageSource?,
        typeHint: UTType?,
        makeRAWFilter: (UTType?) -> CIRAWFilter?,
        makeCIImage: ([CIImageOption: Any]) -> CIImage?,
        metal: MetalContext
    ) throws -> LoadedPhoto {
        // Inspect container metadata & exact UTType via ImageIO at the primary image index
        let detectedTypeID = source.flatMap { CGImageSourceGetType($0) as String? }
        let resolvedType: UTType? = detectedTypeID.flatMap(UTType.init) ?? typeHint

        let primaryIndex: Int
        if let src = source {
            let imageCount = CGImageSourceGetCount(src)
            if imageCount > 0 {
                let idx = CGImageSourceGetPrimaryImageIndex(src)
                primaryIndex = idx < imageCount ? idx : 0
            } else {
                primaryIndex = 0
            }
        } else {
            primaryIndex = 0
        }

        // The export carries these properties (EXIF, GPS); refuse rather than silently drop them.
        guard let src = source,
              let propertiesDict = CGImageSourceCopyPropertiesAtIndex(src, primaryIndex, nil) as? [CFString: Any]
        else {
            throw PhotoLoaderError.unreadableImageData
        }

        // Extract EXIF FocalLenIn35mmFilm (validated to 8...1200 mm, else default 24) and native FNumber
        var focalLength35mm: Float?
        var nativeFNumber: Float?
        if let exif = propertiesDict[kCGImagePropertyExifDictionary] as? [CFString: Any] {
            if let f35 = (exif[kCGImagePropertyExifFocalLenIn35mmFilm] as? NSNumber)?.floatValue,
               f35.isFinite, validFocalLength35mmRange.contains(f35)
            {
                focalLength35mm = f35
            }
            if let fn = (exif[kCGImagePropertyExifFNumber] as? NSNumber)?.floatValue,
               fn.isFinite, fn > 0
            {
                nativeFNumber = fn
            }
        }

        let isRAW = resolvedType?.conforms(to: .rawImage) ?? false
        let decodedCI: CIImage
        let sourceKind: PhotoSourceKind

        if isRAW, let rawFilter = makeRAWFilter(resolvedType) {
            rawFilter.boostAmount = 0.0
            rawFilter.extendedDynamicRangeAmount = 1.0
            if rawFilter.isLocalToneMapSupported {
                rawFilter.localToneMapAmount = 0.0
            }

            // Cap decode resolution at 12 MP (and <= 16384 per axis) at the RAW filter level when possible
            if let probe = rawFilter.outputImage {
                let probeW = probe.extent.width
                let probeH = probe.extent.height
                let probePixels = probeW * probeH
                let probeMaxAxis = max(probeW, probeH)
                var rawScale: CGFloat = 1.0
                if probePixels > exportMaxPixels {
                    rawScale = min(rawScale, sqrt(exportMaxPixels / probePixels))
                }
                if probeMaxAxis > maxTextureDimension {
                    rawScale = min(rawScale, maxTextureDimension / probeMaxAxis)
                }
                if rawScale < 1.0 {
                    rawFilter.scaleFactor = Float(rawScale)
                }
            }

            guard let rawOutput = rawFilter.outputImage else {
                throw PhotoLoaderError.decodeFailed
            }
            decodedCI = normalizeOrigin(rawOutput)
            sourceKind = .raw
        } else {
            let options: [CIImageOption: Any] = [
                .expandToHDR: true,
                .applyOrientationProperty: true,
            ]
            guard let ci = makeCIImage(options) else {
                throw PhotoLoaderError.decodeFailed
            }
            decodedCI = normalizeOrigin(ci)
            if ci.contentHeadroom > 1.05 {
                sourceKind = .hdr
            } else if let src = source,
                      detectGainMapAuxiliary(
                          source: src,
                          primaryIndex: primaryIndex,
                          imageProperties: propertiesDict
                      )
            {
                sourceKind = .hdr
            } else {
                sourceKind = .sdr
            }
        }

        let srcW = decodedCI.extent.width
        let srcH = decodedCI.extent.height
        guard srcW >= 2, srcH >= 2 else {
            throw PhotoLoaderError.invalidDimensions
        }

        // Export dimensions (capped at 12 MP and <= 16384 per axis, floored so w*h <= cap)
        let maxPixelsInt = Int(exportMaxPixels)
        let maxAxisInt = Int(maxTextureDimension)
        let totalPixels = srcW * srcH
        let maxAxis = max(srcW, srcH)
        var exportScale: CGFloat = 1.0
        if totalPixels > exportMaxPixels {
            exportScale = min(exportScale, sqrt(exportMaxPixels / totalPixels))
        }
        if maxAxis > maxTextureDimension {
            exportScale = min(exportScale, maxTextureDimension / maxAxis)
        }
        var exportW = max(2, min(maxAxisInt, Int(floor(srcW * exportScale))))
        var exportH = max(2, min(maxAxisInt, Int(floor(srcH * exportScale))))
        if exportW * exportH > maxPixelsInt {
            if exportW >= exportH {
                exportW = max(2, maxPixelsInt / exportH)
            } else {
                exportH = max(2, maxPixelsInt / exportW)
            }
        }

        // Preview dimensions (long edge <= 2048)
        let longEdge = max(srcW, srcH)
        let previewScale: CGFloat = longEdge > previewMaxLongEdge ? (previewMaxLongEdge / longEdge) : 1.0
        let previewW = max(2, Int((srcW * previewScale).rounded()))
        let previewH = max(2, Int((srcH * previewScale).rounded()))

        let exportCI = scaleImage(decodedCI, targetWidth: exportW, targetHeight: exportH)
        let previewCI = scaleImage(decodedCI, targetWidth: previewW, targetHeight: previewH)

        let exportTex = try metal.makeTexture2D(
            width: exportW,
            height: exportH,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead, .shaderWrite, .renderTarget],
            storageMode: .private
        )
        let previewTex = try metal.makeTexture2D(
            width: previewW,
            height: previewH,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead, .shaderWrite, .renderTarget],
            storageMode: .private
        )

        guard let cb = metal.commandQueue.makeCommandBuffer() else {
            throw MetalContextError.commandQueueUnavailable
        }

        let exportDest = CIRenderDestination(mtlTexture: exportTex, commandBuffer: cb)
        exportDest.isFlipped = true
        exportDest.colorSpace = metal.extendedLinearP3

        let previewDest = CIRenderDestination(mtlTexture: previewTex, commandBuffer: cb)
        previewDest.isFlipped = true
        previewDest.colorSpace = metal.extendedLinearP3

        let exportTask = try metal.ciContext.startTask(toRender: exportCI, to: exportDest)
        let previewTask = try metal.ciContext.startTask(toRender: previewCI, to: previewDest)

        cb.commit()
        _ = try exportTask.waitUntilCompleted()
        _ = try previewTask.waitUntilCompleted()
        cb.waitUntilCompleted()
        try MetalContext.checkCommandBuffer(cb, label: "PhotoLoader")

        let effectiveF35 = focalLength35mm ?? LensMath.defaultEquivalent35mmMM
        let fPxPreview = LensMath.fPx(fromEquivalent35mm: focalLength35mm, width: previewW, height: previewH)
        let fPxExport = LensMath.fPx(fromEquivalent35mm: focalLength35mm, width: exportW, height: exportH)

        let metadata = PhotoMetadata(
            focalLength35mm: effectiveF35,
            focalLengthExifPresent: focalLength35mm != nil,
            nativeFNumber: nativeFNumber,
            sourceKind: sourceKind,
            previewWidth: previewW,
            previewHeight: previewH,
            exportWidth: exportW,
            exportHeight: exportH
        )

        let resolvedUTTypeIdentifier = resolvedType?.identifier ?? typeHint?.identifier ?? UTType.data.identifier

        return LoadedPhoto(
            previewTexture: previewTex,
            exportTexture: exportTex,
            fPxPreview: fPxPreview,
            fPxExport: fPxExport,
            metadata: metadata,
            sourceProperties: ImagePropertiesBox(properties: propertiesDict),
            resolvedUTTypeIdentifier: resolvedUTTypeIdentifier
        )
    }

    private static func detectGainMapAuxiliary(
        source: CGImageSource,
        primaryIndex: Int,
        imageProperties: [CFString: Any]
    ) -> Bool {
        let appleType = kCGImageAuxiliaryDataTypeHDRGainMap as String
        let isoType = kCGImageAuxiliaryDataTypeISOGainMap as String

        func arrayHasGainMap(_ entries: [[String: Any]]) -> Bool {
            entries.contains { entry in
                guard let typeStr = entry[kCGImagePropertyAuxiliaryDataType as String] as? String else {
                    return false
                }
                return typeStr == appleType || typeStr == isoType
            }
        }

        // Prefer metadata-only inspection (avoids decoding auxiliary gain-map payload)
        if let auxArray = imageProperties[kCGImagePropertyAuxiliaryData] as? [[String: Any]] {
            return arrayHasGainMap(auxArray)
        }

        if let containerProps = CGImageSourceCopyProperties(source, nil) as? [String: Any] {
            let fileContents = containerProps[kCGImagePropertyFileContentsDictionary as String] as? [String: Any]
            let images = (fileContents?[kCGImagePropertyImages as String] as? [[String: Any]])
                ?? (containerProps[kCGImagePropertyImages as String] as? [[String: Any]])
            if let images, !images.isEmpty {
                let primaryMeta = images.first(where: {
                    ($0[kCGImagePropertyImageIndex as String] as? NSNumber)?.intValue == primaryIndex
                }) ?? (primaryIndex < images.count ? images[primaryIndex] : nil)
                if let auxArray = primaryMeta?[kCGImagePropertyAuxiliaryData as String] as? [[String: Any]] {
                    return arrayHasGainMap(auxArray)
                }
                return false
            }
        }

        // Fallback when container properties do not enumerate auxiliary items
        return CGImageSourceCopyAuxiliaryDataInfoAtIndex(
            source,
            primaryIndex,
            kCGImageAuxiliaryDataTypeHDRGainMap
        ) != nil || CGImageSourceCopyAuxiliaryDataInfoAtIndex(
            source,
            primaryIndex,
            kCGImageAuxiliaryDataTypeISOGainMap
        ) != nil
    }

    private static func normalizeOrigin(_ image: CIImage) -> CIImage {
        let origin = image.extent.origin
        if origin.x == 0 && origin.y == 0 {
            return image
        }
        return image.transformed(by: CGAffineTransform(translationX: -origin.x, y: -origin.y))
    }

    private static func scaleImage(_ image: CIImage, targetWidth: Int, targetHeight: Int) -> CIImage {
        let curW = image.extent.width
        let curH = image.extent.height
        let sx = CGFloat(targetWidth) / curW
        let sy = CGFloat(targetHeight) / curH
        if abs(sx - 1.0) < 1e-4 && abs(sy - 1.0) < 1e-4 {
            return image.cropped(to: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))
        }
        let scaled = image
            .samplingLinear()
            .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        return normalizeOrigin(scaled)
            .cropped(to: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))
    }
}
