import CoreML
import CoreVideo
import Foundation
import GlassworkCore
import Metal

enum DepthEstimatorError: Error, LocalizedError {
    case modelNotFound
    case pixelBufferCreationFailed(CVReturn)
    case metalTextureCacheFailed(CVReturn)
    case invalidModelOutput(String)

    var errorDescription: String? {
        switch self {
        case .modelNotFound:
            return "Depth model depthpro2-b_<H>x<W>_w1.mlmodelc was not found in the app bundle."
        case .pixelBufferCreationFailed(let status):
            return "Failed to allocate CoreML input pixel buffer (CVReturn \(status))."
        case .metalTextureCacheFailed(let status):
            return "Failed to create Metal texture from CVPixelBuffer (CVReturn \(status))."
        case .invalidModelOutput(let reason):
            return "Unexpected Depth Pro 2 output: \(reason)."
        }
    }
}

struct DepthModelOutput {
    let coarseInverseDepthTexture: any MTLTexture // r32Float, size modelWidth x modelHeight
    let modelWidth: Int
    let modelHeight: Int
    let scaledSrcWidth: Float
    let scaledSrcHeight: Float
    let cropOffsetX: Float
    let cropOffsetY: Float
    let fPxModel: Float
    let invDepthToMetricScale: Float // Float(modelWidth) / fPxModel
    let maxMetricInvDepth: Float
    let elapsedMilliseconds: Double
    let depthCache: DraftDepthCache?
}

/// Runs Depth Pro 2 (`depthpro2-b_{768x1024,1024x768}_w1.mlmodelc`) via Core ML on `.cpuAndGPU` with
/// GPU fit-scale + center-pad preprocessing.
final class DepthEstimator {
    private let metal: MetalContext
    private var textureCache: CVMetalTextureCache?
    private var cachedModel: MLModel?
    private var cachedFunctionName: String?

    init(metal: MetalContext) throws {
        self.metal = metal
        var cache: CVMetalTextureCache?
        let status = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, metal.device, nil, &cache)
        guard status == kCVReturnSuccess, let created = cache else {
            throw DepthEstimatorError.metalTextureCacheFailed(status)
        }
        self.textureCache = created
    }

    /// Unloads the cached Depth Pro 2 Core ML model and flushes the Metal texture cache to reclaim memory.
    func unloadModel() {
        cachedModel = nil
        cachedFunctionName = nil
        if let cache = textureCache {
            CVMetalTextureCacheFlush(cache, 0)
        }
    }

    func estimate(
        sourceTexture: any MTLTexture,
        fPxSource: Float
    ) throws -> DepthModelOutput {
        let startTime = CFAbsoluteTimeGetCurrent()

        let srcW = sourceTexture.width
        let srcH = sourceTexture.height
        let isPortrait = srcH >= srcW
        // One single-function package per orientation, named <H>x<W> by the exporter.
        let functionName = isPortrait ? "depthpro2-b_1024x768_w1" : "depthpro2-b_768x1024_w1"

        let model = try loadModel(functionName: functionName)

        // Read actual (H, W) from the loaded function's input description rather than trusting the name.
        let (modelW, modelH) = resolveInputSize(from: model, isPortrait: isPortrait)

        // Fit-scale + center geometry: the whole photo lands inside the model frame (panoramas and
        // non-4:3 photos included); the padding repeats edge pixels via the clamp-to-edge sampler.
        // cropOffset is negative on the padded axis.
        let scale = min(Float(modelW) / Float(srcW), Float(modelH) / Float(srcH))
        let scaledSrcW = Float(srcW) * scale
        let scaledSrcH = Float(srcH) * scale
        let cropOffsetX = (scaledSrcW - Float(modelW)) * 0.5
        let cropOffsetY = (scaledSrcH - Float(modelH)) * 0.5
        let fPxModel = fPxSource * scale

        // Zero-copy IOSurface CVPixelBuffer (OneComponent16Half, W x 3*H)
        let inputPixelBuffer = try makePlanarFloat16PixelBuffer(width: modelW, height: modelH * 3)
        let (inputCVTex, inputMetalTex) = try makeR16FMetalTexture(
            from: inputPixelBuffer,
            width: modelW,
            height: modelH * 3
        )

        // GPU fit-scale + center-pad + linear->gamma [0, 1] planar RGB
        guard let cb = metal.commandQueue.makeCommandBuffer() else {
            throw MetalContextError.commandQueueUnavailable
        }
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw MetalContextError.commandEncoderUnavailable("depthPreprocess")
        }

        var preParams = DepthPreprocessParams(
            modelWidth: UInt32(modelW),
            modelHeight: UInt32(modelH),
            scaledSrcWidth: scaledSrcW,
            scaledSrcHeight: scaledSrcH,
            cropOffsetX: cropOffsetX,
            cropOffsetY: cropOffsetY
        )
        enc.setComputePipelineState(metal.depthPreprocessPSO)
        enc.setTexture(sourceTexture, index: 0)
        enc.setTexture(inputMetalTex, index: 1)
        enc.setBytes(&preParams, length: MemoryLayout<DepthPreprocessParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.depthPreprocessPSO, width: modelW, height: modelH)
        enc.endEncoding()
        try withExtendedLifetime(inputCVTex) {
            try MetalContext.commitAndWait(cb, label: "DepthEstimator.preprocess")
        }

        // Copy the GPU-written planar buffer into a plain float16 MLMultiArray (1, 3, H, W).
        // Wrapping the pixel buffer directly (MLMultiArray(pixelBuffer:shape:)) gave all-zero
        // predictions in the simulator; an explicit copy is cheap (~4.7 MB) and unambiguous.
        let frameArray = try MLMultiArray(
            shape: [1, 3, NSNumber(value: modelH), NSNumber(value: modelW)],
            dataType: .float16
        )
        CVPixelBufferLockBaseAddress(inputPixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(inputPixelBuffer, .readOnly) }
        guard let srcBase = CVPixelBufferGetBaseAddress(inputPixelBuffer) else {
            throw DepthEstimatorError.invalidModelOutput("input pixel buffer has no base address")
        }
        let srcRowBytes = CVPixelBufferGetBytesPerRow(inputPixelBuffer)
        let dstStrides = frameArray.strides.map(\.intValue)
        let rowCopyBytes = modelW * MemoryLayout<UInt16>.stride
        frameArray.withUnsafeMutableBytes { dstRaw, _ in
            guard let dstBase = dstRaw.baseAddress else { return }
            for plane in 0..<3 {
                for y in 0..<modelH {
                    let src = srcBase.advanced(by: (plane * modelH + y) * srcRowBytes)
                    let dstElem = plane * dstStrides[1] + y * dstStrides[2]
                    let dst = dstBase.advanced(by: dstElem * MemoryLayout<UInt16>.stride)
                    dst.copyMemory(from: src, byteCount: rowCopyBytes)
                }
            }
        }
        let inputProvider = try MLDictionaryFeatureProvider(dictionary: [
            "frame": MLFeatureValue(multiArray: frameArray),
        ])

        // Stateless (w=1) vs stateful prediction
        let predictionOutput: any MLFeatureProvider
        if model.modelDescription.stateDescriptionsByName.isEmpty {
            predictionOutput = try model.prediction(from: inputProvider)
        } else {
            let state = model.makeState()
            predictionOutput = try model.prediction(from: inputProvider, using: state)
        }

        guard let invDepthArray = predictionOutput.featureValue(for: "inverse_depth")?.multiArrayValue else {
            throw DepthEstimatorError.invalidModelOutput("Missing 'inverse_depth' MLMultiArray feature")
        }

        var (outW, outH, invDepthFloats) = try extractInverseDepthPlane(from: invDepthArray, expectedW: modelW, expectedH: modelH)
        #if DEBUG
        // The iOS simulator's Core ML returns all zeros for Depth Pro 2 (macOS and devices don't),
        // so simulator smoke runs can inject the same model's output computed on the Mac:
        // -GWInvDepth <path to raw little-endian Float32, modelW x modelH>.
        if let path = UserDefaults.standard.string(forKey: "GWInvDepth"),
           let data = FileManager.default.contents(atPath: path),
           data.count == modelW * modelH * MemoryLayout<Float>.stride {
            invDepthFloats = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            (outW, outH) = (modelW, modelH)
            print("GW injected inverse depth from \(path)")
        }
        #endif

        #if DEBUG
        do {
            var lo = Float.greatestFiniteMagnitude, hi = -Float.greatestFiniteMagnitude, sum: Double = 0
            for v in invDepthFloats { lo = min(lo, v); hi = max(hi, v); sum += Double(v) }
            var ilo = Float.greatestFiniteMagnitude, ihi = -Float.greatestFiniteMagnitude
            frameArray.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: UInt16.self)
                for i in stride(from: 0, to: p.count, by: 97) { let v = Float16Codec.decode(p[i]); ilo = min(ilo, v); ihi = max(ihi, v) }
            }
            print("GW depthdbg in=[\(ilo), \(ihi)] inStrides=\(frameArray.strides) out=\(outW)x\(outH) inv=[\(lo), \(hi)] mean=\(sum / Double(invDepthFloats.count)) outType=\(invDepthArray.dataType.rawValue) outStrides=\(invDepthArray.strides) fPxModel=\(fPxModel)")
        }
        #endif
        let depthCache = try? DraftDepthCache(
            modelWidth: outW,
            modelHeight: outH,
            fPxModel: fPxModel,
            inverseDepthFloats: invDepthFloats
        )
        let elapsedMS = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        return try buildModelOutput(
            invDepthFloats: invDepthFloats,
            outW: outW,
            outH: outH,
            scaledSrcW: scaledSrcW,
            scaledSrcH: scaledSrcH,
            cropOffsetX: cropOffsetX,
            cropOffsetY: cropOffsetY,
            fPxModel: fPxModel,
            elapsedMS: elapsedMS,
            depthCache: depthCache
        )
    }

    /// Rebuilds a `DepthModelOutput` from a cached `DraftDepthCache` (`depth.bin`) without loading
    /// or running Depth Pro 2. Throws if the cache is incompatible or contains invalid depth values.
    func makeModelOutput(
        from cache: DraftDepthCache,
        sourceTexture: any MTLTexture,
        expectedFPxSource: Float
    ) throws -> DepthModelOutput {
        let startTime = CFAbsoluteTimeGetCurrent()
        let srcW = sourceTexture.width
        let srcH = sourceTexture.height
        let isPortrait = srcH >= srcW
        let cacheIsPortrait = cache.modelHeight >= cache.modelWidth
        guard isPortrait == cacheIsPortrait else {
            throw DepthEstimatorError.invalidModelOutput("Cached depth orientation does not match source image")
        }

        let modelW = cache.modelWidth
        let modelH = cache.modelHeight
        let scale = min(Float(modelW) / Float(srcW), Float(modelH) / Float(srcH))
        let scaledSrcW = Float(srcW) * scale
        let scaledSrcH = Float(srcH) * scale
        let cropOffsetX = (scaledSrcW - Float(modelW)) * 0.5
        let cropOffsetY = (scaledSrcH - Float(modelH)) * 0.5

        let expectedFPxModel = expectedFPxSource * scale
        guard cache.fPxModel.isFinite, cache.fPxModel > 0,
              abs(cache.fPxModel - expectedFPxModel) <= max(1.0, expectedFPxModel * 0.02)
        else {
            throw DepthEstimatorError.invalidModelOutput("Cached fPxModel does not match source image")
        }

        let invDepthFloats = cache.decodeInverseDepthFloats()
        guard invDepthFloats.count == modelW * modelH else {
            throw DepthEstimatorError.invalidModelOutput("Cached depth pixel count mismatch")
        }

        let elapsedMS = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        return try buildModelOutput(
            invDepthFloats: invDepthFloats,
            outW: modelW,
            outH: modelH,
            scaledSrcW: scaledSrcW,
            scaledSrcH: scaledSrcH,
            cropOffsetX: cropOffsetX,
            cropOffsetY: cropOffsetY,
            fPxModel: cache.fPxModel,
            elapsedMS: elapsedMS,
            depthCache: cache
        )
    }

    private func buildModelOutput(
        invDepthFloats: [Float],
        outW: Int,
        outH: Int,
        scaledSrcW: Float,
        scaledSrcH: Float,
        cropOffsetX: Float,
        cropOffsetY: Float,
        fPxModel: Float,
        elapsedMS: Double,
        depthCache: DraftDepthCache?
    ) throws -> DepthModelOutput {
        // A prediction with no finite positive inverse depth anywhere (e.g. the simulator's all-zero
        // output) is a model failure, not an all-infinite scene.
        guard invDepthFloats.contains(where: { $0.isFinite && $0 > 0 }) else {
            throw DepthEstimatorError.invalidModelOutput("Depth model returned no depth")
        }
        // Upload coarse inverse depth to r32Float Metal texture
        let coarseTex = try metal.makeTexture2D(
            width: outW,
            height: outH,
            pixelFormat: .r32Float,
            usage: [.shaderRead],
            storageMode: .shared
        )
        invDepthFloats.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            coarseTex.replace(
                region: MTLRegionMake2D(0, 0, outW, outH),
                mipmapLevel: 0,
                withBytes: ptr,
                bytesPerRow: outW * MemoryLayout<Float>.stride
            )
        }

        // Track maximum finite metric inverse depth for safe guided-filter clamping
        let invDepthToMetricScale = (fPxModel > 0) ? (Float(outW) / fPxModel) : 1.0
        var maxMetricInvZ: Float = 2.0
        for v in invDepthFloats where v.isFinite && v > 0 {
            let m = v * invDepthToMetricScale
            if m > maxMetricInvZ {
                maxMetricInvZ = m
            }
        }
        // Cap at 20 m^-1 (5 cm minimum distance) to prevent extreme outliers from near-zero noise
        let clampedMaxMetricInvZ = min(max(maxMetricInvZ * 1.1, 2.0), 20.0)

        return DepthModelOutput(
            coarseInverseDepthTexture: coarseTex,
            modelWidth: outW,
            modelHeight: outH,
            scaledSrcWidth: scaledSrcW,
            scaledSrcHeight: scaledSrcH,
            cropOffsetX: cropOffsetX,
            cropOffsetY: cropOffsetY,
            fPxModel: fPxModel,
            invDepthToMetricScale: invDepthToMetricScale,
            maxMetricInvDepth: clampedMaxMetricInvZ,
            elapsedMilliseconds: elapsedMS,
            depthCache: depthCache
        )
    }

    private func loadModel(functionName: String) throws -> MLModel {
        if let existing = cachedModel, cachedFunctionName == functionName {
            return existing
        }

        // Release previous orientation function first to stay within iOS Jetsam limits.
        cachedModel = nil
        cachedFunctionName = nil

        let compiledURL: URL
        if let bundled = Bundle.main.url(forResource: functionName, withExtension: "mlmodelc") {
            compiledURL = bundled
        } else if let pkgURL = Bundle.main.url(forResource: functionName, withExtension: "mlpackage") {
            compiledURL = try MLModel.compileModel(at: pkgURL)
        } else {
            throw DepthEstimatorError.modelNotFound
        }

        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU

        let model = try MLModel(contentsOf: compiledURL, configuration: config)
        cachedModel = model
        cachedFunctionName = functionName
        return model
    }

    private func resolveInputSize(from model: MLModel, isPortrait: Bool) -> (width: Int, height: Int) {
        if let desc = model.modelDescription.inputDescriptionsByName["frame"],
           let constraint = desc.multiArrayConstraint,
           constraint.shape.count >= 4
        {
            let h = constraint.shape[constraint.shape.count - 2].intValue
            let w = constraint.shape[constraint.shape.count - 1].intValue
            if w > 0 && h > 0 {
                return (w, h)
            }
        }
        return isPortrait ? (768, 1024) : (1024, 768)
    }

    private func makePlanarFloat16PixelBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
            kCVPixelBufferMetalCompatibilityKey: true,
        ]
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_OneComponent16Half,
            attrs as CFDictionary,
            &pb
        )
        guard status == kCVReturnSuccess, let buffer = pb else {
            throw DepthEstimatorError.pixelBufferCreationFailed(status)
        }
        return buffer
    }

    private func makeR16FMetalTexture(
        from pixelBuffer: CVPixelBuffer,
        width: Int,
        height: Int
    ) throws -> (cvTexture: CVMetalTexture, texture: any MTLTexture) {
        guard let cache = textureCache else {
            throw DepthEstimatorError.metalTextureCacheFailed(kCVReturnError)
        }
        var cvTex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            cache,
            pixelBuffer,
            nil,
            .r16Float,
            width,
            height,
            0,
            &cvTex
        )
        guard status == kCVReturnSuccess,
              let created = cvTex,
              let mtlTex = CVMetalTextureGetTexture(created)
        else {
            throw DepthEstimatorError.metalTextureCacheFailed(status)
        }
        return (created, mtlTex)
    }

    private func extractInverseDepthPlane(
        from array: MLMultiArray,
        expectedW: Int,
        expectedH: Int
    ) throws -> (width: Int, height: Int, values: [Float]) {
        let shape = array.shape.map(\.intValue)
        guard shape.count >= 2 else {
            throw DepthEstimatorError.invalidModelOutput("inverse_depth rank < 2 (\(shape))")
        }

        let h = shape[shape.count - 2]
        let w = shape[shape.count - 1]
        guard w > 0, h > 0 else {
            throw DepthEstimatorError.invalidModelOutput("invalid shape \(shape) (expected \(expectedW)x\(expectedH))")
        }

        // MLShapedArray copies out of any backing (including pixel-buffer-backed float16 outputs,
        // whose raw bytes withUnsafeBytes doesn't expose reliably) honouring strides.
        let scalars = MLShapedArray<Float>(converting: array).scalars
        guard scalars.count >= w * h else {
            throw DepthEstimatorError.invalidModelOutput("inverse_depth has \(scalars.count) values, expected \(w * h)")
        }
        let result = Array(scalars.suffix(w * h))

        return (w, h, result)
    }
}
