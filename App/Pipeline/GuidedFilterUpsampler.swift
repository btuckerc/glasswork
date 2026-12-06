import CoreGraphics
import Foundation
import Metal

struct GuidedDepthResult {
    let previewDepthTexture: any MTLTexture // r32Float, shared for CPU 5x5 median focus sampling
    let meanABTexture: any MTLTexture       // rg32Float at preview resolution for fast full-res upsampling
    let maxMetricInvDepth: Float
    let depthMilliseconds: Double
}

/// Metal separable Guided Filter on inverse depth (radius ~6 px at preview res, eps = 1e-3).
/// Filters inverse depth (1/z), never depth, then converts to metric depth (m) with 0 -> INFINITY.
final class GuidedFilterUpsampler {
    private let metal: MetalContext

    init(metal: MetalContext) {
        self.metal = metal
    }

    func upsamplePreview(
        previewLinearRGB: any MTLTexture,
        modelOutput: DepthModelOutput,
        radius: Int = 6,
        eps: Float = 1e-3
    ) throws -> GuidedDepthResult {
        let w = previewLinearRGB.width
        let h = previewLinearRGB.height

        let momentsTex = try metal.makeTexture2D(width: w, height: h, pixelFormat: .rgba32Float)
        let momentsTempTex = try metal.makeTexture2D(width: w, height: h, pixelFormat: .rgba32Float)
        let meanMomentsTex = try metal.makeTexture2D(width: w, height: h, pixelFormat: .rgba32Float)
        let abTex = try metal.makeTexture2D(width: w, height: h, pixelFormat: .rg32Float)
        let abTempTex = try metal.makeTexture2D(width: w, height: h, pixelFormat: .rg32Float)
        let meanABTex = try metal.makeTexture2D(width: w, height: h, pixelFormat: .rg32Float)

        // Preview depth texture is .shared so focus reticle can read a 5x5 median window directly on CPU.
        let previewDepthTex = try metal.makeTexture2D(
            width: w,
            height: h,
            pixelFormat: .r32Float,
            usage: [.shaderRead, .shaderWrite],
            storageMode: .shared
        )

        guard let cb = metal.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            throw MetalContextError.commandQueueUnavailable
        }

        // 1. Pack (I, p, I*I, I*p) in image coordinates
        var packParams = GuidedPackParams(
            dstWidth: UInt32(w),
            dstHeight: UInt32(h),
            modelWidth: Float(modelOutput.modelWidth),
            modelHeight: Float(modelOutput.modelHeight),
            scaledSrcWidth: modelOutput.scaledSrcWidth,
            scaledSrcHeight: modelOutput.scaledSrcHeight,
            cropOffsetX: modelOutput.cropOffsetX,
            cropOffsetY: modelOutput.cropOffsetY,
            invDepthToMetricScale: modelOutput.invDepthToMetricScale,
            maxMetricInvDepth: modelOutput.maxMetricInvDepth
        )
        enc.setComputePipelineState(metal.guidedPackMomentsPSO)
        enc.setTexture(previewLinearRGB, index: 0)
        enc.setTexture(modelOutput.coarseInverseDepthTexture, index: 1)
        enc.setTexture(momentsTex, index: 2)
        enc.setBytes(&packParams, length: MemoryLayout<GuidedPackParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.guidedPackMomentsPSO, width: w, height: h)

        // 2. Separable box filter on moments (rgba32Float)
        var boxParams = BoxFilterParams(width: UInt32(w), height: UInt32(h), radius: Int32(radius))
        enc.setComputePipelineState(metal.boxFilterHRGBA32PSO)
        enc.setTexture(momentsTex, index: 0)
        enc.setTexture(momentsTempTex, index: 1)
        enc.setBytes(&boxParams, length: MemoryLayout<BoxFilterParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.boxFilterHRGBA32PSO, width: w, height: h)

        enc.setComputePipelineState(metal.boxFilterVRGBA32PSO)
        enc.setTexture(momentsTempTex, index: 0)
        enc.setTexture(meanMomentsTex, index: 1)
        enc.setBytes(&boxParams, length: MemoryLayout<BoxFilterParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.boxFilterVRGBA32PSO, width: w, height: h)

        // 3. Solve linear coefficients (a, b)
        var solveParams = GuidedSolveParams(width: UInt32(w), height: UInt32(h), eps: eps)
        enc.setComputePipelineState(metal.guidedSolveABPSO)
        enc.setTexture(meanMomentsTex, index: 0)
        enc.setTexture(abTex, index: 1)
        enc.setBytes(&solveParams, length: MemoryLayout<GuidedSolveParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.guidedSolveABPSO, width: w, height: h)

        // 4. Separable box filter on (a, b) (rg32Float)
        enc.setComputePipelineState(metal.boxFilterHRG32PSO)
        enc.setTexture(abTex, index: 0)
        enc.setTexture(abTempTex, index: 1)
        enc.setBytes(&boxParams, length: MemoryLayout<BoxFilterParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.boxFilterHRG32PSO, width: w, height: h)

        enc.setComputePipelineState(metal.boxFilterVRG32PSO)
        enc.setTexture(abTempTex, index: 0)
        enc.setTexture(meanABTex, index: 1)
        enc.setBytes(&boxParams, length: MemoryLayout<BoxFilterParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.boxFilterVRG32PSO, width: w, height: h)

        // 5. Evaluate filtered inverse depth -> preview metric depth (meters)
        var applyParams = GuidedApplyParams(
            dstWidth: UInt32(w),
            dstHeight: UInt32(h),
            maxMetricInvDepth: modelOutput.maxMetricInvDepth
        )
        enc.setComputePipelineState(metal.guidedApplyToDepthPSO)
        enc.setTexture(previewLinearRGB, index: 0)
        enc.setTexture(meanABTex, index: 1)
        enc.setTexture(previewDepthTex, index: 2)
        enc.setBytes(&applyParams, length: MemoryLayout<GuidedApplyParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.guidedApplyToDepthPSO, width: w, height: h)

        enc.endEncoding()
        try MetalContext.commitAndWait(cb, label: "GuidedFilterUpsampler.upsamplePreview")

        return GuidedDepthResult(
            previewDepthTexture: previewDepthTex,
            meanABTexture: meanABTex,
            maxMetricInvDepth: modelOutput.maxMetricInvDepth,
            depthMilliseconds: modelOutput.elapsedMilliseconds
        )
    }

    /// Fast Guided Filter evaluation at full export resolution (up to 12 MP) reusing preview `meanAB`.
    func evaluateFullResDepth(
        exportLinearRGB: any MTLTexture,
        guided: GuidedDepthResult
    ) throws -> any MTLTexture {
        let w = exportLinearRGB.width
        let h = exportLinearRGB.height

        if w == guided.previewDepthTexture.width && h == guided.previewDepthTexture.height {
            return guided.previewDepthTexture
        }

        let exportDepthTex = try metal.makeTexture2D(
            width: w,
            height: h,
            pixelFormat: .r32Float,
            usage: [.shaderRead, .shaderWrite],
            storageMode: .private
        )

        guard let cb = metal.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            throw MetalContextError.commandQueueUnavailable
        }

        var applyParams = GuidedApplyParams(
            dstWidth: UInt32(w),
            dstHeight: UInt32(h),
            maxMetricInvDepth: guided.maxMetricInvDepth
        )
        enc.setComputePipelineState(metal.guidedApplyToDepthPSO)
        enc.setTexture(exportLinearRGB, index: 0)
        enc.setTexture(guided.meanABTexture, index: 1)
        enc.setTexture(exportDepthTex, index: 2)
        enc.setBytes(&applyParams, length: MemoryLayout<GuidedApplyParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.guidedApplyToDepthPSO, width: w, height: h)

        enc.endEncoding()
        try MetalContext.commitAndWait(cb, label: "GuidedFilterUpsampler.evaluateFullResDepth")

        return exportDepthTex
    }

    /// Reads the median metric depth (meters) in a 5×5 window centered on normalized point `(x, y)`.
    static func sampleMedianDepthMeters(
        from depthTexture: any MTLTexture,
        normalizedPoint: CGPoint
    ) -> Float {
        let w = depthTexture.width
        let h = depthTexture.height
        guard w > 0, h > 0 else { return 2.0 }

        let cx = min(max(Int((normalizedPoint.x * CGFloat(w)).rounded(.down)), 0), w - 1)
        let cy = min(max(Int((normalizedPoint.y * CGFloat(h)).rounded(.down)), 0), h - 1)

        let x0 = max(0, cx - 2)
        let y0 = max(0, cy - 2)
        let x1 = min(w - 1, cx + 2)
        let y1 = min(h - 1, cy + 2)
        let rw = x1 - x0 + 1
        let rh = y1 - y0 + 1

        var patch = [Float](repeating: 0, count: rw * rh)
        patch.withUnsafeMutableBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            depthTexture.getBytes(
                ptr,
                bytesPerRow: rw * MemoryLayout<Float>.stride,
                from: MTLRegionMake2D(x0, y0, rw, rh),
                mipmapLevel: 0
            )
        }

        let finite = patch.filter { $0.isFinite && $0 > 0 }.sorted()
        if finite.isEmpty {
            return 2.0
        }
        return finite[finite.count / 2]
    }
}
