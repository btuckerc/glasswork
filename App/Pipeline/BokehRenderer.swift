import Foundation
import GlassworkCore
import Metal
import simd

/// Lazily allocated GPU scratch resources sized to a specific `(width, height)`.
private final class BokehScratchPool {
    private let metal: MetalContext
    let width: Int
    let height: Int
    let statsBuffer: any MTLBuffer

    private var cocTextureStorage: (any MTLTexture)?
    private var membershipTextureStorage: (any MTLTexture)?
    private var layerTextureStorage: (any MTLTexture)?
    private var convTextureStorage: (any MTLTexture)?
    private var accumAStorage: (any MTLTexture)?
    private var accumBStorage: (any MTLTexture)?

    private var pullLevelsStorage: [any MTLTexture]?
    private var pushLevelsStorage: [any MTLTexture]?

    private var downsampleChainStorage: [any MTLTexture] = []
    private var downsampleConvBySteps: [Int: any MTLTexture] = [:]

    init(metal: MetalContext, width: Int, height: Int) throws {
        self.metal = metal
        self.width = width
        self.height = height

        guard let stats = metal.device.makeBuffer(
            length: MemoryLayout<BokehStatsBuffer>.stride,
            options: .storageModeShared
        ) else {
            throw MetalContextError.textureAllocationFailed(width: 1, height: 1, format: "BokehStatsBuffer")
        }
        self.statsBuffer = stats
    }

    func obtainCoCTexture() throws -> any MTLTexture {
        if let existing = cocTextureStorage { return existing }
        let tex = try metal.makeTexture2D(width: width, height: height, pixelFormat: .r32Float)
        cocTextureStorage = tex
        return tex
    }

    func releaseCoCTexture() {
        cocTextureStorage = nil
    }

    func obtainMembershipTexture() throws -> any MTLTexture {
        if let existing = membershipTextureStorage { return existing }
        let tex = try metal.makeTexture2D(width: width, height: height, pixelFormat: .rgba16Float)
        membershipTextureStorage = tex
        return tex
    }

    func obtainLayerTexture() throws -> any MTLTexture {
        if let existing = layerTextureStorage { return existing }
        let tex = try metal.makeTexture2D(width: width, height: height, pixelFormat: .rgba16Float)
        layerTextureStorage = tex
        return tex
    }

    func releaseLayerTexture() {
        layerTextureStorage = nil
    }

    func obtainConvTexture() throws -> any MTLTexture {
        if let existing = convTextureStorage { return existing }
        let tex = try metal.makeTexture2D(width: width, height: height, pixelFormat: .rgba16Float)
        convTextureStorage = tex
        return tex
    }

    func releaseConvTexture() {
        convTextureStorage = nil
    }

    func obtainAccumulators() throws -> (any MTLTexture, any MTLTexture) {
        if let a = accumAStorage, let b = accumBStorage {
            return (a, b)
        }
        let a = try metal.makeTexture2D(
            width: width,
            height: height,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead, .shaderWrite, .renderTarget]
        )
        let b = try metal.makeTexture2D(
            width: width,
            height: height,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead, .shaderWrite, .renderTarget]
        )
        accumAStorage = a
        accumBStorage = b
        return (a, b)
    }

    func obtainPullPushPyramids() throws -> (pull: [any MTLTexture], push: [any MTLTexture]) {
        if let pull = pullLevelsStorage, let push = pushLevelsStorage {
            return (pull, push)
        }
        var pulls: [any MTLTexture] = []
        var pushes: [any MTLTexture] = []
        var curW = width
        var curH = height
        while true {
            pulls.append(try metal.makeTexture2D(width: curW, height: curH, pixelFormat: .rgba16Float))
            pushes.append(try metal.makeTexture2D(width: curW, height: curH, pixelFormat: .rgba16Float))
            if curW == 1 && curH == 1 {
                break
            }
            curW = max(1, (curW + 1) / 2)
            curH = max(1, (curH + 1) / 2)
        }
        pullLevelsStorage = pulls
        pushLevelsStorage = pushes
        return (pulls, pushes)
    }

    func releasePullPushPyramids() {
        pullLevelsStorage = nil
        pushLevelsStorage = nil
    }

    /// Lazily grows a cascaded 2x box-downsample chain (`step 0` = ceil(w/2) x ceil(h/2), ...).
    func obtainDownsampleChain(steps: Int) throws -> [any MTLTexture] {
        precondition(steps >= 1)
        while downsampleChainStorage.count < steps {
            let prevW = downsampleChainStorage.last?.width ?? width
            let prevH = downsampleChainStorage.last?.height ?? height
            let nextW = max(1, (prevW + 1) / 2)
            let nextH = max(1, (prevH + 1) / 2)
            let tex = try metal.makeTexture2D(width: nextW, height: nextH, pixelFormat: .rgba16Float)
            downsampleChainStorage.append(tex)
        }
        return Array(downsampleChainStorage.prefix(steps))
    }

    func releaseDownsampleChain() {
        downsampleChainStorage.removeAll()
    }

    func obtainDownsampleConvTexture(steps: Int, width: Int, height: Int) throws -> any MTLTexture {
        if let existing = downsampleConvBySteps[steps],
           existing.width == width,
           existing.height == height
        {
            return existing
        }
        let tex = try metal.makeTexture2D(width: width, height: height, pixelFormat: .rgba16Float)
        downsampleConvBySteps[steps] = tex
        return tex
    }

    func releaseDownsampleConvTextures() {
        downsampleConvBySteps.removeAll()
    }
}

/// Metal compute port of `GlassworkCore.ReferenceRenderer`.
final class BokehRenderer {
    private static let maxTapRadius = 24
    private static let maxTapsPerCommandBuffer = 2_000_000_000

    private let metal: MetalContext
    private var previewScratch: BokehScratchPool?
    private var cachedLayerPSF: (any MTLTexture)?
    private var cachedLayerPSFSize: Int = 0
    private var cachedLayerPSFFields: Int = 0

    init(metal: MetalContext) {
        self.metal = metal
    }

    /// Releases cached preview scratch textures and intermediate layer PSF cache to reclaim GPU memory.
    func releaseScratchResources() {
        previewScratch = nil
        cachedLayerPSF = nil
        cachedLayerPSFSize = 0
        cachedLayerPSFFields = 0
    }

    /// Renders `sourceTexture` with the requested lens/stop/focus/mapping into a newly-owned
    /// `rgba16Float` Metal texture (safe to hand across actor boundaries once returned).
    func render(
        sourceTexture: any MTLTexture,
        depthTexture: any MTLTexture,
        fPx: Float,
        lens: PSFLensGPU?,
        stop: Float,
        focusDistanceMeters: Float,
        mapping: DistanceMapping,
        isExport: Bool = false,
        progress: (@Sendable (Double) -> Void)? = nil
    ) throws -> (texture: any MTLTexture, elapsedMilliseconds: Double) {
        let startTime = CFAbsoluteTimeGetCurrent()
        let width = sourceTexture.width
        let height = sourceTexture.height

        // BYPASS lens = pass-through
        guard let lens else {
            progress?(1.0)
            let elapsedMS = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
            return (sourceTexture, elapsedMS)
        }

        let scratch: BokehScratchPool
        if isExport {
            // Release preview scratch pool first so export starts with maximum GPU memory headroom.
            previewScratch = nil
            scratch = try BokehScratchPool(metal: metal, width: width, height: height)
        } else {
            if let existing = previewScratch, existing.width == width, existing.height == height {
                scratch = existing
            } else {
                previewScratch = nil
                let created = try BokehScratchPool(metal: metal, width: width, height: height)
                previewScratch = created
                scratch = created
            }
        }

        let deadZonePx: Float = 0.5
        let pxPerMM = LensMath.pxPerMM(width: width, height: height)
        let fSrcEq = LensMath.sourceEquivalentFocalLength(fPx: fPx, width: width, height: height)
        let fMM = lens.data.entry.focalLengthMM

        // Precompute LensMath constants in Double for exact Metal parity
        let fd = Double(fMM)
        let nd = Double(stop)
        let zfd = Double(focusDistanceMeters)
        let k: Double
        switch mapping {
        case .realDistance:
            k = 1.0
        case .equivalentMagnification:
            let ratio = (fSrcEq.isFinite && fSrcEq > 0) ? (fd / Double(fSrcEq)) : 1.0
            k = ratio > 1.0 ? ratio : 1.0
        }

        let zfPrimeMM = k * zfd * 1000.0
        let denom = zfPrimeMM - fd
        let cInfPx: Float
        if fd > 0 && nd > 0 && zfd > 0 && denom > 1e-6 {
            cInfPx = Float((fd / nd) * (fd / denom) * Double(pxPerMM))
        } else {
            cInfPx = 0
        }
        let kMinus1TimesZf = Float((k - 1.0) * zfd)

        // Reset atomic stats buffer
        let statsPtr = scratch.statsBuffer.contents().bindMemory(to: BokehStatsBuffer.self, capacity: 1)
        statsPtr.pointee = BokehStatsBuffer(
            maxAbsCoCUInt: 0,
            minPixelLayer: UInt32.max,
            activeMask0: 0,
            activeMask1: 0,
            activeMask2: 0,
            activeMask3: 0,
            activeMask4: 0,
            activeMask5: 0
        )

        // Pass 1: Per-pixel CoC + atomic max |c_px|
        let cocTexture = try scratch.obtainCoCTexture()
        guard let cb1 = metal.commandQueue.makeCommandBuffer() else {
            throw MetalContextError.commandQueueUnavailable
        }
        guard let enc1 = cb1.makeComputeCommandEncoder() else {
            throw MetalContextError.commandEncoderUnavailable("bokehComputeCoC")
        }

        var cocParams = CoCParams(
            width: UInt32(width),
            height: UInt32(height),
            cInfPx: cInfPx,
            focusDistanceMeters: focusDistanceMeters,
            kMinus1TimesZf: kMinus1TimesZf
        )
        enc1.setComputePipelineState(metal.bokehComputeCoCPSO)
        enc1.setTexture(depthTexture, index: 0)
        enc1.setTexture(cocTexture, index: 1)
        enc1.setBytes(&cocParams, length: MemoryLayout<CoCParams>.stride, index: 0)
        enc1.setBuffer(scratch.statsBuffer, offset: 0, index: 1)
        MetalContext.dispatch2D(encoder: enc1, pipeline: metal.bokehComputeCoCPSO, width: width, height: height)
        enc1.endEncoding()
        try MetalContext.commitAndWait(cb1, label: "BokehRenderer.computeCoC")

        let maxAbsCoC = Float(bitPattern: statsPtr.pointee.maxAbsCoCUInt)

        // Bit-identical in-focus bypass
        if !maxAbsCoC.isFinite || maxAbsCoC <= deadZonePx {
            progress?(1.0)
            let elapsedMS = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
            return (sourceTexture, elapsedMS)
        }

        // Build LayerPlan from GlassworkCore
        let plan = LayerPlan(maxAbsCoCPx: maxAbsCoC, deadZonePx: deadZonePx)
        guard plan.count <= BokehStatsBuffer.maxTrackedLayers else {
            throw MetalContextError.commandBufferFailed(
                "LayerPlan count \(plan.count) exceeds active mask capacity \(BokehStatsBuffer.maxTrackedLayers)"
            )
        }
        let centers = plan.centersPx
        guard let centersBuffer = centers.withUnsafeBytes({ raw -> (any MTLBuffer)? in
            guard let ptr = raw.baseAddress else { return nil }
            return metal.device.makeBuffer(
                bytes: ptr,
                length: raw.count,
                options: .storageModeShared
            )
        }) else {
            throw MetalContextError.textureAllocationFailed(width: centers.count, height: 1, format: "centersPx")
        }

        // Reset minPixelLayer & activeLayerMask before classification
        statsPtr.pointee.minPixelLayer = UInt32(plan.count - 1)
        statsPtr.pointee.activeMask0 = 0
        statsPtr.pointee.activeMask1 = 0
        statsPtr.pointee.activeMask2 = 0
        statsPtr.pointee.activeMask3 = 0
        statsPtr.pointee.activeMask4 = 0
        statsPtr.pointee.activeMask5 = 0

        // Pass 2: Classify per-pixel layer memberships + active layer bitmask + minPixelLayer
        let membershipTexture = try scratch.obtainMembershipTexture()
        guard let cb2 = metal.commandQueue.makeCommandBuffer() else {
            throw MetalContextError.commandQueueUnavailable
        }
        guard let enc2 = cb2.makeComputeCommandEncoder() else {
            throw MetalContextError.commandEncoderUnavailable("bokehClassifyLayers")
        }

        var classifyParams = ClassifyParams(
            width: UInt32(width),
            height: UInt32(height),
            layerCount: UInt32(plan.count),
            zeroIndex: UInt32(plan.zeroIndex),
            deadZonePx: plan.deadZonePx
        )
        enc2.setComputePipelineState(metal.bokehClassifyLayersPSO)
        enc2.setTexture(cocTexture, index: 0)
        enc2.setTexture(membershipTexture, index: 1)
        enc2.setBytes(&classifyParams, length: MemoryLayout<ClassifyParams>.stride, index: 0)
        enc2.setBuffer(centersBuffer, offset: 0, index: 1)
        enc2.setBuffer(scratch.statsBuffer, offset: 0, index: 2)
        MetalContext.dispatch2D(encoder: enc2, pipeline: metal.bokehClassifyLayersPSO, width: width, height: height)
        enc2.endEncoding()
        try MetalContext.commitAndWait(cb2, label: "BokehRenderer.classifyLayers")

        if isExport {
            // CoC texture is no longer needed after classification.
            scratch.releaseCoCTexture()
        }

        let minPixelLayer = Int(statsPtr.pointee.minPixelLayer)
        let activeWords: [UInt32] = [
            statsPtr.pointee.activeMask0,
            statsPtr.pointee.activeMask1,
            statsPtr.pointee.activeMask2,
            statsPtr.pointee.activeMask3,
            statsPtr.pointee.activeMask4,
            statsPtr.pointee.activeMask5,
        ]

        let activeBackToFront = plan.backToFrontIndices.filter { idx in
            let wordIdx = idx >> 5
            guard wordIdx >= 0 && wordIdx < activeWords.count else { return false }
            return ((activeWords[wordIdx] >> UInt32(idx & 31)) & 1) != 0
        }

        if activeBackToFront.isEmpty {
            progress?(1.0)
            let elapsedMS = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
            return (sourceTexture, elapsedMS)
        }

        // Prepare per-layer PSF blend array texture (size psfSize x psfSize x fieldCount, mipmapped)
        let psfSize = lens.data.psfSize
        let fieldCount = lens.data.entry.fieldHeights.count
        let layerPSF = try obtainLayerPSFTexture(psfSize: psfSize, fieldCount: fieldCount)
        let psfMipLevels = layerPSF.mipmapLevelCount
        let stopIndex = lens.data.nearestStopIndex(for: stop)

        // Allocate accumulators lazily and clear accumA to transparent black
        let (accumA, accumB) = try scratch.obtainAccumulators()
        var currentAccum = accumA
        var nextAccum = accumB
        try clearTexture(currentAccum)

        let totalLayers = activeBackToFront.count
        var pendingCBs: [(cb: any MTLCommandBuffer, label: String)] = []

        func makeCommandBuffer() throws -> any MTLCommandBuffer {
            guard let cb = metal.commandQueue.makeCommandBuffer() else {
                throw MetalContextError.commandQueueUnavailable
            }
            return cb
        }

        func commitCommandBuffer(_ cb: any MTLCommandBuffer, wait: Bool, label: String) throws {
            if wait {
                try MetalContext.commitAndWait(cb, label: label)
                for prev in pendingCBs {
                    prev.cb.waitUntilCompleted()
                    try MetalContext.checkCommandBuffer(prev.cb, label: prev.label)
                }
                pendingCBs.removeAll()
            } else {
                cb.commit()
                pendingCBs.append((cb, label))
            }
        }

        for (stepIdx, layerIndex) in activeBackToFront.enumerated() {
            let needsOcclusionFill = minPixelLayer < layerIndex
            var inpaintedTex: (any MTLTexture)?

            // Optional pull-push occlusion inpainting
            if needsOcclusionFill {
                let (pullLevels, pushLevels) = try scratch.obtainPullPushPyramids()
                let pullCB = try makeCommandBuffer()
                try encodePullPush(
                    commandBuffer: pullCB,
                    sourceTexture: sourceTexture,
                    membershipTexture: membershipTexture,
                    pullLevels: pullLevels,
                    pushLevels: pushLevels,
                    layerIndex: layerIndex
                )
                inpaintedTex = pushLevels[0]
                try commitCommandBuffer(pullCB, wait: isExport, label: "BokehRenderer.pullPush")
                if isExport {
                    // Release both pyramids immediately; `inpaintedTex` retains only pushLevels[0].
                    scratch.releasePullPushPyramids()
                }
            }

            if layerIndex == plan.zeroIndex {
                // Layer 0 is the identity (no convolution)
                let zeroCB = try makeCommandBuffer()
                guard let enc = zeroCB.makeComputeCommandEncoder() else {
                    throw MetalContextError.commandEncoderUnavailable("bokehCompositeZeroLayer")
                }
                var lp = LayerIndexParams(
                    width: UInt32(width),
                    height: UInt32(height),
                    layerIndex: UInt32(layerIndex),
                    useOcclusionFill: needsOcclusionFill ? 1 : 0
                )
                enc.setComputePipelineState(metal.bokehCompositeZeroLayerPSO)
                enc.setTexture(currentAccum, index: 0)
                enc.setTexture(sourceTexture, index: 1)
                enc.setTexture(membershipTexture, index: 2)
                enc.setTexture(inpaintedTex ?? sourceTexture, index: 3)
                enc.setTexture(nextAccum, index: 4)
                enc.setBytes(&lp, length: MemoryLayout<LayerIndexParams>.stride, index: 0)
                MetalContext.dispatch2D(encoder: enc, pipeline: metal.bokehCompositeZeroLayerPSO, width: width, height: height)
                enc.endEncoding()
                swap(&currentAccum, &nextAccum)

                try commitCommandBuffer(zeroCB, wait: isExport, label: "BokehRenderer.zeroLayer")
                inpaintedTex = nil
                if isExport {
                    progress?(Double(stepIdx + 1) / Double(totalLayers))
                }
                continue
            }

            // Downsample factor starts from the layer CoC (|c_l| > 12 -> 2x, > 32 -> 4x,
            // > 96 -> 8x, > 288 -> 16x, ...), then increases only if the layer's max-over-fields
            // footprint radius at that resolution still exceeds maxTapRadius (24).
            let cocLayerPx = plan.centersPx[layerIndex]
            let defocusMM = cocLayerPx / pxPerMM
            let dLookup = lens.data.defocusLookup(for: defocusMM)
            let fieldExtentsMM = lens.data.fieldExtentsMM(stopIndex: stopIndex, defocusLookup: dLookup)
            let maxExtentMM = fieldExtentsMM.max() ?? 0.0

            let targetCoCSteps = LayerPlan.cocDownsampleSteps(forAbsCoCPx: abs(cocLayerPx))
            var downsampleSteps = 0
            var convW = width
            var convH = height
            while downsampleSteps < targetCoCSteps && (convW > 2 || convH > 2) {
                convW = max(1, (convW + 1) / 2)
                convH = max(1, (convH + 1) / 2)
                downsampleSteps += 1
            }

            let radiusScale: Float = lens.rotatesWithFieldAngle ? 1.4142136 : 1.0
            var effectivePxPerMM = LensMath.pxPerMM(width: convW, height: convH)
            var maxExtentPx = maxExtentMM * effectivePxPerMM
            var maxFootprintRadiusPx = maxExtentPx * radiusScale

            while !maxFootprintRadiusPx.isNaN
                && (!maxFootprintRadiusPx.isFinite || ceil(maxFootprintRadiusPx) > Float(Self.maxTapRadius))
                && (convW > 2 || convH > 2)
            {
                convW = max(1, (convW + 1) / 2)
                convH = max(1, (convH + 1) / 2)
                downsampleSteps += 1
                effectivePxPerMM = LensMath.pxPerMM(width: convW, height: convH)
                maxExtentPx = maxExtentMM * effectivePxPerMM
                maxFootprintRadiusPx = maxExtentPx * radiusScale
            }

            // Clamp max tap radius in floating point before Int32 conversion
            let rawMaxTapRadius = ceil(maxFootprintRadiusPx)
            let maxLayerTapRadius: Int32
            if rawMaxTapRadius.isNaN || rawMaxTapRadius <= 0 {
                maxLayerTapRadius = 0
            } else {
                maxLayerTapRadius = Int32(min(Float(Self.maxTapRadius), rawMaxTapRadius))
            }

            let safeExtentScale: Float = (dLookup.extentScale.isFinite && dLookup.extentScale > 0)
                ? dLookup.extentScale
                : 1.0
            let maxMipLOD = Float(max(0, psfMipLevels - 1))

            // Assemble premultiplied (w * rgb, w) layer + optional cascaded 2x box downsample
            let layerTexture = try scratch.obtainLayerTexture()
            let assembleCB = try makeCommandBuffer()

            guard let assembleEnc = assembleCB.makeComputeCommandEncoder() else {
                throw MetalContextError.commandEncoderUnavailable("bokehLayerAssemble")
            }
            var lp = LayerIndexParams(
                width: UInt32(width),
                height: UInt32(height),
                layerIndex: UInt32(layerIndex),
                useOcclusionFill: needsOcclusionFill ? 1 : 0
            )
            assembleEnc.setComputePipelineState(metal.bokehLayerAssemblePSO)
            assembleEnc.setTexture(sourceTexture, index: 0)
            assembleEnc.setTexture(membershipTexture, index: 1)
            assembleEnc.setTexture(inpaintedTex ?? sourceTexture, index: 2)
            assembleEnc.setTexture(layerTexture, index: 3)
            assembleEnc.setBytes(&lp, length: MemoryLayout<LayerIndexParams>.stride, index: 0)
            MetalContext.dispatch2D(encoder: assembleEnc, pipeline: metal.bokehLayerAssemblePSO, width: width, height: height)
            assembleEnc.endEncoding()

            let convInputTex: any MTLTexture
            if downsampleSteps > 0 {
                let chain = try scratch.obtainDownsampleChain(steps: downsampleSteps)
                guard let downEnc = assembleCB.makeComputeCommandEncoder() else {
                    throw MetalContextError.commandEncoderUnavailable("bokehBoxDownsample")
                }
                downEnc.setComputePipelineState(metal.bokehBoxDownsamplePSO)
                var srcTex: any MTLTexture = layerTexture
                for dstTex in chain {
                    var downParams = BoxDownsampleParams(
                        srcWidth: UInt32(srcTex.width),
                        srcHeight: UInt32(srcTex.height),
                        dstWidth: UInt32(dstTex.width),
                        dstHeight: UInt32(dstTex.height),
                        scale: 2
                    )
                    downEnc.setTexture(srcTex, index: 0)
                    downEnc.setTexture(dstTex, index: 1)
                    downEnc.setBytes(&downParams, length: MemoryLayout<BoxDownsampleParams>.stride, index: 0)
                    MetalContext.dispatch2D(
                        encoder: downEnc,
                        pipeline: metal.bokehBoxDownsamplePSO,
                        width: dstTex.width,
                        height: dstTex.height
                    )
                    srcTex = dstTex
                }
                downEnc.endEncoding()
                convInputTex = chain[downsampleSteps - 1]
            } else {
                convInputTex = layerTexture
            }

            try commitCommandBuffer(assembleCB, wait: isExport, label: "BokehRenderer.assemble")
            inpaintedTex = nil
            if isExport && downsampleSteps > 0 {
                // `convInputTex` retains only the final downsampled level; release full-res layer & intermediates.
                scratch.releaseLayerTexture()
                scratch.releaseDownsampleChain()
            }

            // Precompute blended PSF energies for this layer
            let sliceBase0 = lens.data.sliceIndex(stopIndex: stopIndex, defocusIndex: dLookup.lowerIndex, fieldIndex: 0)
            let sliceBase1 = lens.data.sliceIndex(stopIndex: stopIndex, defocusIndex: dLookup.upperIndex, fieldIndex: 0)

            var blendedEnergies = [SIMD4<Float>]()
            blendedEnergies.reserveCapacity(fieldCount)
            for fi in 0..<fieldCount {
                let e0 = lens.sliceEnergies[sliceBase0 + fi]
                let e1 = lens.sliceEnergies[sliceBase1 + fi]
                blendedEnergies.append(e0 * (1.0 - dLookup.t) + e1 * dLookup.t)
            }

            let convOutputTex: any MTLTexture
            if downsampleSteps > 0 {
                convOutputTex = try scratch.obtainDownsampleConvTexture(
                    steps: downsampleSteps,
                    width: convW,
                    height: convH
                )
            } else {
                convOutputTex = try scratch.obtainConvTexture()
            }

            // Split large full-res convolutions into horizontal strips so every command buffer stays bounded
            let diameter = 2 * Int(maxLayerTapRadius) + 1
            let tapsPerPixel = diameter * diameter
            let rowsPerStrip: Int
            if convW * convH * tapsPerPixel <= Self.maxTapsPerCommandBuffer {
                rowsPerStrip = convH
            } else {
                rowsPerStrip = max(64, Self.maxTapsPerCommandBuffer / max(1, convW * tapsPerPixel))
            }

            var yOffset = 0
            while yOffset < convH {
                let stripH = min(rowsPerStrip, convH - yOffset)
                let isFirstStrip = (yOffset == 0)
                let isLastStrip = (yOffset + stripH >= convH)
                let cb = try makeCommandBuffer()

                if isFirstStrip {
                    // Pre-blend defocus bins for this layer into layerPSF + generate mipmaps
                    guard let blendEnc = cb.makeComputeCommandEncoder() else {
                        throw MetalContextError.commandEncoderUnavailable("psfBlendDefocus")
                    }
                    var blendParams = PSFBlendParams(
                        psfSize: UInt32(psfSize),
                        fieldCount: UInt32(fieldCount),
                        sliceBase0: UInt32(sliceBase0),
                        sliceBase1: UInt32(sliceBase1),
                        defocusT: dLookup.t
                    )
                    blendEnc.setComputePipelineState(metal.psfBlendDefocusPSO)
                    blendEnc.setTexture(lens.textureArray, index: 0)
                    blendEnc.setTexture(layerPSF, index: 1)
                    blendEnc.setBytes(&blendParams, length: MemoryLayout<PSFBlendParams>.stride, index: 0)
                    MetalContext.dispatch3D(
                        encoder: blendEnc,
                        pipeline: metal.psfBlendDefocusPSO,
                        width: psfSize,
                        height: psfSize,
                        depth: fieldCount
                    )
                    blendEnc.endEncoding()

                    if psfMipLevels > 1 {
                        guard let blitEnc = cb.makeBlitCommandEncoder() else {
                            throw MetalContextError.commandEncoderUnavailable("layerPSF.generateMipmaps")
                        }
                        blitEnc.generateMipmaps(for: layerPSF)
                        blitEnc.endEncoding()
                    }
                }

                guard let convEnc = cb.makeComputeCommandEncoder() else {
                    throw MetalContextError.commandEncoderUnavailable("bokehConvolveLayer")
                }
                var convParams = ConvolveParams(
                    width: UInt32(convW),
                    height: UInt32(convH),
                    psfSize: UInt32(psfSize),
                    fieldCount: UInt32(fieldCount),
                    sliceBase0: UInt32(sliceBase0),
                    sliceBase1: UInt32(sliceBase1),
                    defocusT: dLookup.t,
                    extentScale: safeExtentScale,
                    effectivePxPerMM: effectivePxPerMM,
                    maxMipLOD: maxMipLOD,
                    maxTapRadius: maxLayerTapRadius,
                    rotatesWithFieldAngle: lens.rotatesWithFieldAngle ? 1 : 0,
                    yOffset: UInt32(yOffset),
                    stripHeight: UInt32(stripH)
                )
                convEnc.setComputePipelineState(metal.bokehConvolveLayerPSO)
                convEnc.setTexture(convInputTex, index: 0)
                convEnc.setTexture(layerPSF, index: 1)
                convEnc.setTexture(convOutputTex, index: 2)
                convEnc.setBytes(&convParams, length: MemoryLayout<ConvolveParams>.stride, index: 0)
                convEnc.setBuffer(lens.fieldHeightsBuffer, offset: 0, index: 1)
                blendedEnergies.withUnsafeBytes { raw in
                    guard let ptr = raw.baseAddress else { return }
                    convEnc.setBytes(ptr, length: raw.count, index: 2)
                }
                convEnc.setBuffer(lens.extentsBuffer, offset: 0, index: 3)
                MetalContext.dispatch2D(encoder: convEnc, pipeline: metal.bokehConvolveLayerPSO, width: convW, height: stripH)
                convEnc.endEncoding()

                if isLastStrip {
                    // Back-to-front Porter-Duff over composite (upsampling bilinearly if downsampled)
                    guard let compEnc = cb.makeComputeCommandEncoder() else {
                        throw MetalContextError.commandEncoderUnavailable("bokehCompositeLayer")
                    }
                    var compParams = CompositeParams(
                        dstWidth: UInt32(width),
                        dstHeight: UInt32(height),
                        srcWidth: UInt32(convW),
                        srcHeight: UInt32(convH)
                    )
                    compEnc.setComputePipelineState(metal.bokehCompositeLayerPSO)
                    compEnc.setTexture(currentAccum, index: 0)
                    compEnc.setTexture(convOutputTex, index: 1)
                    compEnc.setTexture(nextAccum, index: 2)
                    compEnc.setBytes(&compParams, length: MemoryLayout<CompositeParams>.stride, index: 0)
                    MetalContext.dispatch2D(encoder: compEnc, pipeline: metal.bokehCompositeLayerPSO, width: width, height: height)
                    compEnc.endEncoding()
                }

                try commitCommandBuffer(cb, wait: isExport, label: "BokehRenderer.convolve")
                yOffset += stripH
            }

            swap(&currentAccum, &nextAccum)

            if isExport {
                scratch.releaseLayerTexture()
                scratch.releaseConvTexture()
                scratch.releaseDownsampleConvTextures()
                progress?(Double(stepIdx + 1) / Double(totalLayers))
            }
        }

        if isExport {
            // Export scratch is temporary and exclusively owned; return currentAccum directly to save a full-res copy.
            progress?(1.0)
            let elapsedMS = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
            return (currentAccum, elapsedMS)
        }

        // Copy final accumulated result into an immutable output texture (prevents read/write race with MTKView)
        let outputTexture = try metal.makeTexture2D(
            width: width,
            height: height,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead, .shaderWrite],
            storageMode: .private
        )
        let finalCB = try makeCommandBuffer()
        guard let blit = finalCB.makeBlitCommandEncoder() else {
            throw MetalContextError.commandEncoderUnavailable("outputTexture.copy")
        }
        blit.copy(
            from: currentAccum,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: width, height: height, depth: 1),
            to: outputTexture,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blit.endEncoding()
        try commitCommandBuffer(finalCB, wait: true, label: "BokehRenderer.finalCopy")
        progress?(1.0)

        let elapsedMS = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        return (outputTexture, elapsedMS)
    }

    private func obtainLayerPSFTexture(psfSize: Int, fieldCount: Int) throws -> any MTLTexture {
        if let existing = cachedLayerPSF,
           cachedLayerPSFSize == psfSize,
           cachedLayerPSFFields == fieldCount
        {
            return existing
        }

        let mipCount = max(1, Int(floor(log2(Double(psfSize)))) + 1)
        let desc = MTLTextureDescriptor()
        desc.textureType = .type2DArray
        desc.pixelFormat = .rgba16Float
        desc.width = psfSize
        desc.height = psfSize
        desc.arrayLength = max(1, fieldCount)
        desc.mipmapLevelCount = mipCount
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private

        guard let tex = metal.device.makeTexture(descriptor: desc) else {
            throw MetalContextError.textureAllocationFailed(width: psfSize, height: psfSize, format: "layerPSF")
        }
        cachedLayerPSF = tex
        cachedLayerPSFSize = psfSize
        cachedLayerPSFFields = fieldCount
        return tex
    }

    private func clearTexture(_ texture: any MTLTexture) throws {
        guard let cb = metal.commandQueue.makeCommandBuffer() else {
            throw MetalContextError.commandQueueUnavailable
        }
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = texture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        guard let enc = cb.makeRenderCommandEncoder(descriptor: rpd) else {
            throw MetalContextError.commandEncoderUnavailable("clearTexture")
        }
        enc.endEncoding()
        try MetalContext.commitAndWait(cb, label: "BokehRenderer.clearTexture")
    }

    private func encodePullPush(
        commandBuffer cb: any MTLCommandBuffer,
        sourceTexture: any MTLTexture,
        membershipTexture: any MTLTexture,
        pullLevels: [any MTLTexture],
        pushLevels: [any MTLTexture],
        layerIndex: Int
    ) throws {
        let width = pullLevels[0].width
        let height = pullLevels[0].height
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw MetalContextError.commandEncoderUnavailable("bokehPullDown")
        }

        // Level 0 init
        var lp = LayerIndexParams(
            width: UInt32(width),
            height: UInt32(height),
            layerIndex: UInt32(layerIndex),
            useOcclusionFill: 1
        )
        enc.setComputePipelineState(metal.bokehLayerInitPullPSO)
        enc.setTexture(sourceTexture, index: 0)
        enc.setTexture(membershipTexture, index: 1)
        enc.setTexture(pullLevels[0], index: 2)
        enc.setBytes(&lp, length: MemoryLayout<LayerIndexParams>.stride, index: 0)
        MetalContext.dispatch2D(encoder: enc, pipeline: metal.bokehLayerInitPullPSO, width: width, height: height)

        // Pull down
        let levelCount = pullLevels.count
        enc.setComputePipelineState(metal.bokehPullDownPSO)
        for lvl in 1..<levelCount {
            let src = pullLevels[lvl - 1]
            let dst = pullLevels[lvl]
            var downParams = PullPushDownParams(
                srcWidth: UInt32(src.width),
                srcHeight: UInt32(src.height),
                dstWidth: UInt32(dst.width),
                dstHeight: UInt32(dst.height)
            )
            enc.setTexture(src, index: 0)
            enc.setTexture(dst, index: 1)
            enc.setBytes(&downParams, length: MemoryLayout<PullPushDownParams>.stride, index: 0)
            MetalContext.dispatch2D(encoder: enc, pipeline: metal.bokehPullDownPSO, width: dst.width, height: dst.height)
        }
        enc.endEncoding()

        // Copy coarsest pull level -> coarsest push level
        let topIdx = levelCount - 1
        let topPull = pullLevels[topIdx]
        let topPush = pushLevels[topIdx]
        guard let blit = cb.makeBlitCommandEncoder() else {
            throw MetalContextError.commandEncoderUnavailable("pullPush.topCopy")
        }
        blit.copy(
            from: topPull,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: topPull.width, height: topPull.height, depth: 1),
            to: topPush,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blit.endEncoding()

        // Push up from coarsest-1 to 0
        guard let pushEnc = cb.makeComputeCommandEncoder() else {
            throw MetalContextError.commandEncoderUnavailable("bokehPushUp")
        }
        pushEnc.setComputePipelineState(metal.bokehPushUpPSO)
        for lvl in stride(from: topIdx - 1, through: 0, by: -1) {
            let fine = pullLevels[lvl]
            let coarse = pushLevels[lvl + 1]
            let dst = pushLevels[lvl]
            var upParams = PullPushUpParams(
                srcWidth: UInt32(coarse.width),
                srcHeight: UInt32(coarse.height),
                dstWidth: UInt32(dst.width),
                dstHeight: UInt32(dst.height)
            )
            pushEnc.setTexture(fine, index: 0)
            pushEnc.setTexture(coarse, index: 1)
            pushEnc.setTexture(dst, index: 2)
            pushEnc.setBytes(&upParams, length: MemoryLayout<PullPushUpParams>.stride, index: 0)
            MetalContext.dispatch2D(encoder: pushEnc, pipeline: metal.bokehPushUpPSO, width: dst.width, height: dst.height)
        }
        pushEnc.endEncoding()
    }
}
