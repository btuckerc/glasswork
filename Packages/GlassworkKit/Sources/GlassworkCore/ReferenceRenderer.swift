import Foundation

/// Options controlling `ReferenceRenderer`.
public struct RenderOptions: Sendable, Equatable {
    /// Depth-to-CoC distance mapping mode (defaults to `.equivalentMagnification`).
    public var mapping: DistanceMapping
    /// Matches the Metal renderer's CoC-driven resolution-adaptive strategy: downsamples layers
    /// by cascaded 2× steps (`|c_l| > 12 → 2×`, `> 32 → 4×`, `> 96 → 8×`, `> 288 → 16×`, …) before
    /// convolving, then upsamples bilinearly. Layer 0 and compositing always remain full resolution.
    public var downsampleLargeLayers: Bool
    /// In-focus dead zone half-width in pixels (`|c_px| <= deadZonePx` → 100% layer 0).
    public var deadZonePx: Float

    public init(
        mapping: DistanceMapping = .equivalentMagnification,
        downsampleLargeLayers: Bool = true,
        deadZonePx: Float = 0.5
    ) {
        self.mapping = mapping
        self.downsampleLargeLayers = downsampleLargeLayers
        self.deadZonePx = deadZonePx
    }
}

/// Errors thrown by `ReferenceRenderer` when validating inputs.
public enum ReferenceRendererError: Error, Sendable, Equatable {
    case unknownLens(String)
    case dimensionMismatch(imageWidth: Int, imageHeight: Int, depthWidth: Int, depthHeight: Int)
}

/// CPU reference implementation of the layered bokeh renderer in `docs/architecture.md`.
///
/// Serves as the correctness oracle for the Metal GPU renderer.
public struct ReferenceRenderer: Sendable {
    public init() {}

    /// Renders a photo using a lens from a loaded `PSFBank`.
    public func render(
        image: RGBImage,
        depth: DepthMap,
        fPx: Float,
        bank: PSFBank,
        lensID: String,
        stop: Float,
        focusDistanceMeters: Float,
        options: RenderOptions = .init()
    ) throws -> RGBImage {
        guard let lensData = bank.lens(id: lensID) else {
            throw ReferenceRendererError.unknownLens(lensID)
        }
        guard image.width == depth.width && image.height == depth.height else {
            throw ReferenceRendererError.dimensionMismatch(
                imageWidth: image.width,
                imageHeight: image.height,
                depthWidth: depth.width,
                depthHeight: depth.height
            )
        }
        return render(
            image: image,
            depth: depth,
            fPx: fPx,
            psfProvider: lensData,
            focalLengthMM: lensData.entry.focalLengthMM,
            stop: stop,
            focusDistanceMeters: focusDistanceMeters,
            options: options
        )
    }

    /// Renders a photo using any `PSFProvider` (e.g. `PSFLensData` or `SyntheticPSF`).
    public func render(
        image: RGBImage,
        depth: DepthMap,
        fPx: Float,
        psfProvider: some PSFProvider,
        focalLengthMM: Float,
        stop: Float,
        focusDistanceMeters: Float,
        options: RenderOptions = .init()
    ) -> RGBImage {
        precondition(
            image.width == depth.width && image.height == depth.height,
            "Image and depth dimensions must match"
        )
        let width = image.width
        let height = image.height
        let pxPerMM = LensMath.pxPerMM(width: width, height: height)
        let fSrcEq = LensMath.sourceEquivalentFocalLength(fPx: fPx, width: width, height: height)

        let count = width * height
        var cocPx = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let cocMM = LensMath.signedCoCMM(
                depthMeters: depth.depths[i],
                focusDistanceMeters: focusDistanceMeters,
                focalLengthMM: focalLengthMM,
                fNumber: stop,
                mapping: options.mapping,
                sourceEquivalentFocalLengthMM: fSrcEq
            )
            cocPx[i] = cocMM * pxPerMM
        }

        return render(
            image: image,
            cocPx: cocPx,
            psfProvider: psfProvider,
            stop: stop,
            options: options
        )
    }

    /// Renders a photo from a precomputed signed per-pixel CoC map (in pixels).
    public func render(
        image: RGBImage,
        cocPx: [Float],
        psfProvider: some PSFProvider,
        stop: Float,
        options: RenderOptions = .init()
    ) -> RGBImage {
        let width = image.width
        let height = image.height
        let pixelCount = width * height
        precondition(cocPx.count == pixelCount, "cocPx count must match image pixel count")

        // 1. Find max |c_px|; if every pixel is in focus, bypass bit-identically.
        var maxAbsCoC: Float = 0
        for i in 0..<pixelCount {
            let a = abs(cocPx[i])
            if a.isFinite && a > maxAbsCoC {
                maxAbsCoC = a
            }
        }
        if maxAbsCoC <= options.deadZonePx {
            return image
        }

        // 2. Build layer plan and per-pixel soft memberships.
        let plan = LayerPlan(maxAbsCoCPx: maxAbsCoC, deadZonePx: options.deadZonePx)
        let layerCount = plan.count
        var memberships = [LayerMembership](
            repeating: LayerMembership(lowerIndex: plan.zeroIndex, lowerWeight: 1, upperIndex: plan.zeroIndex, upperWeight: 0),
            count: pixelCount
        )
        var layerHasMembers = [Bool](repeating: false, count: layerCount)
        var minPixelLayer = layerCount - 1

        for i in 0..<pixelCount {
            let m = plan.membership(for: cocPx[i])
            memberships[i] = m
            if m.lowerWeight > 0 {
                layerHasMembers[m.lowerIndex] = true
            }
            if m.upperWeight > 0 {
                layerHasMembers[m.upperIndex] = true
            }
            if m.upperIndex < minPixelLayer {
                minPixelLayer = m.upperIndex
            }
        }

        let pxPerMM = LensMath.pxPerMM(width: width, height: height)
        var outRGB = [SIMD3<Float>](repeating: .zero, count: pixelCount)

        // 3–5. Process each active layer back-to-front (most positive CoC first, most negative last).
        for layerIndex in plan.backToFrontIndices {
            guard layerHasMembers[layerIndex] else { continue }

            // Occlusion fill is only needed if at least one pixel is strictly nearer than this layer.
            let needsOcclusionFill = minPixelLayer < layerIndex
            let inpainted: [SIMD3<Float>]? = needsOcclusionFill
                ? Self.pullPushInpaint(
                    image: image,
                    memberships: memberships,
                    layerIndex: layerIndex
                )
                : nil

            // Layer 0 is the identity (no PSF convolution).
            if layerIndex == plan.zeroIndex {
                for i in 0..<pixelCount {
                    let m = memberships[i]
                    let rgbPremult: SIMD3<Float>
                    let alpha: Float
                    if layerIndex < m.lowerIndex {
                        continue
                    } else if layerIndex == m.lowerIndex {
                        if m.upperIndex == layerIndex {
                            outRGB[i] = image.pixels[i]
                            continue
                        } else {
                            alpha = m.lowerWeight
                            rgbPremult = image.pixels[i] * alpha
                        }
                    } else if layerIndex == m.upperIndex {
                        outRGB[i] = image.pixels[i]
                        continue
                    } else {
                        // Strictly nearer pixel occluded behind layer 0
                        outRGB[i] = inpainted![i]
                        continue
                    }
                    let invA = 1.0 - min(max(alpha, 0.0), 1.0)
                    outRGB[i] = rgbPremult + outRGB[i] * invA
                }
                continue
            }

            // Assemble premultiplied (w * rgb, w) buffer for this layer.
            var layerBuf = [SIMD4<Float>](repeating: .zero, count: pixelCount)
            for i in 0..<pixelCount {
                let m = memberships[i]
                if layerIndex < m.lowerIndex {
                    // Strictly farther than this layer -> transparent.
                    continue
                } else if layerIndex == m.lowerIndex {
                    if m.upperIndex == layerIndex {
                        let p = image.pixels[i]
                        layerBuf[i] = SIMD4<Float>(p.x, p.y, p.z, 1.0)
                    } else {
                        let w = m.lowerWeight
                        let p = image.pixels[i] * w
                        layerBuf[i] = SIMD4<Float>(p.x, p.y, p.z, w)
                    }
                } else if layerIndex == m.upperIndex {
                    let p = image.pixels[i]
                    layerBuf[i] = SIMD4<Float>(p.x, p.y, p.z, 1.0)
                } else {
                    // Strictly nearer than this layer -> opaque occlusion fill.
                    let fill = inpainted![i]
                    layerBuf[i] = SIMD4<Float>(fill.x, fill.y, fill.z, 1.0)
                }
            }

            // Determine optional resolution-adaptive downsampling matching docs/architecture.md.
            let cocLayerPx = plan.centersPx[layerIndex]
            let absC = abs(cocLayerPx)
            let scale: Int
            if options.downsampleLargeLayers {
                let targetSteps = LayerPlan.cocDownsampleSteps(forAbsCoCPx: absC)
                var s = 1
                var step = 0
                while step < targetSteps && width >= (s * 8) && height >= (s * 8) {
                    s *= 2
                    step += 1
                }
                scale = s
            } else {
                scale = 1
            }

            let defocusMM = cocLayerPx / pxPerMM
            let convolved: [SIMD4<Float>]
            if scale > 1 {
                let (downBuf, downW, downH) = Self.boxDownsample(layerBuf, width: width, height: height, scale: scale)
                let downConv = Self.convolveLayer(
                    buffer: downBuf,
                    width: downW,
                    height: downH,
                    psfProvider: psfProvider,
                    stop: stop,
                    defocusMM: defocusMM,
                    pxPerMM: pxPerMM / Float(scale)
                )
                convolved = Self.bilinearUpsample(downConv, srcWidth: downW, srcHeight: downH, dstWidth: width, dstHeight: height)
            } else {
                convolved = Self.convolveLayer(
                    buffer: layerBuf,
                    width: width,
                    height: height,
                    psfProvider: psfProvider,
                    stop: stop,
                    defocusMM: defocusMM,
                    pxPerMM: pxPerMM
                )
            }

            // Back-to-front Porter-Duff over composite:
            // out = layer.rgbPremult + (1 - clamp(layer.w, 0, 1)) * out
            for i in 0..<pixelCount {
                let c = convolved[i]
                let a = min(max(c.w, 0.0), 1.0)
                let invA = 1.0 - a
                let prev = outRGB[i]
                outRGB[i] = SIMD3<Float>(
                    c.x + invA * prev.x,
                    c.y + invA * prev.y,
                    c.z + invA * prev.z
                )
            }
        }

        return RGBImage(width: width, height: height, pixels: outRGB)
    }

    // MARK: - Pull-Push Occlusion Inpainting

    private static func pullPushInpaint(
        image: RGBImage,
        memberships: [LayerMembership],
        layerIndex: Int
    ) -> [SIMD3<Float>] {
        let width = image.width
        let height = image.height
        let count = width * height

        // Level 0: known member pixels store (rgb, w = membershipWeight), others store (0, 0).
        var level0 = [SIMD4<Float>](repeating: .zero, count: count)
        for i in 0..<count {
            let m = memberships[i]
            var w: Float = 0
            if m.lowerIndex == layerIndex {
                w += m.lowerWeight
            }
            if m.upperIndex == layerIndex && m.upperIndex != m.lowerIndex {
                w += m.upperWeight
            }
            if w > 0 {
                let p = image.pixels[i]
                level0[i] = SIMD4<Float>(p.x, p.y, p.z, w)
            }
        }

        // Build mip pyramid (pull).
        var levels: [[SIMD4<Float>]] = [level0]
        var widths: [Int] = [width]
        var heights: [Int] = [height]

        var curW = width
        var curH = height
        while curW > 1 || curH > 1 {
            let nextW = max(1, (curW + 1) / 2)
            let nextH = max(1, (curH + 1) / 2)
            let prev = levels[levels.count - 1]
            var next = [SIMD4<Float>](repeating: .zero, count: nextW * nextH)

            for y in 0..<nextH {
                let sy0 = y * 2
                let sy1 = min(sy0 + 1, curH - 1)
                for x in 0..<nextW {
                    let sx0 = x * 2
                    let sx1 = min(sx0 + 1, curW - 1)

                    var sumRGB = SIMD3<Float>.zero
                    var sumW: Float = 0
                    var childCount: Float = 0

                    let ys = sy0 == sy1 ? 1 : 2
                    let xs = sx0 == sx1 ? 1 : 2
                    for dy in 0..<ys {
                        let rowOff = (sy0 + dy) * curW
                        for dx in 0..<xs {
                            let c = prev[rowOff + sx0 + dx]
                            if c.w > 0 {
                                sumRGB += SIMD3<Float>(c.x, c.y, c.z) * c.w
                                sumW += c.w
                            }
                            childCount += 1
                        }
                    }

                    if sumW > 1e-12 {
                        let avgRGB = sumRGB / sumW
                        let avgW = min(1.0, sumW / childCount)
                        next[y * nextW + x] = SIMD4<Float>(avgRGB.x, avgRGB.y, avgRGB.z, avgW)
                    }
                }
            }

            levels.append(next)
            widths.append(nextW)
            heights.append(nextH)
            curW = nextW
            curH = nextH
        }

        // Push back from coarsest to finest, filling holes smoothly.
        for lvl in stride(from: levels.count - 2, through: 0, by: -1) {
            let dstW = widths[lvl]
            let dstH = heights[lvl]
            let srcW = widths[lvl + 1]
            let srcH = heights[lvl + 1]
            let coarse = levels[lvl + 1]
            var fine = levels[lvl]

            let scaleX = Float(srcW) / Float(dstW)
            let scaleY = Float(srcH) / Float(dstH)

            for y in 0..<dstH {
                let fy = (Float(y) + 0.5) * scaleY - 0.5
                let y0 = max(0, min(srcH - 1, Int(floor(fy))))
                let y1 = min(srcH - 1, y0 + 1)
                let ty = min(max(fy - Float(y0), 0.0), 1.0)
                let row0 = y0 * srcW
                let row1 = y1 * srcW

                for x in 0..<dstW {
                    let idx = y * dstW + x
                    let cur = fine[idx]
                    if cur.w >= 1.0 {
                        continue
                    }

                    let fx = (Float(x) + 0.5) * scaleX - 0.5
                    let x0 = max(0, min(srcW - 1, Int(floor(fx))))
                    let x1 = min(srcW - 1, x0 + 1)
                    let tx = min(max(fx - Float(x0), 0.0), 1.0)

                    let c00 = coarse[row0 + x0]
                    let c10 = coarse[row0 + x1]
                    let c01 = coarse[row1 + x0]
                    let c11 = coarse[row1 + x1]

                    let top = c00 * (1.0 - tx) + c10 * tx
                    let bot = c01 * (1.0 - tx) + c11 * tx
                    let upsampled = top * (1.0 - ty) + bot * ty

                    let w = cur.w
                    let blended = SIMD3<Float>(cur.x, cur.y, cur.z) * w
                        + SIMD3<Float>(upsampled.x, upsampled.y, upsampled.z) * (1.0 - w)
                    fine[idx] = SIMD4<Float>(blended.x, blended.y, blended.z, 1.0)
                }
            }
            levels[lvl] = fine
        }

        let filled = levels[0]
        var result = [SIMD3<Float>](repeating: .zero, count: count)
        for i in 0..<count {
            let v = filled[i]
            result[i] = SIMD3<Float>(v.x, v.y, v.z)
        }
        return result
    }

    // MARK: - PSF Mipmap & Layer Convolution

    private struct PSFMipLevel {
        let size: Int
        /// `(r, g, b, meanRGB)`
        let texels: [SIMD4<Float>]

        @inline(__always)
        func sampleBilinear(fx: Float, fy: Float) -> SIMD4<Float> {
            let maxIdx = size - 1
            let x0 = Int(floor(fx))
            let y0 = Int(floor(fy))
            let tx = fx - Float(x0)
            let ty = fy - Float(y0)

            let cx0 = max(0, min(maxIdx, x0))
            let cx1 = max(0, min(maxIdx, x0 + 1))
            let cy0 = max(0, min(maxIdx, y0))
            let cy1 = max(0, min(maxIdx, y0 + 1))

            let r0 = cy0 * size
            let r1 = cy1 * size
            let v00 = texels[r0 + cx0]
            let v10 = texels[r0 + cx1]
            let v01 = texels[r1 + cx0]
            let v11 = texels[r1 + cx1]

            let top = v00 + (v10 - v00) * tx
            let bot = v01 + (v11 - v01) * tx
            return top + (bot - top) * ty
        }
    }

    private struct PSFMipPyramid {
        let baseSize: Int
        let extentMM: Float
        let energyRGB: SIMD3<Float>
        let levels: [PSFMipLevel]

        init(sample: PSFSample) {
            self.baseSize = sample.size
            self.extentMM = sample.extentMM
            self.energyRGB = sample.energyRGB

            var baseTexels = [SIMD4<Float>](repeating: .zero, count: sample.rgb.count)
            for i in 0..<sample.rgb.count {
                let c = sample.rgb[i]
                let mean = (c.x + c.y + c.z) / 3.0
                baseTexels[i] = SIMD4<Float>(c.x, c.y, c.z, mean)
            }

            var lvls: [PSFMipLevel] = [PSFMipLevel(size: sample.size, texels: baseTexels)]
            var curSize = sample.size
            while curSize > 1 {
                let nextSize = max(1, curSize / 2)
                let prev = lvls[lvls.count - 1].texels
                var next = [SIMD4<Float>](repeating: .zero, count: nextSize * nextSize)
                for y in 0..<nextSize {
                    let sy0 = y * 2
                    let sy1 = min(sy0 + 1, curSize - 1)
                    for x in 0..<nextSize {
                        let sx0 = x * 2
                        let sx1 = min(sx0 + 1, curSize - 1)
                        let sum = prev[sy0 * curSize + sx0]
                            + prev[sy0 * curSize + sx1]
                            + prev[sy1 * curSize + sx0]
                            + prev[sy1 * curSize + sx1]
                        next[y * nextSize + x] = sum * 0.25
                    }
                }
                lvls.append(PSFMipLevel(size: nextSize, texels: next))
                curSize = nextSize
            }
            self.levels = lvls
        }

        @inline(__always)
        func levelIndex(forExtentPx extentPx: Float) -> Int {
            let texelsPerPixel = Float(baseSize) / max(2.0 * extentPx, 1e-4)
            if texelsPerPixel <= 1.0 {
                return 0
            }
            return min(levels.count - 1, max(0, Int(floor(log2(texelsPerPixel)))))
        }

        func level(forExtentPx extentPx: Float) -> PSFMipLevel {
            levels[levelIndex(forExtentPx: extentPx)]
        }
    }

    private struct CompactTap {
        let sx: Int
        let sy: Int
        let weight: SIMD4<Float>
    }

    private static func convolveLayer(
        buffer: [SIMD4<Float>],
        width: Int,
        height: Int,
        psfProvider: some PSFProvider,
        stop: Float,
        defocusMM: Float,
        pxPerMM: Float
    ) -> [SIMD4<Float>] {
        // Fast path for spatially invariant, non-rotating PSFs (e.g. SyntheticPSF).
        if !psfProvider.isFieldDependent && !psfProvider.rotatesWithFieldAngle {
            let sample = psfProvider.psf(stop: stop, defocusMM: defocusMM, fieldHeight: 0.0)
            let extentPx = sample.extentMM * pxPerMM
            if extentPx < 0.25 {
                let e = sample.energyRGB
                return buffer.map { SIMD4<Float>($0.x * e.x, $0.y * e.y, $0.z * e.z, $0.w) }
            }
            let pyramid = PSFMipPyramid(sample: sample)
            let mip = pyramid.level(forExtentPx: extentPx)
            let m = Float(mip.size)
            let tapRadius = Int(ceil(extentPx))

            var rawTaps: [CompactTap] = []
            rawTaps.reserveCapacity((2 * tapRadius + 1) * (2 * tapRadius + 1))
            var sumW = SIMD4<Float>.zero

            for sy in -tapRadius...tapRadius {
                // Gather offset (sx, sy) corresponds to PSF local (-sx, -sy)
                let v = Float(-sy) / extentPx
                if abs(v) >= 1.0 { continue }
                let fy = (v * 0.5 + 0.5) * m - 0.5
                for sx in -tapRadius...tapRadius {
                    let u = Float(-sx) / extentPx
                    if abs(u) >= 1.0 { continue }
                    let fx = (u * 0.5 + 0.5) * m - 0.5
                    let k = mip.sampleBilinear(fx: fx, fy: fy)
                    if k.w > 1e-8 || k.x > 1e-8 || k.y > 1e-8 || k.z > 1e-8 {
                        rawTaps.append(CompactTap(sx: sx, sy: sy, weight: k))
                        sumW += k
                    }
                }
            }

            if sumW.w <= 1e-12 {
                let e = sample.energyRGB
                return buffer.map { SIMD4<Float>($0.x * e.x, $0.y * e.y, $0.z * e.z, $0.w) }
            }

            let e = sample.energyRGB
            let normScale = SIMD4<Float>(
                sumW.x > 1e-12 ? e.x / sumW.x : 0,
                sumW.y > 1e-12 ? e.y / sumW.y : 0,
                sumW.z > 1e-12 ? e.z / sumW.z : 0,
                1.0 / sumW.w
            )
            let taps = rawTaps.map { CompactTap(sx: $0.sx, sy: $0.sy, weight: $0.weight * normScale) }

            var out = [SIMD4<Float>](repeating: .zero, count: width * height)
            let maxX = width - 1
            let maxY = height - 1
            for y in 0..<height {
                let outRow = y * width
                for x in 0..<width {
                    var acc = SIMD4<Float>.zero
                    for tap in taps {
                        let ix = min(max(x + tap.sx, 0), maxX)
                        let iy = min(max(y + tap.sy, 0), maxY)
                        acc += buffer[iy * width + ix] * tap.weight
                    }
                    out[outRow + x] = acc
                }
            }
            return out
        }

        // General path: field-height-dependent PSF with per-field extent and per-pixel radial rotation by θ.
        let fieldGrid = psfProvider.fieldHeightGrid.isEmpty ? [0.0] : psfProvider.fieldHeightGrid
        let pyramids = fieldGrid.map { h in
            PSFMipPyramid(sample: psfProvider.psf(stop: stop, defocusMM: defocusMM, fieldHeight: h))
        }

        let cx = Float(width) * 0.5
        let cy = Float(height) * 0.5
        let halfDiag = max(0.5 * hypot(Float(width), Float(height)), 1e-6)
        let maxX = width - 1
        let maxY = height - 1
        let rotates = psfProvider.rotatesWithFieldAngle
        let radiusScale: Float = rotates ? 1.4142136 : 1.0

        var out = [SIMD4<Float>](repeating: .zero, count: width * height)

        for y in 0..<height {
            let dy = (Float(y) + 0.5) - cy
            let outRow = y * width
            for x in 0..<width {
                let dx = (Float(x) + 0.5) - cx
                let r = hypot(dx, dy)
                let h = min(1.0, r / halfDiag)

                let (fi0, fi1, tf) = lookupField(h, grid: fieldGrid)
                let singleSlice = (fi0 == fi1)
                let energyRGB = singleSlice
                    ? pyramids[fi0].energyRGB
                    : (pyramids[fi0].energyRGB * (1.0 - tf) + pyramids[fi1].energyRGB * tf)
                let extentMM = singleSlice
                    ? pyramids[fi0].extentMM
                    : (pyramids[fi0].extentMM * (1.0 - tf) + pyramids[fi1].extentMM * tf)
                let extentPx = extentMM * pxPerMM

                if !extentPx.isFinite || extentPx < 0.25 {
                    let src = buffer[outRow + x]
                    out[outRow + x] = SIMD4<Float>(
                        src.x * energyRGB.x,
                        src.y * energyRGB.y,
                        src.z * energyRGB.z,
                        src.w
                    )
                    continue
                }

                let cosT: Float
                let sinT: Float
                if rotates && r > 1e-6 {
                    cosT = dx / r
                    sinT = dy / r
                } else {
                    cosT = 1.0
                    sinT = 0.0
                }

                let mipIdx = pyramids[fi0].levelIndex(forExtentPx: extentPx)
                let mip0 = pyramids[fi0].levels[mipIdx]
                let mip1 = pyramids[fi1].levels[min(mipIdx, pyramids[fi1].levels.count - 1)]
                let mipSize = Float(mip0.size)
                let halfM = mipSize * 0.5
                let centerCoord = halfM - 0.5
                let minCoord: Float = -0.5
                let maxCoord: Float = mipSize - 0.5
                let invExtentHalfM = halfM / extentPx
                let tapRadius = Int(ceil(extentPx * radiusScale))

                let stepCos = invExtentHalfM * cosT
                let stepSin = invExtentHalfM * sinT

                var acc = SIMD4<Float>.zero
                var sumW = SIMD4<Float>.zero

                for sy in -tapRadius...tapRadius {
                    let iy = min(max(y + sy, 0), maxY)
                    let rowOff = iy * width
                    let fsy = Float(sy)
                    // At sx = -tapRadius:
                    // fx = center - sx * stepCos - sy * stepSin
                    // fy = center + sx * stepSin - sy * stepCos
                    var fx = centerCoord + Float(tapRadius) * stepCos - fsy * stepSin
                    var fy = centerCoord - Float(tapRadius) * stepSin - fsy * stepCos

                    for sx in -tapRadius...tapRadius {
                        if fx > minCoord && fx < maxCoord && fy > minCoord && fy < maxCoord {
                            let k: SIMD4<Float>
                            if singleSlice {
                                k = mip0.sampleBilinear(fx: fx, fy: fy)
                            } else {
                                let k0 = mip0.sampleBilinear(fx: fx, fy: fy)
                                let k1 = mip1.sampleBilinear(fx: fx, fy: fy)
                                k = k0 + (k1 - k0) * tf
                            }
                            if k.w > 1e-8 || k.x > 1e-8 || k.y > 1e-8 || k.z > 1e-8 {
                                let ix = min(max(x + sx, 0), maxX)
                                acc += buffer[rowOff + ix] * k
                                sumW += k
                            }
                        }
                        fx -= stepCos
                        fy += stepSin
                    }
                }

                if sumW.w > 1e-12 {
                    out[outRow + x] = SIMD4<Float>(
                        sumW.x > 1e-12 ? (acc.x / sumW.x) * energyRGB.x : 0,
                        sumW.y > 1e-12 ? (acc.y / sumW.y) * energyRGB.y : 0,
                        sumW.z > 1e-12 ? (acc.z / sumW.z) * energyRGB.z : 0,
                        acc.w / sumW.w
                    )
                } else {
                    let src = buffer[outRow + x]
                    out[outRow + x] = SIMD4<Float>(
                        src.x * energyRGB.x,
                        src.y * energyRGB.y,
                        src.z * energyRGB.z,
                        src.w
                    )
                }
            }
        }

        return out
    }

    @inline(__always)
    private static func lookupField(_ h: Float, grid: [Float]) -> (Int, Int, Float) {
        let n = grid.count
        if n <= 1 || h <= grid[0] {
            return (0, 0, 0)
        }
        let last = n - 1
        if h >= grid[last] {
            return (last, last, 0)
        }
        var lo = 0
        var hi = last
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1
            if grid[mid] <= h {
                lo = mid
            } else {
                hi = mid
            }
        }
        let span = grid[hi] - grid[lo]
        let t = span > 0 ? (h - grid[lo]) / span : 0
        return (lo, hi, t)
    }

    // MARK: - Resolution-Adaptive Resampling

    private static func boxDownsample(
        _ src: [SIMD4<Float>],
        width: Int,
        height: Int,
        scale: Int
    ) -> ([SIMD4<Float>], Int, Int) {
        let dstW = max(1, (width + scale - 1) / scale)
        let dstH = max(1, (height + scale - 1) / scale)
        var dst = [SIMD4<Float>](repeating: .zero, count: dstW * dstH)

        for y in 0..<dstH {
            let y0 = y * scale
            let y1 = min(y0 + scale, height)
            for x in 0..<dstW {
                let x0 = x * scale
                let x1 = min(x0 + scale, width)
                var sum = SIMD4<Float>.zero
                var count: Float = 0
                for sy in y0..<y1 {
                    let row = sy * width
                    for sx in x0..<x1 {
                        sum += src[row + sx]
                        count += 1
                    }
                }
                dst[y * dstW + x] = sum / count
            }
        }
        return (dst, dstW, dstH)
    }

    private static func bilinearUpsample(
        _ src: [SIMD4<Float>],
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int
    ) -> [SIMD4<Float>] {
        var dst = [SIMD4<Float>](repeating: .zero, count: dstWidth * dstHeight)
        let scaleX = Float(srcWidth) / Float(dstWidth)
        let scaleY = Float(srcHeight) / Float(dstHeight)

        for y in 0..<dstHeight {
            let fy = (Float(y) + 0.5) * scaleY - 0.5
            let y0 = max(0, min(srcHeight - 1, Int(floor(fy))))
            let y1 = min(srcHeight - 1, y0 + 1)
            let ty = min(max(fy - Float(y0), 0.0), 1.0)
            let row0 = y0 * srcWidth
            let row1 = y1 * srcWidth
            let dstRow = y * dstWidth

            for x in 0..<dstWidth {
                let fx = (Float(x) + 0.5) * scaleX - 0.5
                let x0 = max(0, min(srcWidth - 1, Int(floor(fx))))
                let x1 = min(srcWidth - 1, x0 + 1)
                let tx = min(max(fx - Float(x0), 0.0), 1.0)

                let v00 = src[row0 + x0]
                let v10 = src[row0 + x1]
                let v01 = src[row1 + x0]
                let v11 = src[row1 + x1]

                let top = v00 + (v10 - v00) * tx
                let bot = v01 + (v11 - v01) * tx
                dst[dstRow + x] = top + (bot - top) * ty
            }
        }
        return dst
    }
}
