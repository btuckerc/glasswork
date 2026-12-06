import Foundation
import Testing
@testable import GlassworkCore

@Suite("ReferenceRenderer")
struct ReferenceRendererTests {
    private let renderer = ReferenceRenderer()

    @Test("In-focus plane is bit-identical to input")
    func inFocusBitIdentical() {
        let w = 64, h = 48
        var pixels = [SIMD3<Float>]()
        pixels.reserveCapacity(w * h)
        for y in 0..<h {
            for x in 0..<w {
                // Include HDR values > 1.0 and fine detail
                let r = Float((x * 37 + y * 13) % 251) / 100.0
                let g = Float((x * 19 + y * 41) % 199) / 120.0
                let b = Float((x * 7 + y * 53) % 173) / 150.0
                pixels.append(SIMD3<Float>(r, g, b))
            }
        }
        let image = RGBImage(width: w, height: h, pixels: pixels)
        let depth = DepthMap(width: w, height: h, repeating: 2.0)
        let fPx = LensMath.fPx(fromEquivalent35mm: 24.0, width: w, height: h)

        let out = renderer.render(
            image: image,
            depth: depth,
            fPx: fPx,
            psfProvider: SyntheticPSF(),
            focalLengthMM: 50.0,
            stop: 1.4,
            focusDistanceMeters: 2.0
        )

        #expect(out.width == w && out.height == h)
        for i in 0..<pixels.count {
            #expect(out.pixels[i].x.bitPattern == image.pixels[i].x.bitPattern)
            #expect(out.pixels[i].y.bitPattern == image.pixels[i].y.bitPattern)
            #expect(out.pixels[i].z.bitPattern == image.pixels[i].z.bitPattern)
        }
    }

    @Test("Flat field preserves mean within 1e-3 on-axis at any depth (on and between layers)")
    func flatFieldMeanPreserved() {
        let w = 64, h = 48
        let color = SIMD3<Float>(0.65, 0.42, 1.35) // extended linear HDR value
        let image = RGBImage(width: w, height: h, repeating: color)
        let psf = SyntheticPSF(size: 32, blades: 0)

        // Test both on-layer and mid-layer CoC values, front and back defocus, full and downsampled
        for coc: Float in [-18.0, -10.0, -4.0, 0.0, 2.5, 8.0, 10.0, 16.0, 22.0] {
            let cocMap = [Float](repeating: coc, count: w * h)
            let out = renderer.render(image: image, cocPx: cocMap, psfProvider: psf, stop: 1.4)

            // Check on-axis central region
            var sum = SIMD3<Double>.zero
            var count = 0
            for y in (h / 4)..<(3 * h / 4) {
                for x in (w / 4)..<(3 * w / 4) {
                    let p = out[x, y]
                    sum += SIMD3<Double>(Double(p.x), Double(p.y), Double(p.z))
                    count += 1
                }
            }
            let mean = sum / Double(count)
            #expect(abs(mean.x - Double(color.x)) < 1e-3)
            #expect(abs(mean.y - Double(color.y)) < 1e-3)
            #expect(abs(mean.z - Double(color.z)) < 1e-3)
        }
    }

    @Test("Impulse renders a disc whose diameter matches |c_px| within 1 px")
    func impulseDiscDiameter() {
        let w = 96, h = 96
        let cx = w / 2, cy = h / 2
        var image = RGBImage(width: w, height: h, repeating: .zero)
        image[cx, cy] = SIMD3<Float>(100.0, 100.0, 100.0)
        let psf = SyntheticPSF(size: 32, blades: 0)

        // Test both exact layer centers and between-layer CoC values, front and back defocus
        for coc: Float in [-16.0, -8.0, 8.0, 10.0, 16.0, 20.0] {
            let cocMap = [Float](repeating: coc, count: w * h)
            let out = renderer.render(image: image, cocPx: cocMap, psfProvider: psf, stop: 1.4)

            // For a uniform disc of diameter D = 2R:
            // First radial moment E[r] = (2/3) R => D = 3 * E[r]
            // Second radial moment E[r^2] = R^2 / 2 => D = sqrt(8 * E[r^2])
            var sumI: Double = 0
            var sumR: Double = 0
            var sumR2: Double = 0
            var peakI: Float = 0

            for y in 0..<h {
                for x in 0..<w {
                    let v = out[x, y].x
                    if v > peakI { peakI = v }
                    if v > 1e-5 {
                        let r = hypot(Double(x - cx), Double(y - cy))
                        sumI += Double(v)
                        sumR += Double(v) * r
                        sumR2 += Double(v) * r * r
                    }
                }
            }

            let dMean = 3.0 * (sumR / sumI)
            let dRMS = sqrt(8.0 * (sumR2 / sumI))
            let expected = Double(abs(coc))

            #expect(abs(sumI - 100.0) < 0.5)
            #expect(abs(dMean - expected) < 1.0)
            #expect(abs(dRMS - expected) < 1.0)

            // On exact layer centers, FWHM horizontal span also matches |c_px| within 1 px
            if abs(coc) == 8.0 || abs(coc) == 16.0 {
                let halfMax = peakI * 0.5
                var minX = w, maxX = -1
                for x in 0..<w where out[x, cy].x >= halfMax {
                    minX = min(minX, x)
                    maxX = max(maxX, x)
                }
                let fwhm = Double(maxX - minX + 1)
                #expect(abs(fwhm - expected) <= 1.0)
            }
        }
    }

    @Test("Sharp foreground over blurred background has no dark halo")
    func sharpForegroundOverBlurredBackgroundNoDarkHalo() {
        let w = 96, h = 64
        let bgColor = SIMD3<Float>(0.8, 0.8, 0.8)
        let fgColor = SIMD3<Float>(0.02, 0.02, 0.02) // very dark FG to expose any dark halo

        var image = RGBImage(width: w, height: h, repeating: bgColor)
        var coc = [Float](repeating: 16.0, count: w * h) // blurred BG

        // Sharp FG rectangle on the left half
        let splitX = w / 2
        for y in 0..<h {
            for x in 0..<splitX {
                image[x, y] = fgColor
                coc[y * w + x] = 0.0 // sharp in-focus FG
            }
        }

        let out = renderer.render(
            image: image,
            cocPx: coc,
            psfProvider: SyntheticPSF(size: 32, blades: 0),
            stop: 1.4
        )

        // FG pixels stay crisp and exact
        for y in 4..<(h - 4) {
            #expect(out[splitX - 1, y] == fgColor)
        }

        // BG pixels immediately adjacent to the sharp FG edge must NOT darken below bgColor
        for y in 4..<(h - 4) {
            for x in splitX..<(w - 4) {
                let v = out[x, y].x
                #expect(v >= bgColor.x - 1e-3)
                #expect(v <= bgColor.x + 1e-3)
            }
        }
    }

    @Test("Blurred foreground spills translucently over sharp background")
    func blurredForegroundTranslucentSpill() {
        let w = 96, h = 64
        let fgColor = SIMD3<Float>(1.0, 0.0, 0.0) // red blurred FG
        let bgColor = SIMD3<Float>(0.0, 0.0, 1.0) // blue sharp BG

        var image = RGBImage(width: w, height: h, repeating: bgColor)
        var coc = [Float](repeating: 0.0, count: w * h) // sharp BG

        let splitX = w / 2
        for y in 0..<h {
            for x in 0..<splitX {
                image[x, y] = fgColor
                coc[y * w + x] = -16.0 // blurred FG (radius 8 px)
            }
        }

        let out = renderer.render(
            image: image,
            cocPx: coc,
            psfProvider: SyntheticPSF(size: 32, blades: 0),
            stop: 1.4
        )

        let midY = h / 2

        // Deep inside FG is pure red
        #expect(out[8, midY].x > 0.99 && out[8, midY].z < 0.01)
        // Far outside FG is pure blue
        #expect(out[w - 8, midY].z > 0.99 && out[w - 8, midY].x < 0.01)

        // Spill band just outside FG silhouette (splitX + 1 ..< splitX + 5) is a translucent mix
        var sawMix = false
        for dx in 1...4 {
            let p = out[splitX + dx, midY]
            #expect(p.x > 0.05 && p.x < 0.95)
            #expect(p.z > 0.05 && p.z < 0.95)
            #expect(abs((p.x + p.z) - 1.0) < 0.02)
            sawMix = true
        }
        #expect(sawMix)

        // Red spill decreases monotonically moving away from the FG boundary
        var prevRed = out[splitX, midY].x
        for dx in 1...8 {
            let curRed = out[splitX + dx, midY].x
            #expect(curRed <= prevRed + 1e-4)
            prevRed = curRed
        }
    }

    @Test("Front-to-back ordering: near blurred object is never covered by far blurred object")
    func frontToBackOrdering() {
        let w = 96, h = 96
        let bgColor = SIMD3<Float>(0.0, 0.0, 1.0) // far BG (+20)
        let midColor = SIMD3<Float>(0.0, 1.0, 0.0) // mid blurred object (-8)
        let nearColor = SIMD3<Float>(1.0, 0.0, 0.0) // near blurred object (-16)

        var image = RGBImage(width: w, height: h, repeating: bgColor)
        var coc = [Float](repeating: 20.0, count: w * h)

        // Farther blurred green square covering center [24..<72, 24..<72]
        for y in 24..<72 {
            for x in 24..<72 {
                image[x, y] = midColor
                coc[y * w + x] = -8.0
            }
        }

        // Nearer blurred red square inside center [36..<60, 36..<60]
        for y in 36..<60 {
            for x in 36..<60 {
                image[x, y] = nearColor
                coc[y * w + x] = -16.0
            }
        }

        let out = renderer.render(
            image: image,
            cocPx: coc,
            psfProvider: SyntheticPSF(size: 32, blades: 0),
            stop: 1.4
        )

        // Center of near blurred red object must stay solidly red, not covered by green
        let center = out[48, 48]
        #expect(center.x > 0.95)
        #expect(center.y < 0.05)
        #expect(center.z < 0.05)

        // Outside the red object (inside green, away from red spill) stays green
        let greenSample = out[26, 26]
        #expect(greenSample.y > 0.7)
        #expect(greenSample.x < 0.05)
    }

    @Test("PSFBank radial rotation and off-axis vignetting")
    func psfBankRotationAndVignetting() throws {
        // Build a tiny fixture PSFBank whose PSF has a bright spot shifted radially outward (+x)
        // at off-axis field height h=1.0 (with 0.6x vignetting) and centered (1.0x energy) at h=0.0.
        let size = 16
        let stops: [Float] = [1.4]
        let defocus: [Float] = [-1.0, 0.0, 1.0]
        let fields: [Float] = [0.0, 1.0]
        let extents: [[[Float]]] = [[[0.6, 0.6], [0.01, 0.01], [0.6, 0.6]]]

        func makeSpotPSF(cx: Float, cy: Float, radius: Float, energy: Float) -> [SIMD3<Float>] {
            var weights = [Float](repeating: 0, count: size * size)
            var sum: Float = 0
            for iy in 0..<size {
                let v = ((Float(iy) + 0.5) / Float(size)) * 2.0 - 1.0
                for ix in 0..<size {
                    let u = ((Float(ix) + 0.5) / Float(size)) * 2.0 - 1.0
                    let d = hypot(u - cx, v - cy)
                    if d <= radius {
                        let w = max(0, 1.0 - d / radius)
                        weights[iy * size + ix] = w
                        sum += w
                    }
                }
            }
            let scale = energy / sum
            return weights.map { SIMD3<Float>(repeating: $0 * scale) }
        }

        var allRGB: [SIMD3<Float>] = []
        for _ in defocus {
            // h = 0.0: centered, energy = 1.0
            allRGB.append(contentsOf: makeSpotPSF(cx: 0.0, cy: 0.0, radius: 0.35, energy: 1.0))
            // h = 1.0: shifted radially outward (+x = +0.5), vignetting energy = 0.6
            allRGB.append(contentsOf: makeSpotPSF(cx: 0.5, cy: 0.0, radius: 0.35, energy: 0.6))
        }

        let entry = PSFLensEntry(
            id: "rot-test",
            name: "Rotation Test",
            focalLengthMM: 50.0,
            blades: 6,
            stops: stops,
            defocusMM: defocus,
            fieldHeights: fields,
            extentMM: extents,
            file: "rot-test.psf"
        )
        let manifest = PSFManifest(version: 2, psfSize: size, wavelengthsNM: [550], lenses: [entry])
        let bank = try PSFBank(manifest: manifest, lensFiles: ["rot-test.psf": Float16Codec.encodeRGBA(allRGB)])

        // 1) Flat field vignetting: on-axis ≈ 1.0, corner ≈ 0.6
        let flat = RGBImage(width: 64, height: 64, repeating: SIMD3<Float>(1, 1, 1))
        let coc = [Float](repeating: 8.0, count: 64 * 64)
        let lens = try #require(bank.lens(id: "rot-test"))
        let flatOut = renderer.render(image: flat, cocPx: coc, psfProvider: lens, stop: 1.4)
        #expect(abs(flatOut[32, 32].x - 1.0) < 0.05)
        #expect(abs(flatOut[0, 0].x - 0.6) < 0.05)

        // 2) Radial rotation: impulse on +x axis shifts toward +x; impulse on +y axis shifts toward +y
        let w = 80, h = 80
        var impX = RGBImage(width: w, height: h, repeating: .zero)
        impX[64, 40] = SIMD3<Float>(100, 100, 100)
        let outX = renderer.render(image: impX, cocPx: [Float](repeating: 10.0, count: w * h), psfProvider: lens, stop: 1.4)

        var impY = RGBImage(width: w, height: h, repeating: .zero)
        impY[40, 64] = SIMD3<Float>(100, 100, 100)
        let outY = renderer.render(image: impY, cocPx: [Float](repeating: 10.0, count: w * h), psfProvider: lens, stop: 1.4)

        func centroid(_ img: RGBImage) -> (Double, Double) {
            var sx = 0.0, sy = 0.0, sw = 0.0
            for y in 0..<img.height {
                for x in 0..<img.width {
                    let v = Double(img[x, y].x)
                    sx += Double(x) * v
                    sy += Double(y) * v
                    sw += v
                }
            }
            return (sx / sw, sy / sw)
        }

        let (cxOut, cyOut) = centroid(outX)
        let (yxOut, yyOut) = centroid(outY)
        // Impulse at (64, 40) should shift outward in +x (cxOut > 64.5) and stay near y = 40
        #expect(cxOut > 65.0)
        #expect(abs(cyOut - 40.0) < 0.5)
        // Impulse at (40, 64) should shift outward in +y (yyOut > 65.0) and stay near x = 40
        #expect(yyOut > 65.0)
        #expect(abs(yxOut - 40.0) < 0.5)
    }

    @Test("ReferenceRenderer uses per-field extents (small on-axis vs larger off-axis)")
    func psfBankPerFieldExtents() throws {
        // Build a v2 bank where the PSF texture is the same uniform disc (radius 0.85 in normalized
        // coordinates) at h=0 and h=1, but h=0 has extent 0.6 mm while h=1 has extent 2.4 mm.
        let size = 32
        let stops: [Float] = [1.4]
        let defocus: [Float] = [-1.0, 0.0, 1.0]
        let fields: [Float] = [0.0, 1.0]
        let extents: [[[Float]]] = [
            [
                [0.6, 2.4],
                [0.02, 0.6],
                [0.6, 2.4],
            ]
        ]

        let synth = SyntheticPSF(size: size, blades: 0, paddingFactor: 1.15, oversample: 4)
        let baseDisc = synth.psf(defocusMM: 1.0)
        var allRGB: [SIMD3<Float>] = []
        for _ in defocus {
            for _ in fields {
                allRGB.append(contentsOf: baseDisc.rgb)
            }
        }

        let entry = PSFLensEntry(
            id: "field-ext-test",
            name: "Per-Field Extent Test",
            focalLengthMM: 50.0,
            blades: 6,
            stops: stops,
            defocusMM: defocus,
            fieldHeights: fields,
            extentMM: extents,
            file: "field-ext-test.psf"
        )
        let manifest = PSFManifest(version: 2, psfSize: size, wavelengthsNM: [550], lenses: [entry])
        let bank = try PSFBank(manifest: manifest, lensFiles: ["field-ext-test.psf": Float16Codec.encodeRGBA(allRGB)])
        let lens = try #require(bank.lens(id: "field-ext-test"))

        let w = 96, h = 96
        let coc = [Float](repeating: 4.0, count: w * h)

        // Impulse at center (h ~ 0) vs impulse near corner (h ~ 0.7)
        var impCenter = RGBImage(width: w, height: h, repeating: .zero)
        impCenter[48, 48] = SIMD3<Float>(100, 100, 100)
        let outCenter = renderer.render(image: impCenter, cocPx: coc, psfProvider: lens, stop: 1.4)

        var impOffAxis = RGBImage(width: w, height: h, repeating: .zero)
        impOffAxis[80, 80] = SIMD3<Float>(100, 100, 100)
        let outOffAxis = renderer.render(image: impOffAxis, cocPx: coc, psfProvider: lens, stop: 1.4)

        func rmsRadius(_ img: RGBImage, cx: Int, cy: Int) -> Double {
            var sumI = 0.0, sumR2 = 0.0
            for y in 0..<img.height {
                for x in 0..<img.width {
                    let v = Double(img[x, y].x)
                    if v > 1e-5 {
                        let dx = Double(x - cx)
                        let dy = Double(y - cy)
                        sumI += v
                        sumR2 += v * (dx * dx + dy * dy)
                    }
                }
            }
            return sqrt(sumR2 / sumI)
        }

        let rCenter = rmsRadius(outCenter, cx: 48, cy: 48)
        let rOffAxis = rmsRadius(outOffAxis, cx: 80, cy: 80)
        // Off-axis impulse should have a substantially larger blur radius than the on-axis impulse
        #expect(rOffAxis > rCenter * 2.0)
    }

    @Test("256x192 multi-depth render completes cleanly")
    func render256x192MultiDepth() {
        let w = 256, h = 192
        var image = RGBImage(width: w, height: h, repeating: .zero)
        var depth = DepthMap(width: w, height: h, repeating: 8.0)

        // Multi-depth scene: background gradient at 8 m, midground subject at 2 m, foreground at 1 m
        for y in 0..<h {
            for x in 0..<w {
                let fx = Float(x) / Float(w)
                let fy = Float(y) / Float(h)
                image[x, y] = SIMD3<Float>(0.2 + 0.6 * fx, 0.2 + 0.5 * fy, 0.3)
                if x > 90 && x < 170 && y > 40 && y < 160 {
                    depth[x, y] = 2.0 // in focus
                } else if x < 70 && y > 100 {
                    depth[x, y] = 1.0 // front defocus
                } else {
                    depth[x, y] = 3.0 + 7.0 * (1.0 - fy) // continuous background ramp
                }
            }
        }

        let fPx = LensMath.fPx(fromEquivalent35mm: 24.0, width: w, height: h)
        let start = Date()
        let out = renderer.render(
            image: image,
            depth: depth,
            fPx: fPx,
            psfProvider: SyntheticPSF(size: 32, blades: 6),
            focalLengthMM: 50.0,
            stop: 1.4,
            focusDistanceMeters: 2.0
        )
        let elapsedMs = Date().timeIntervalSince(start) * 1000.0
        print("256x192 SyntheticPSF render: \(String(format: "%.1f", elapsedMs)) ms")
        #expect(out.width == w && out.height == h)
        // Verify in-focus subject center stayed sharp and finite
        let center = out[130, 100]
        #expect(center.x.isFinite && center.y.isFinite && center.z.isFinite)
        #expect(center == image[130, 100])
    }

    @Test("256x192 multi-depth render with field-dependent rotated PSFBank")
    func render256x192PSFBank() throws {
        let w = 256, h = 192
        var image = RGBImage(width: w, height: h, repeating: .zero)
        var depth = DepthMap(width: w, height: h, repeating: 8.0)

        for y in 0..<h {
            for x in 0..<w {
                let fx = Float(x) / Float(w)
                let fy = Float(y) / Float(h)
                image[x, y] = SIMD3<Float>(0.2 + 0.6 * fx, 0.2 + 0.5 * fy, 0.3)
                if x > 90 && x < 170 && y > 40 && y < 160 {
                    depth[x, y] = 2.0
                } else if x < 70 && y > 100 {
                    depth[x, y] = 1.0
                } else {
                    depth[x, y] = 3.0 + 7.0 * (1.0 - fy)
                }
            }
        }

        // Build a 32x32 fixture bank with 4 field heights and 5 defocus bins
        let size = 32
        let stops: [Float] = [1.4]
        let defocus: [Float] = [-1.2, -0.3, 0.0, 0.3, 1.2]
        let fields: [Float] = [0.0, 0.4, 0.75, 1.0]
        let extents: [[[Float]]] = [[
            [0.69, 0.75, 0.82, 0.90],
            [0.1725, 0.22, 0.28, 0.35],
            [0.004, 0.05, 0.15, 0.30],
            [0.1725, 0.22, 0.28, 0.35],
            [0.69, 0.75, 0.82, 0.90],
        ]]
        let synth = SyntheticPSF(size: size, blades: 6)

        var allRGB: [SIMD3<Float>] = []
        allRGB.reserveCapacity(defocus.count * fields.count * size * size)
        for d in defocus {
            let base = synth.psf(defocusMM: d)
            for fh in fields {
                let vig = 1.0 - 0.35 * fh * fh
                allRGB.append(contentsOf: base.rgb.map { $0 * vig })
            }
        }

        let entry = PSFLensEntry(
            id: "bench-50",
            name: "Bench 50mm f/1.4",
            focalLengthMM: 50.0,
            blades: 6,
            stops: stops,
            defocusMM: defocus,
            fieldHeights: fields,
            extentMM: extents,
            file: "bench-50.psf"
        )
        let manifest = PSFManifest(version: 2, psfSize: size, wavelengthsNM: [450, 550, 650], lenses: [entry])
        let bank = try PSFBank(manifest: manifest, lensFiles: ["bench-50.psf": Float16Codec.encodeRGBA(allRGB)])

        let fPx = LensMath.fPx(fromEquivalent35mm: 24.0, width: w, height: h)
        let start = Date()
        let out = try renderer.render(
            image: image,
            depth: depth,
            fPx: fPx,
            bank: bank,
            lensID: "bench-50",
            stop: 1.4,
            focusDistanceMeters: 2.0
        )
        let elapsedMs = Date().timeIntervalSince(start) * 1000.0
        print("256x192 PSFBank (50mm f/1.4 EquivMag) render: \(String(format: "%.1f", elapsedMs)) ms")
        #expect(out.width == w && out.height == h)
        #expect(out[130, 100] == image[130, 100])

        #if !DEBUG
        // Heavy-blur stress case (release mode): Real Dist at zf=1.5m (larger CoC across many layers)
        let heavyStart = Date()
        let heavyOut = try renderer.render(
            image: image,
            depth: depth,
            fPx: fPx,
            bank: bank,
            lensID: "bench-50",
            stop: 1.4,
            focusDistanceMeters: 1.5,
            options: RenderOptions(mapping: .realDistance)
        )
        let heavyMs = Date().timeIntervalSince(heavyStart) * 1000.0
        print("256x192 PSFBank (heavy RealDist) render: \(String(format: "%.1f", heavyMs)) ms")
        #expect(heavyOut.width == w && heavyOut.height == h)
        #expect(heavyMs < 1000.0)
        #endif
    }
}
