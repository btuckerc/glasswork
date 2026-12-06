import Foundation
import Testing
@testable import GlassworkCore

@Suite("PSFBank & SyntheticPSF")
struct PSFBankTests {
    @Test("Float16Codec round-trip covers zero, subnormals, normals, HDR, and specials")
    func float16RoundTrip() {
        let values: [Float] = [0.0, -0.0, 1e-5, 0.001, 0.25, 0.5, 1.0, 3.5, 64.0, 1024.0, -2.5]
        for v in values {
            let bits = Float16Codec.encode(v)
            let decoded = Float16Codec.decode(bits)
            let tol = max(abs(v) * 1e-3, 1e-6)
            #expect(abs(decoded - v) <= tol)
        }
        #expect(Float16Codec.decode(Float16Codec.encode(.infinity)).isInfinite)
        #expect(Float16Codec.decode(Float16Codec.encode(.nan)).isNaN)
    }

    @Test("PSFBank disk round-trip, raw Metal indexing, interpolation midpoint, and extrapolation")
    func psfBankRoundTripAndInterpolation() throws {
        let size = 8
        let stops: [Float] = [1.4, 2.8]
        let defocus: [Float] = [-1.0, 0.0, 1.0, 2.0]
        let fields: [Float] = [0.0, 0.5, 1.0]
        let extents: [[[Float]]] = [
            // stop 0 (f/1.4): distinct per-field extents [h=0, h=0.5, h=1.0]
            [
                [0.55, 0.70, 0.90],
                [0.02, 0.25, 0.60],
                [0.60, 0.75, 0.95],
                [1.20, 1.35, 1.55],
            ],
            // stop 1 (f/2.8)
            [
                [0.45, 0.55, 0.70],
                [0.01, 0.12, 0.30],
                [0.50, 0.60, 0.75],
                [1.00, 1.15, 1.30],
            ],
        ]

        // Build deterministic per-slice constant patterns with distinct RGB values so we can
        // check exact indexing, round-trip, and interpolation algebraically.
        var allRGB: [SIMD3<Float>] = []
        allRGB.reserveCapacity(stops.count * defocus.count * fields.count * size * size)

        func slicePattern(si: Int, di: Int, fi: Int) -> [SIMD3<Float>] {
            let baseR = Float(si + 1) * 0.25 + Float(di) * 0.125
            let baseG = Float(fi + 1) * 0.25
            let baseB = 0.5 + Float(di) * 0.0625
            return (0..<(size * size)).map { idx in
                let scale = Float(idx + 1) / Float(size * size)
                return SIMD3<Float>(baseR * scale, baseG * scale, baseB * scale)
            }
        }

        for si in 0..<stops.count {
            for di in 0..<defocus.count {
                for fi in 0..<fields.count {
                    allRGB.append(contentsOf: slicePattern(si: si, di: di, fi: fi))
                }
            }
        }

        let entry = PSFLensEntry(
            id: "test-50",
            name: "Test 50mm f/1.4",
            focalLengthMM: 50.0,
            blades: 6,
            stops: stops,
            defocusMM: defocus,
            fieldHeights: fields,
            extentMM: extents,
            file: "test-50.psf"
        )
        let manifest = PSFManifest(
            version: 2,
            psfSize: size,
            wavelengthsNM: [450, 550, 650],
            lenses: [entry]
        )

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glasswork-psf-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let manifestData = try JSONEncoder().encode(manifest)
        try manifestData.write(to: tmpDir.appendingPathComponent("manifest.json"))

        let rawBytes = Float16Codec.encodeRGBA(allRGB)
        try rawBytes.write(to: tmpDir.appendingPathComponent("test-50.psf"))

        let bank = try PSFBank(directoryURL: tmpDir)
        let lens = try #require(bank.lens(id: "test-50"))

        // Verify raw layout metadata for Metal upload
        let expectedSlices = stops.count * defocus.count * fields.count
        #expect(lens.sliceCount == expectedSlices)
        #expect(lens.bytesPerRow == size * 4 * 2)
        #expect(lens.bytesPerSlice == size * size * 4 * 2)
        #expect(lens.rawFloat16Bytes.count == expectedSlices * size * size * 4 * 2)
        #expect(lens.sliceIndex(stopIndex: 1, defocusIndex: 2, fieldIndex: 1) == ((1 * 4) + 2) * 3 + 1)
        #expect(lens.sliceByteOffset(stopIndex: 1, defocusIndex: 2, fieldIndex: 1) == lens.sliceIndex(stopIndex: 1, defocusIndex: 2, fieldIndex: 1) * lens.bytesPerSlice)
        #expect(lens.flatExtentsMM.count == expectedSlices)

        // Exact grid-point round-trip including per-field extents and flat GPU layout
        for si in 0..<stops.count {
            for di in 0..<defocus.count {
                for fi in 0..<fields.count {
                    let s = try #require(bank.psf(lens: "test-50", stop: stops[si], defocusMM: defocus[di], fieldHeight: fields[fi]))
                    #expect(s.size == size)
                    #expect(abs(s.extentMM - extents[si][di][fi]) < 1e-6)
                    #expect(abs(lens.extentMM(stopIndex: si, defocusIndex: di, fieldIndex: fi) - extents[si][di][fi]) < 1e-6)
                    #expect(abs(lens.flatExtentsMM[lens.sliceIndex(stopIndex: si, defocusIndex: di, fieldIndex: fi)] - extents[si][di][fi]) < 1e-6)
                    let expected = slicePattern(si: si, di: di, fi: fi)
                    for k in 0..<(size * size) {
                        #expect(abs(s.rgb[k].x - expected[k].x) < 2e-3)
                        #expect(abs(s.rgb[k].y - expected[k].y) < 2e-3)
                        #expect(abs(s.rgb[k].z - expected[k].z) < 2e-3)
                    }
                }
            }
        }

        // Defocus midpoint = exact mean of neighbours (both texels and per-field extent)
        let pLo = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 1.0, fieldHeight: 0.5))
        let pHi = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 2.0, fieldHeight: 0.5))
        let pMid = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 1.5, fieldHeight: 0.5))
        #expect(abs(pMid.extentMM - 0.5 * (pLo.extentMM + pHi.extentMM)) < 1e-6)
        #expect(abs(lens.extentMM(stop: 1.4, defocusMM: 1.5, fieldHeight: 0.5) - pMid.extentMM) < 1e-6)
        let midFieldExtents = lens.fieldExtentsMM(stopIndex: 0, defocusLookup: lens.defocusLookup(for: 1.5))
        #expect(midFieldExtents.count == fields.count)
        for fi in 0..<fields.count {
            let expectedExt = 0.5 * (extents[0][2][fi] + extents[0][3][fi])
            #expect(abs(midFieldExtents[fi] - expectedExt) < 1e-6)
        }
        for k in 0..<(size * size) {
            let mean = (pLo.rgb[k] + pHi.rgb[k]) * 0.5
            #expect(abs(pMid.rgb[k].x - mean.x) < 1e-6)
            #expect(abs(pMid.rgb[k].y - mean.y) < 1e-6)
            #expect(abs(pMid.rgb[k].z - mean.z) < 1e-6)
        }

        // Field height midpoint = exact mean of neighbours (both texels and per-field extent)
        let f0 = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 1.0, fieldHeight: 0.0))
        let f1 = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 1.0, fieldHeight: 0.5))
        let fMid = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 1.0, fieldHeight: 0.25))
        #expect(abs(fMid.extentMM - 0.5 * (f0.extentMM + f1.extentMM)) < 1e-6)
        for k in 0..<(size * size) {
            let mean = (f0.rgb[k] + f1.rgb[k]) * 0.5
            #expect(abs(fMid.rgb[k].x - mean.x) < 1e-6)
            #expect(abs(fMid.rgb[k].y - mean.y) < 1e-6)
            #expect(abs(fMid.rgb[k].z - mean.z) < 1e-6)
        }

        // Bilinear (defocus x field) midpoint extent
        let biMid = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 1.5, fieldHeight: 0.75))
        let expectedBiExt: Float = 0.25 * (extents[0][2][1] + extents[0][2][2] + extents[0][3][1] + extents[0][3][2])
        #expect(abs(biMid.extentMM - expectedBiExt) < 1e-6)

        // Nearest stop selection (2.0 is closer to 1.4 than 2.8; 2.2 is closer to 2.8)
        let sNear14 = try #require(bank.psf(lens: "test-50", stop: 2.0, defocusMM: 1.0, fieldHeight: 0.0))
        let sExact14 = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 1.0, fieldHeight: 0.0))
        #expect(sNear14 == sExact14)
        let sNear28 = try #require(bank.psf(lens: "test-50", stop: 2.2, defocusMM: 1.0, fieldHeight: 0.0))
        let sExact28 = try #require(bank.psf(lens: "test-50", stop: 2.8, defocusMM: 1.0, fieldHeight: 0.0))
        #expect(sNear28 == sExact28)

        // Beyond last positive bin (4.0 mm vs last bin 2.0 mm): reuses end PSF, per-field extent * 2.0
        let endPos = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 2.0, fieldHeight: 1.0))
        let overPos = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: 4.0, fieldHeight: 1.0))
        #expect(overPos.rgb == endPos.rgb)
        #expect(abs(overPos.extentMM - endPos.extentMM * 2.0) < 1e-6)

        // Beyond first negative bin (-2.5 mm vs first bin -1.0 mm): reuses end PSF, per-field extent * 2.5
        let endNeg = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: -1.0, fieldHeight: 0.5))
        let overNeg = try #require(bank.psf(lens: "test-50", stop: 1.4, defocusMM: -2.5, fieldHeight: 0.5))
        #expect(overNeg.rgb == endNeg.rgb)
        #expect(abs(overNeg.extentMM - endNeg.extentMM * 2.5) < 1e-6)
    }

    @Test("SyntheticPSF energy normalization and 6-fold blade symmetry")
    func syntheticPSFNormalizationAndSymmetry() {
        let disc = SyntheticPSF(size: 32, blades: 0)
        let discSample = disc.psf(defocusMM: 1.2)
        #expect(abs(discSample.energyRGB.x - 1.0) < 1e-5)
        #expect(abs(discSample.energyRGB.y - 1.0) < 1e-5)
        #expect(abs(discSample.energyRGB.z - 1.0) < 1e-5)

        let hex = SyntheticPSF(size: 32, blades: 6, bladeCurvature: 0.0)
        let hexSample = hex.psf(defocusMM: 1.2)
        #expect(abs(hexSample.energyRGB.x - 1.0) < 1e-5)

        // Exact analytic 6-fold symmetry: rotating the iris by 60° reproduces the PSF identically.
        let hexRot60 = SyntheticPSF(size: 32, blades: 6, bladeCurvature: 0.0, bladeRotationRadians: Float.pi / 3.0)
        let hexRot60Sample = hexRot60.psf(defocusMM: 1.2)
        var analyticDiffSq: Double = 0
        var analyticNormSq: Double = 0
        for k in 0..<hexSample.rgb.count {
            let d = Double(hexSample.rgb[k].x - hexRot60Sample.rgb[k].x)
            analyticDiffSq += d * d
            analyticNormSq += Double(hexSample.rgb[k].x) * Double(hexSample.rgb[k].x)
        }
        #expect(sqrt(analyticDiffSq / analyticNormSq) < 1e-5)

        // Grid-level rotation test: 60° rotation matches closely (limited only by bilinear edge
        // resampling) and is far closer than a 30° rotation (confirming 6-fold non-circular shape).
        func rotatedRelL2(_ sample: PSFSample, angle: Float) -> Double {
            let cosA = cos(angle)
            let sinA = sin(angle)
            let n = sample.size
            var diffSq: Double = 0
            var normSq: Double = 0
            for iy in 0..<n {
                let v = ((Float(iy) + 0.5) / Float(n)) * 2.0 - 1.0
                for ix in 0..<n {
                    let u = ((Float(ix) + 0.5) / Float(n)) * 2.0 - 1.0
                    let ru = u * cosA - v * sinA
                    let rv = u * sinA + v * cosA
                    let fx = (ru * 0.5 + 0.5) * Float(n) - 0.5
                    let fy = (rv * 0.5 + 0.5) * Float(n) - 0.5

                    let orig = Double(sample[ix, iy].x)
                    let rotated: Double
                    if fx >= 0 && fx <= Float(n - 1) && fy >= 0 && fy <= Float(n - 1) {
                        let x0 = Int(floor(fx))
                        let y0 = Int(floor(fy))
                        let x1 = min(n - 1, x0 + 1)
                        let y1 = min(n - 1, y0 + 1)
                        let tx = Double(fx - Float(x0))
                        let ty = Double(fy - Float(y0))
                        let top = Double(sample[x0, y0].x) * (1 - tx) + Double(sample[x1, y0].x) * tx
                        let bot = Double(sample[x0, y1].x) * (1 - tx) + Double(sample[x1, y1].x) * tx
                        rotated = top * (1 - ty) + bot * ty
                    } else {
                        rotated = 0
                    }
                    let d = orig - rotated
                    diffSq += d * d
                    normSq += orig * orig
                }
            }
            return sqrt(diffSq / normSq)
        }

        let l2At60 = rotatedRelL2(hexSample, angle: Float.pi / 3.0)
        let l2At30 = rotatedRelL2(hexSample, angle: Float.pi / 6.0)
        #expect(l2At60 < 0.08)
        #expect(l2At30 > l2At60 * 2.0)

        // Curved blades also normalize to 1.0 and preserve 6-fold symmetry
        let curved = SyntheticPSF(size: 32, blades: 6, bladeCurvature: 0.4)
        let curvedSample = curved.psf(defocusMM: 1.2)
        #expect(abs(curvedSample.energyRGB.x - 1.0) < 1e-5)
        let curvedRot = SyntheticPSF(size: 32, blades: 6, bladeCurvature: 0.4, bladeRotationRadians: Float.pi / 3.0)
        let curvedRotSample = curvedRot.psf(defocusMM: 1.2)
        var curvedDiffSq: Double = 0
        var curvedNormSq: Double = 0
        for k in 0..<curvedSample.rgb.count {
            let d = Double(curvedSample.rgb[k].x - curvedRotSample.rgb[k].x)
            curvedDiffSq += d * d
            curvedNormSq += Double(curvedSample.rgb[k].x) * Double(curvedSample.rgb[k].x)
        }
        #expect(sqrt(curvedDiffSq / curvedNormSq) < 1e-5)
    }

    @Test("PSFBank validation rejects unsupported version, bad extent shapes, and truncated files")
    func psfBankValidationErrors() {
        let entry = PSFLensEntry(
            id: "bad",
            name: "Bad",
            focalLengthMM: 50,
            blades: 6,
            stops: [1.4],
            defocusMM: [0.0],
            fieldHeights: [0.0],
            extentMM: [[[0.1]]],
            file: "bad.psf"
        )
        let v1Manifest = PSFManifest(version: 1, psfSize: 8, wavelengthsNM: [550], lenses: [entry])
        #expect(throws: PSFBankError.unsupportedVersion(1)) {
            _ = try PSFBank(manifest: v1Manifest, lensFiles: ["bad.psf": Data(count: 8 * 8 * 8)])
        }

        let goodManifest = PSFManifest(version: 2, psfSize: 8, wavelengthsNM: [550], lenses: [entry])
        #expect(throws: PSFBankError.invalidDataSize(lensID: "bad", expectedBytes: 8 * 8 * 8, actualBytes: 16)) {
            _ = try PSFBank(manifest: goodManifest, lensFiles: ["bad.psf": Data(count: 16)])
        }

        let badFieldExtents = PSFLensEntry(
            id: "bad-fields",
            name: "Bad Fields",
            focalLengthMM: 50,
            blades: 6,
            stops: [1.4],
            defocusMM: [0.0],
            fieldHeights: [0.0, 1.0],
            extentMM: [[[0.1]]],
            file: "bad-fields.psf"
        )
        let badFieldManifest = PSFManifest(version: 2, psfSize: 8, wavelengthsNM: [550], lenses: [badFieldExtents])
        #expect(throws: PSFBankError.invalidLensMetadata(lensID: "bad-fields", reason: "extentMM field count must match fieldHeights count")) {
            _ = try PSFBank(manifest: badFieldManifest, lensFiles: ["bad-fields.psf": Data(count: 2 * 8 * 8 * 8)])
        }
    }
}
