import Foundation
import Testing
@testable import GlassworkCore

@Suite("LensMath")
struct LensMathTests {
    @Test("Hand-computed CoC for 50mm f/1.4 at zf=2m in Real Distance mode")
    func cocRealDistance50mmF14() {
        // Real Dist: c = (f/N) * (z - zf)/z * f/(zf*1000 - f)
        // f = 50, N = 1.4, zf = 2 m -> c_inf = (50/1.4) * (50/1950) = 250/273 = 0.91575091575 mm
        let cInfExpected: Float = 250.0 / 273.0
        let c1 = LensMath.signedCoCMM(
            depthMeters: 1.0,
            focusDistanceMeters: 2.0,
            focalLengthMM: 50.0,
            fNumber: 1.4,
            mapping: .realDistance
        )
        let c4 = LensMath.signedCoCMM(
            depthMeters: 4.0,
            focusDistanceMeters: 2.0,
            focalLengthMM: 50.0,
            fNumber: 1.4,
            mapping: .realDistance
        )
        let cInf = LensMath.signedCoCMM(
            depthMeters: .infinity,
            focusDistanceMeters: 2.0,
            focalLengthMM: 50.0,
            fNumber: 1.4,
            mapping: .realDistance
        )

        #expect(abs(c1 - (-cInfExpected)) < 1e-5)
        #expect(abs(c4 - (0.5 * cInfExpected)) < 1e-5)
        #expect(abs(cInf - cInfExpected) < 1e-5)
    }

    @Test("Hand-computed CoC for 50mm f/1.4 at zf=2m in Equiv. Mag mode (fSrcEq=24mm)")
    func cocEquivMag50mmF14() {
        // k = 50/24 = 25/12, zf' = 25/6 m = 4166.6667 mm
        // c_inf = (50/1.4) * (50 / (4166.6667 - 50)) = 750/1729 = 0.43377675 mm
        // z = 1 m: z' = 1 + (13/12)*2 = 19/6 -> (1-2)/(19/6) = -6/19 -> c = -4500/32851 = -0.13698213 mm
        // z = 4 m: z' = 4 + 13/6 = 37/6 -> (4-2)/(37/6) = 12/37 -> c = 9000/63973 = +0.14068435 mm
        let c1Expected: Float = -4500.0 / 32851.0
        let c4Expected: Float = 9000.0 / 63973.0
        let cInfExpected: Float = 750.0 / 1729.0

        let c1 = LensMath.signedCoCMM(
            depthMeters: 1.0,
            focusDistanceMeters: 2.0,
            focalLengthMM: 50.0,
            fNumber: 1.4,
            mapping: .equivalentMagnification,
            sourceEquivalentFocalLengthMM: 24.0
        )
        let c4 = LensMath.signedCoCMM(
            depthMeters: 4.0,
            focusDistanceMeters: 2.0,
            focalLengthMM: 50.0,
            fNumber: 1.4,
            mapping: .equivalentMagnification,
            sourceEquivalentFocalLengthMM: 24.0
        )
        let cInf = LensMath.signedCoCMM(
            depthMeters: .infinity,
            focusDistanceMeters: 2.0,
            focalLengthMM: 50.0,
            fNumber: 1.4,
            mapping: .equivalentMagnification,
            sourceEquivalentFocalLengthMM: 24.0
        )

        #expect(abs(c1 - c1Expected) < 1e-5)
        #expect(abs(c4 - c4Expected) < 1e-5)
        #expect(abs(cInf - cInfExpected) < 1e-5)
    }

    @Test("Sign convention and focus plane zero")
    func signConvention() {
        for mapping in DistanceMapping.allCases {
            let near = LensMath.signedCoCMM(
                depthMeters: 1.0, focusDistanceMeters: 2.0, focalLengthMM: 85.0,
                fNumber: 1.4, mapping: mapping, sourceEquivalentFocalLengthMM: 24.0
            )
            let focus = LensMath.signedCoCMM(
                depthMeters: 2.0, focusDistanceMeters: 2.0, focalLengthMM: 85.0,
                fNumber: 1.4, mapping: mapping, sourceEquivalentFocalLengthMM: 24.0
            )
            let far = LensMath.signedCoCMM(
                depthMeters: 5.0, focusDistanceMeters: 2.0, focalLengthMM: 85.0,
                fNumber: 1.4, mapping: mapping, sourceEquivalentFocalLengthMM: 24.0
            )
            let inf = LensMath.signedCoCMM(
                depthMeters: .infinity, focusDistanceMeters: 2.0, focalLengthMM: 85.0,
                fNumber: 1.4, mapping: mapping, sourceEquivalentFocalLengthMM: 24.0
            )
            #expect(near < 0)
            #expect(focus == 0)
            #expect(far > 0)
            #expect(inf > far)
        }
    }

    @Test("Equiv. Mag falls back to Real Dist when k <= 1")
    func kLessThanOrEqualToOneFallback() {
        for fSrcEq: Float in [50.0, 70.0, 100.0] {
            for z: Float in [0.8, 1.5, 2.0, 6.0, .infinity] {
                let real = LensMath.signedCoCMM(
                    depthMeters: z, focusDistanceMeters: 2.0, focalLengthMM: 50.0,
                    fNumber: 2.0, mapping: .realDistance
                )
                let eq = LensMath.signedCoCMM(
                    depthMeters: z, focusDistanceMeters: 2.0, focalLengthMM: 50.0,
                    fNumber: 2.0, mapping: .equivalentMagnification,
                    sourceEquivalentFocalLengthMM: fSrcEq
                )
                #expect(eq == real)
            }
        }
    }

    @Test("pxPerMM, fPx, orientation invariance, and sourceEquivalentFocalLength round-trip")
    func focalLengthAndSensorScale() {
        // 4032x3024 has diagonal hypot(4032, 3024) = 5040 px exactly.
        // Per docs/architecture.md: fPx = 24 * 5040 / 43.2666 = 2795.6899... px.
        let pxPerMM = LensMath.pxPerMM(width: 4032, height: 3024)
        #expect(abs(pxPerMM - (5040.0 / 43.2666)) < 1e-3)

        let fPxLandscape = LensMath.fPx(fromEquivalent35mm: 24.0, width: 4032, height: 3024)
        let fPxPortrait = LensMath.fPx(fromEquivalent35mm: 24.0, width: 3024, height: 4032)
        let fPxDefault = LensMath.fPx(fromEquivalent35mm: nil, width: 4032, height: 3024)

        let expected4032: Float = 24.0 * 5040.0 / 43.2666
        #expect(abs(fPxLandscape - expected4032) < 1e-2)
        #expect(fPxLandscape == fPxPortrait)
        #expect(fPxDefault == fPxLandscape)

        // Check 896x672 (diagonal = 1120 -> 24mm eq ≈ 621.26 px)
        let fPx896 = LensMath.fPx(fromEquivalent35mm: 24.0, width: 896, height: 672)
        #expect(abs(fPx896 - 621.2644) < 0.1)

        // Round-trip fPx -> sourceEquivalentFocalLength
        let recovered = LensMath.sourceEquivalentFocalLength(fPx: fPxLandscape, width: 4032, height: 3024)
        #expect(abs(recovered - 24.0) < 1e-4)
    }

    @Test("Inverse depth to metric depth conversion handles sky (0)")
    func inverseDepthConversion() {
        let z = LensMath.depthMeters(fromInverseDepth: 0.25, fPxModel: 621.0, modelWidth: 896)
        let expected: Float = 621.0 / (896.0 * 0.25)
        #expect(abs(z - expected) < 1e-5)

        #expect(LensMath.depthMeters(fromInverseDepth: 0.0, fPxModel: 621.0, modelWidth: 896).isInfinite)
        #expect(LensMath.depthMeters(fromInverseDepth: -0.1, fPxModel: 621.0, modelWidth: 896).isInfinite)
    }
}
