import Foundation
import Testing
@testable import GlassworkCore

@Suite("ColorProfile")
struct ColorProfileTests {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // GlassworkCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // GlassworkKit
            .deletingLastPathComponent() // Packages
            .deletingLastPathComponent() // repo root
    }

    private static var resourcesColorDir: URL {
        repoRoot.appendingPathComponent("Resources/Color", isDirectory: true)
    }

    private func loadProfile(_ id: String) throws -> ColorProfile {
        try ColorProfile.load(from: Self.resourcesColorDir.appendingPathComponent("\(id).json"))
    }

    @Test("OklabP3 matrix rows sum to 1 and round-trip linear Display P3 accurately")
    func oklabP3MatrixAndRoundTrip() {
        let sum0 = OklabP3.p3ToLMSRow0.x + OklabP3.p3ToLMSRow0.y + OklabP3.p3ToLMSRow0.z
        let sum1 = OklabP3.p3ToLMSRow1.x + OklabP3.p3ToLMSRow1.y + OklabP3.p3ToLMSRow1.z
        let sum2 = OklabP3.p3ToLMSRow2.x + OklabP3.p3ToLMSRow2.y + OklabP3.p3ToLMSRow2.z
        #expect(abs(sum0 - 1.0) < 1e-6)
        #expect(abs(sum1 - 1.0) < 1e-6)
        #expect(abs(sum2 - 1.0) < 1e-6)

        let samples: [SIMD3<Float>] = [
            SIMD3<Float>(0.0, 0.0, 0.0),
            SIMD3<Float>(1.0, 1.0, 1.0),
            SIMD3<Float>(0.18, 0.18, 0.18),
            SIMD3<Float>(0.9, 0.1, 0.05),
            SIMD3<Float>(0.05, 0.85, 0.12),
            SIMD3<Float>(0.08, 0.15, 0.92),
            SIMD3<Float>(0.65, 0.42, 0.28),
        ]
        for rgb in samples {
            let lab = OklabP3.p3ToOklab(rgb)
            let back = OklabP3.oklabToP3(lab)
            #expect(abs(back.x - rgb.x) < 1e-5)
            #expect(abs(back.y - rgb.y) < 1e-5)
            #expect(abs(back.z - rgb.z) < 1e-5)
        }
    }

    @Test("Neutrals stay neutral across dynamic range for all profiles")
    func neutralsStayNeutral() throws {
        let profiles = try [
            loadProfile("leica-standard"),
            loadProfile("leica-mono"),
            loadProfile("native"),
        ]
        let levels: [Float] = [0.0, 1e-4, 0.005, 0.02, 0.08, 0.18, 0.5, 1.0, 2.5, 10.0]

        for profile in profiles {
            for rendered in [false, true] {
                for v in levels {
                    let out = profile.apply(SIMD3<Float>(v, v, v), renderedInput: rendered)
                    let maxDiff = max(abs(out.x - out.y), abs(out.y - out.z), abs(out.x - out.z))
                    #expect(maxDiff < 1e-6, "Profile \(profile.id) (rendered=\(rendered)) drifted neutral \(v) by \(maxDiff)")
                }
            }
        }
    }

    @Test("Tone curve is monotonically non-decreasing across full range")
    func monotonicTone() throws {
        for id in ["leica-standard", "leica-mono"] {
            let profile = try loadProfile(id)
            var prev: Float = -1.0
            for i in 0...500 {
                let x: Float = i == 0 ? 0.0 : pow(2.0, -14.0 + Float(i) * (20.0 / 500.0))
                let out = profile.apply(SIMD3<Float>(x, x, x), renderedInput: false)
                #expect(out.x >= prev - 1e-6, "\(id) non-monotone at x=\(x): \(out.x) < \(prev)")
                prev = out.x
            }
            // Also verify ToneCurve.evaluate directly including x <= 0
            if let tone = profile.tone {
                #expect(tone.evaluate(-1.0) == 0.0)
                #expect(tone.evaluate(0.0) == 0.0)
                #expect(tone.evaluate(1e6) == tone.y.last)
            }
        }
    }

    @Test("Non-native profiles clamp raw outputs to [0, 1] and keep rendered inputs finite and >= 0")
    func outputInUnitRange() throws {
        let profiles = try [loadProfile("leica-standard"), loadProfile("leica-mono")]
        let inputs: [SIMD3<Float>] = [
            SIMD3<Float>(-0.5, -0.1, 0.0),
            SIMD3<Float>(0.0, 0.0, 0.0),
            SIMD3<Float>(1.0, 0.0, 0.0),
            SIMD3<Float>(0.0, 1.0, 0.0),
            SIMD3<Float>(0.0, 0.0, 1.0),
            SIMD3<Float>(50.0, 0.1, 0.0),
            SIMD3<Float>(0.0, 25.0, 100.0),
            SIMD3<Float>(10.0, 10.0, 10.0),
            SIMD3<Float>(0.85, 0.02, 0.92),
        ]

        for profile in profiles {
            for rgb in inputs {
                let rawOut = profile.apply(rgb, renderedInput: false)
                #expect(rawOut.x.isFinite && rawOut.y.isFinite && rawOut.z.isFinite)
                #expect(rawOut.x >= 0.0 && rawOut.x <= 1.0)
                #expect(rawOut.y >= 0.0 && rawOut.y <= 1.0)
                #expect(rawOut.z >= 0.0 && rawOut.z <= 1.0)

                let renderedOut = profile.apply(rgb, renderedInput: true)
                #expect(renderedOut.x.isFinite && renderedOut.y.isFinite && renderedOut.z.isFinite)
                #expect(renderedOut.x >= 0.0 && renderedOut.y >= 0.0 && renderedOut.z >= 0.0)
            }
        }
    }

    @Test("Rendered HDR highlights > 1 stay distinct, ordered, and ratio-preserving")
    func renderedHDRHighlightsPreserved() throws {
        let profiles = try [
            loadProfile("leica-standard"),
            loadProfile("leica-mono"),
            loadProfile("native"),
        ]
        let lowHighlight = SIMD3<Float>(1.15, 1.15, 1.15)
        let highHighlight = SIMD3<Float>(1.6, 1.6, 1.6)

        for profile in profiles {
            let outLow = profile.apply(lowHighlight, renderedInput: true)
            let outHigh = profile.apply(highHighlight, renderedInput: true)
            #expect(abs(outLow.x - 1.15) < 1e-5 && abs(outLow.y - 1.15) < 1e-5 && abs(outLow.z - 1.15) < 1e-5)
            #expect(abs(outHigh.x - 1.6) < 1e-5 && abs(outHigh.y - 1.6) < 1e-5 && abs(outHigh.z - 1.6) < 1e-5)
            #expect(outLow.x > 1.0 && outHigh.x > outLow.x)
        }

        // Chromatic HDR highlights above 1 keep exact channel ratios under scaling
        let std = try loadProfile("leica-standard")
        let baseHDR = SIMD3<Float>(1.4, 0.9, 0.35)
        let out1 = std.apply(baseHDR, renderedInput: true)
        let out2 = std.apply(baseHDR * 2.0, renderedInput: true)
        #expect(abs(out2.x - out1.x * 2.0) < 1e-4)
        #expect(abs(out2.y - out1.y * 2.0) < 1e-4)
        #expect(abs(out2.z - out1.z * 2.0) < 1e-4)
        #expect(max(out1.x, max(out1.y, out1.z)) > 1.0)
    }

    @Test("Native profile is exact identity (including minimal kind-only JSON)")
    func nativeIsIdentity() throws {
        let fromDisk = try loadProfile("native")
        let minimalJSON = Data(#"{"kind":"native"}"#.utf8)
        let fromMinimal = try ColorProfile.decode(from: minimalJSON)

        let inputs: [SIMD3<Float>] = [
            SIMD3<Float>(-0.25, 0.0, 0.5),
            SIMD3<Float>(0.18, 0.42, 0.77),
            SIMD3<Float>(2.5, 8.0, 15.0),
        ]
        for profile in [fromDisk, fromMinimal] {
            #expect(profile.kind == .native)
            for rendered in [false, true] {
                for rgb in inputs {
                    let out = profile.apply(rgb, renderedInput: rendered)
                    #expect(out == rgb)
                }
            }
        }
    }

    @Test("Mono profile outputs grey for arbitrary saturated colours")
    func monoOutputIsGrey() throws {
        let mono = try loadProfile("leica-mono")
        #expect(mono.kind == .parametric)
        #expect(mono.mono != nil)

        let colors: [SIMD3<Float>] = [
            SIMD3<Float>(0.9, 0.1, 0.05),
            SIMD3<Float>(0.05, 0.85, 0.10),
            SIMD3<Float>(0.02, 0.15, 0.95),
            SIMD3<Float>(2.4, 0.5, 0.1),
            SIMD3<Float>(-0.1, 0.4, 0.8),
        ]
        for rendered in [false, true] {
            for c in colors {
                let out = mono.apply(c, renderedInput: rendered)
                #expect(out.x == out.y && out.y == out.z)
            }
        }
        // Check red > blue luminance ordering given (0.30, 0.59, 0.11) weights
        let redOut = mono.apply(SIMD3<Float>(0.5, 0.0, 0.0), renderedInput: false).x
        let greenOut = mono.apply(SIMD3<Float>(0.0, 0.5, 0.0), renderedInput: false).x
        let blueOut = mono.apply(SIMD3<Float>(0.0, 0.0, 0.5), renderedInput: false).x
        #expect(greenOut > redOut && redOut > blueOut)
    }

    @Test("Python and Swift agree on fixed sample colours across profiles and modes")
    func pythonSwiftParity() throws {
        struct FixtureCase: Decodable {
            let profileId: String
            let renderedInput: Bool
            let outputs: [[Float]]
        }
        struct FixtureFile: Decodable {
            let samples: [[Float]]
            let luminanceVariantProfile: ColorProfile
            let cases: [FixtureCase]
        }

        let fixtureURL = try #require(
            Bundle.module.url(
                forResource: "color_profile_samples",
                withExtension: "json",
                subdirectory: "Fixtures"
            )
        )
        let fixture = try JSONDecoder().decode(FixtureFile.self, from: Data(contentsOf: fixtureURL))
        let profiles: [String: ColorProfile] = [
            "leica-standard": try loadProfile("leica-standard"),
            "leica-mono": try loadProfile("leica-mono"),
            "native": try loadProfile("native"),
            "luminance-variant": fixture.luminanceVariantProfile,
        ]

        var maxErr: Float = 0.0
        for testCase in fixture.cases {
            let profile = try #require(profiles[testCase.profileId])
            #expect(testCase.outputs.count == fixture.samples.count)
            for (idx, sample) in fixture.samples.enumerated() {
                let rgb = SIMD3<Float>(sample[0], sample[1], sample[2])
                let expected = testCase.outputs[idx]
                let got = profile.apply(rgb, renderedInput: testCase.renderedInput)
                let err = max(
                    abs(got.x - expected[0]),
                    abs(got.y - expected[1]),
                    abs(got.z - expected[2])
                )
                maxErr = max(maxErr, err)
                #expect(
                    err < 1e-4,
                    "Parity mismatch for \(testCase.profileId) rendered=\(testCase.renderedInput) sample[\(idx)]: got=\(got) expected=\(expected)"
                )
            }
        }
        #expect(maxErr < 1e-4)
    }

    @Test("Validation rejects unsupported version and malformed curves/tables")
    func validationRejectsMalformedProfiles() {
        #expect(throws: ColorProfileError.self) {
            _ = try ColorProfile.decode(from: Data(#"{"version":2,"kind":"native"}"#.utf8))
        }
        #expect(throws: ColorProfileError.self) {
            _ = try ColorProfile.ToneCurve(mode: .perChannel, log2X: [0.0, 0.0], y: [0.0, 1.0])
        }
        #expect(throws: ColorProfileError.self) {
            _ = try ColorProfile.ToneCurve(mode: .perChannel, log2X: [-1.0, 0.0, 1.0], y: [0.0, 0.8, 0.5])
        }
        #expect(throws: ColorProfileError.self) {
            _ = try ColorProfile.ChromaMap(
                hueNodes: 2,
                lightnessBands: [0.5],
                gain: [[1.0, 1.0]], // expected 2 bands
                hueShiftDeg: [[0.0, 0.0], [0.0, 0.0]]
            )
        }
        #expect(throws: ColorProfileError.self) {
            _ = try ColorProfile.MonoMix(weights: [0.5, 0.5])
        }
    }
}
