import Foundation

/// Errors thrown when loading or validating a `ColorProfile` JSON file.
public enum ColorProfileError: Error, Sendable, Equatable, CustomStringConvertible {
    case unsupportedVersion(Int)
    case invalidToneCurve(String)
    case invalidChromaMap(String)
    case invalidMonoWeights(Int)

    public var description: String {
        switch self {
        case .unsupportedVersion(let version):
            return "Unsupported ColorProfile version \(version); expected 1"
        case .invalidToneCurve(let reason):
            return "Invalid ColorProfile tone curve: \(reason)"
        case .invalidChromaMap(let reason):
            return "Invalid ColorProfile chroma map: \(reason)"
        case .invalidMonoWeights(let count):
            return "Invalid ColorProfile mono weights count \(count); expected 3"
        }
    }
}

/// Display P3 <-> Oklab colour conversions derived from Björn Ottosson's published sRGB matrices.
///
/// Derivation of `p3ToLMS`:
/// - Björn Ottosson's published linear sRGB -> LMS matrix (`SRGB_TO_LMS`) has unit row sums
///   `[1, 1, 1]`, guaranteeing that D65 neutrals `(v, v, v)` map to `LMS = (v, v, v)` and
///   `Oklab a = b = 0`.
/// - Both sRGB (IEC 61966-2-1: R=(0.64, 0.33), G=(0.30, 0.60), B=(0.15, 0.06)) and Display P3
///   (SMPTE RP 431-2: R=(0.68, 0.32), G=(0.265, 0.69), B=(0.15, 0.06)) share the CIE D65 white
///   point `(0.3127, 0.3290)`.
/// - The exact linear basis change `P3_TO_SRGB = inv(SRGB_TO_XYZ) * P3_TO_XYZ` is:
///       [ 1.2249401763, -0.2249401763,  0.0000000000]
///       [-0.0420569547,  1.0420569547,  0.0000000000]
///       [-0.0196375546, -0.0786360456,  1.0982736001]
/// - Composing `P3_TO_LMS = SRGB_TO_LMS * P3_TO_SRGB` yields:
///       [ 0.4813798544,  0.4621183697,  0.0565017758]
///       [ 0.2288319449,  0.6532168128,  0.1179512422]
///       [ 0.0839457557,  0.2241652689,  0.6918889754]
///   whose rows sum to `1.0000000000` (exact neutral preservation) and whose exact inverse is:
///       [ 3.1277689867, -2.2571357955,  0.1293668086]
///       [-1.0910090474,  2.4133317583, -0.3223227107]
///       [-0.0260108132, -0.5080413257,  1.5340521389]
public enum OklabP3: Sendable {
    /// Display P3 (D65) luminance weights (row 1 of `P3_TO_XYZ`).
    public static let luminanceWeights = SIMD3<Float>(0.22897456, 0.69173852, 0.07928691)

    // Rows of P3_TO_LMS = SRGB_TO_LMS * P3_TO_SRGB
    public static let p3ToLMSRow0 = SIMD3<Float>(0.4813798544, 0.4621183697, 0.0565017758)
    public static let p3ToLMSRow1 = SIMD3<Float>(0.2288319449, 0.6532168128, 0.1179512422)
    public static let p3ToLMSRow2 = SIMD3<Float>(0.0839457557, 0.2241652689, 0.6918889754)

    // Rows of LMS_TO_P3 = inv(P3_TO_LMS)
    public static let lmsToP3Row0 = SIMD3<Float>(3.1277689867, -2.2571357955, 0.1293668086)
    public static let lmsToP3Row1 = SIMD3<Float>(-1.0910090474, 2.4133317583, -0.3223227107)
    public static let lmsToP3Row2 = SIMD3<Float>(-0.0260108132, -0.5080413257, 1.5340521389)

    // Björn Ottosson's published LMS' -> Oklab matrix
    private static let lmsToLabRow0 = SIMD3<Float>(0.2104542553, 0.7936177850, -0.0040720468)
    private static let lmsToLabRow1 = SIMD3<Float>(1.9779984951, -2.4285922050, 0.4505937099)
    private static let lmsToLabRow2 = SIMD3<Float>(0.0259040371, 0.7827717662, -0.8086757660)

    // Björn Ottosson's published Oklab -> LMS' matrix
    private static let labToLMSRow0 = SIMD3<Float>(1.0, 0.3963377774, 0.2158037573)
    private static let labToLMSRow1 = SIMD3<Float>(1.0, -0.1055613458, -0.0638541728)
    private static let labToLMSRow2 = SIMD3<Float>(1.0, -0.0894841775, -1.2914855480)

    @inline(__always)
    private static func dot(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
        a.x * b.x + a.y * b.y + a.z * b.z
    }

    /// Display P3 linear luminance `Y = dot(luminanceWeights, rgb)`.
    @inline(__always)
    public static func luminance(_ rgb: SIMD3<Float>) -> Float {
        dot(luminanceWeights, rgb)
    }

    /// Converts linear Display P3 RGB to Oklab `(L, a, b)`.
    @inline(__always)
    public static func p3ToOklab(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let l = cbrt(dot(p3ToLMSRow0, rgb))
        let m = cbrt(dot(p3ToLMSRow1, rgb))
        let s = cbrt(dot(p3ToLMSRow2, rgb))
        let lms = SIMD3<Float>(l, m, s)
        return SIMD3<Float>(
            dot(lmsToLabRow0, lms),
            dot(lmsToLabRow1, lms),
            dot(lmsToLabRow2, lms)
        )
    }

    /// Converts Oklab `(L, a, b)` to linear Display P3 RGB.
    @inline(__always)
    public static func oklabToP3(_ lab: SIMD3<Float>) -> SIMD3<Float> {
        let lc = dot(labToLMSRow0, lab)
        let mc = dot(labToLMSRow1, lab)
        let sc = dot(labToLMSRow2, lab)
        let lms = SIMD3<Float>(lc * lc * lc, mc * mc * mc, sc * sc * sc)
        return SIMD3<Float>(
            dot(lmsToP3Row0, lms),
            dot(lmsToP3Row1, lms),
            dot(lmsToP3Row2, lms)
        )
    }
}

/// Camera-rendering colour profile (tone curve + Oklab hue/chroma map + optional monochrome mix)
/// per the "Colour profiles" contract in `docs/architecture.md`.
public struct ColorProfile: Codable, Sendable, Equatable, Identifiable {
    /// Chroma map strength applied to already-rendered inputs (HEIC/JPEG decoded with `expandToHDR`).
    public static let renderedInputChromaStrength: Float = 0.6

    private static let neutralChromaEps: Float = 1e-6

    public enum Kind: String, Codable, Sendable, Equatable {
        case fitted
        case parametric
        case native
    }

    public struct ToneCurve: Codable, Sendable, Equatable {
        public enum Mode: String, Codable, Sendable, Equatable {
            case perChannel
            case luminance
        }

        public let mode: Mode
        public let log2X: [Float]
        public let y: [Float]
        /// Precomputed Fritsch–Carlson monotone cubic Hermite tangents at each knot.
        public let tangents: [Float]

        enum CodingKeys: String, CodingKey {
            case mode
            case log2X
            case y
        }

        public init(mode: Mode, log2X: [Float], y: [Float]) throws {
            guard log2X.count >= 2, log2X.count == y.count else {
                throw ColorProfileError.invalidToneCurve("need >= 2 matching log2X and y knots")
            }
            for i in 0..<(log2X.count - 1) {
                guard log2X[i + 1] > log2X[i] else {
                    throw ColorProfileError.invalidToneCurve("log2X must be strictly increasing")
                }
                guard y[i + 1] >= y[i] - 1e-6 else {
                    throw ColorProfileError.invalidToneCurve("y must be monotonically non-decreasing")
                }
            }
            self.mode = mode
            self.log2X = log2X
            self.y = y
            self.tangents = Self.computeFritschCarlsonTangents(x: log2X, y: y)
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let mode = try container.decode(Mode.self, forKey: .mode)
            let log2X = try container.decode([Float].self, forKey: .log2X)
            let y = try container.decode([Float].self, forKey: .y)
            try self.init(mode: mode, log2X: log2X, y: y)
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(mode, forKey: .mode)
            try container.encode(log2X, forKey: .log2X)
            try container.encode(y, forKey: .y)
        }

        /// Evaluates the monotone cubic tone curve for linear input `x`; `x <= 0 -> 0`, clamped at both ends.
        public func evaluate(_ x: Float) -> Float {
            guard x > 0.0, x.isFinite else {
                return x.isInfinite && x > 0.0 ? (y.last ?? 1.0) : 0.0
            }
            let u = log2(x)
            let n = log2X.count
            if u <= log2X[0] {
                return y[0]
            }
            if u >= log2X[n - 1] {
                return y[n - 1]
            }

            // Binary search for interval [log2X[lo], log2X[lo + 1]] containing u
            var lo = 0
            var hi = n - 1
            while hi - lo > 1 {
                let mid = (lo + hi) >> 1
                if log2X[mid] <= u {
                    lo = mid
                } else {
                    hi = mid
                }
            }

            let h = log2X[lo + 1] - log2X[lo]
            let t = (u - log2X[lo]) / h
            let t2 = t * t
            let t3 = t2 * t
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            let h10 = t3 - 2.0 * t2 + t
            let h01 = -2.0 * t3 + 3.0 * t2
            let h11 = t3 - t2
            return h00 * y[lo] + h10 * h * tangents[lo] + h01 * y[lo + 1] + h11 * h * tangents[lo + 1]
        }

        /// Fritsch–Carlson (1980) monotone cubic Hermite tangents.
        private static func computeFritschCarlsonTangents(x: [Float], y: [Float]) -> [Float] {
            let n = x.count
            var h = [Double](repeating: 0.0, count: n - 1)
            var d = [Double](repeating: 0.0, count: n - 1)
            for i in 0..<(n - 1) {
                h[i] = Double(x[i + 1]) - Double(x[i])
                d[i] = (Double(y[i + 1]) - Double(y[i])) / h[i]
            }
            var m = [Double](repeating: 0.0, count: n)
            m[0] = d[0]
            m[n - 1] = d[n - 2]
            if n > 2 {
                for i in 1..<(n - 1) {
                    if d[i - 1] * d[i] > 0.0 {
                        m[i] = 0.5 * (d[i - 1] + d[i])
                    } else {
                        m[i] = 0.0
                    }
                }
            }
            for i in 0..<(n - 1) {
                if d[i] == 0.0 {
                    m[i] = 0.0
                    m[i + 1] = 0.0
                } else {
                    let alpha = m[i] / d[i]
                    let beta = m[i + 1] / d[i]
                    let s = alpha * alpha + beta * beta
                    if s > 9.0 {
                        let tau = 3.0 / sqrt(s)
                        m[i] = tau * alpha * d[i]
                        m[i + 1] = tau * beta * d[i]
                    }
                }
            }
            return m.map { Float($0) }
        }
    }

    public struct ChromaMap: Codable, Sendable, Equatable {
        public let hueNodes: Int
        public let lightnessBands: [Float]
        /// Chroma multiplier indexed `[band][hueNode]`.
        public let gain: [[Float]]
        /// Hue shift in degrees indexed `[band][hueNode]`.
        public let hueShiftDeg: [[Float]]
        /// Derived band centres partitioning `[0, 1]` at `lightnessBands`.
        public let bandCenters: [Float]

        enum CodingKeys: String, CodingKey {
            case hueNodes
            case lightnessBands
            case gain
            case hueShiftDeg
        }

        public init(
            hueNodes: Int,
            lightnessBands: [Float],
            gain: [[Float]],
            hueShiftDeg: [[Float]]
        ) throws {
            let expectedBands = lightnessBands.count + 1
            guard hueNodes >= 1 else {
                throw ColorProfileError.invalidChromaMap("hueNodes must be >= 1")
            }
            guard gain.count == expectedBands, hueShiftDeg.count == expectedBands else {
                throw ColorProfileError.invalidChromaMap(
                    "expected \(expectedBands) lightness bands, got gain=\(gain.count) hueShiftDeg=\(hueShiftDeg.count)"
                )
            }
            for row in gain where row.count != hueNodes {
                throw ColorProfileError.invalidChromaMap("gain row count \(row.count) != hueNodes \(hueNodes)")
            }
            for row in hueShiftDeg where row.count != hueNodes {
                throw ColorProfileError.invalidChromaMap("hueShiftDeg row count \(row.count) != hueNodes \(hueNodes)")
            }
            var edges: [Float] = [0.0]
            edges.append(contentsOf: lightnessBands)
            edges.append(1.0)
            for i in 0..<(edges.count - 1) {
                guard edges[i + 1] > edges[i] else {
                    throw ColorProfileError.invalidChromaMap("lightnessBands must be strictly increasing inside (0, 1)")
                }
            }
            var centers = [Float]()
            centers.reserveCapacity(expectedBands)
            for i in 0..<expectedBands {
                centers.append(0.5 * (edges[i] + edges[i + 1]))
            }
            self.hueNodes = hueNodes
            self.lightnessBands = lightnessBands
            self.gain = gain
            self.hueShiftDeg = hueShiftDeg
            self.bandCenters = centers
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let hueNodes = try container.decode(Int.self, forKey: .hueNodes)
            let lightnessBands = try container.decode([Float].self, forKey: .lightnessBands)
            let gain = try container.decode([[Float]].self, forKey: .gain)
            let hueShiftDeg = try container.decode([[Float]].self, forKey: .hueShiftDeg)
            try self.init(
                hueNodes: hueNodes,
                lightnessBands: lightnessBands,
                gain: gain,
                hueShiftDeg: hueShiftDeg
            )
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(hueNodes, forKey: .hueNodes)
            try container.encode(lightnessBands, forKey: .lightnessBands)
            try container.encode(gain, forKey: .gain)
            try container.encode(hueShiftDeg, forKey: .hueShiftDeg)
        }

        /// Evaluates `(gain, hueShiftDeg)` at Oklab hue angle `hueDeg` in `[0, 360)` and lightness `L`.
        @inline(__always)
        public func sample(hueDeg: Float, lightness: Float) -> (gain: Float, hueShiftDeg: Float) {
            let nH = hueNodes
            let u = hueDeg * (Float(nH) / 360.0)
            let floorU = floor(u)
            let j0 = ((Int(floorU) % nH) + nH) % nH
            let j1 = (j0 + 1) % nH
            let fh = u - floorU

            let nB = bandCenters.count
            if nB == 1 {
                let g = (1.0 - fh) * gain[0][j0] + fh * gain[0][j1]
                let s = (1.0 - fh) * hueShiftDeg[0][j0] + fh * hueShiftDeg[0][j1]
                return (g, s)
            }

            let b0: Int
            let b1: Int
            let tb: Float
            if lightness <= bandCenters[0] {
                b0 = 0
                b1 = 0
                tb = 0.0
            } else if lightness >= bandCenters[nB - 1] {
                b0 = nB - 1
                b1 = nB - 1
                tb = 0.0
            } else {
                var idx = 0
                while idx + 1 < nB - 1 && lightness > bandCenters[idx + 1] {
                    idx += 1
                }
                b0 = idx
                b1 = idx + 1
                tb = (lightness - bandCenters[b0]) / (bandCenters[b1] - bandCenters[b0])
            }

            let g0 = (1.0 - fh) * gain[b0][j0] + fh * gain[b0][j1]
            let g1 = (1.0 - fh) * gain[b1][j0] + fh * gain[b1][j1]
            let s0 = (1.0 - fh) * hueShiftDeg[b0][j0] + fh * hueShiftDeg[b0][j1]
            let s1 = (1.0 - fh) * hueShiftDeg[b1][j0] + fh * hueShiftDeg[b1][j1]
            return (
                (1.0 - tb) * g0 + tb * g1,
                (1.0 - tb) * s0 + tb * s1
            )
        }
    }

    public struct MonoMix: Codable, Sendable, Equatable {
        public let weights: [Float]

        public init(weights: [Float]) throws {
            guard weights.count == 3 else {
                throw ColorProfileError.invalidMonoWeights(weights.count)
            }
            self.weights = weights
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let weights = try container.decode([Float].self, forKey: .weights)
            try self.init(weights: weights)
        }

        @inline(__always)
        public var weightVector: SIMD3<Float> {
            SIMD3<Float>(weights[0], weights[1], weights[2])
        }
    }

    public struct DeltaEStats: Codable, Sendable, Equatable {
        public let median: Float
        public let p95: Float

        public init(median: Float, p95: Float) {
            self.median = median
            self.p95 = p95
        }
    }

    public struct FitMetadata: Codable, Sendable, Equatable {
        public let scenes: [String]
        public let looDeltaE2000: DeltaEStats
        public let nativeBaselineDeltaE2000: DeltaEStats

        public init(
            scenes: [String],
            looDeltaE2000: DeltaEStats,
            nativeBaselineDeltaE2000: DeltaEStats
        ) {
            self.scenes = scenes
            self.looDeltaE2000 = looDeltaE2000
            self.nativeBaselineDeltaE2000 = nativeBaselineDeltaE2000
        }
    }

    public let version: Int
    public let id: String
    public let name: String
    public let kind: Kind
    public let exposure: Float
    public let tone: ToneCurve?
    public let chroma: ChromaMap?
    public let mono: MonoMix?
    public let fit: FitMetadata?
    public let source: String?

    enum CodingKeys: String, CodingKey {
        case version
        case id
        case name
        case kind
        case exposure
        case tone
        case chroma
        case mono
        case fit
        case source
    }

    public init(
        version: Int = 1,
        id: String,
        name: String,
        kind: Kind,
        exposure: Float = 1.0,
        tone: ToneCurve? = nil,
        chroma: ChromaMap? = nil,
        mono: MonoMix? = nil,
        fit: FitMetadata? = nil,
        source: String? = nil
    ) throws {
        guard version == 1 else {
            throw ColorProfileError.unsupportedVersion(version)
        }
        self.version = version
        self.id = id
        self.name = name
        self.kind = kind
        self.exposure = exposure
        self.tone = tone
        self.chroma = chroma
        self.mono = mono
        self.fit = fit
        self.source = source
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try container.decode(Kind.self, forKey: .kind)
        let version = try container.decodeIfPresent(Int.self, forKey: .version) ?? 1
        let id = try container.decodeIfPresent(String.self, forKey: .id) ?? kind.rawValue
        let name = try container.decodeIfPresent(String.self, forKey: .name) ?? kind.rawValue.capitalized
        let exposure = try container.decodeIfPresent(Float.self, forKey: .exposure) ?? 1.0
        let tone = try container.decodeIfPresent(ToneCurve.self, forKey: .tone)
        let chroma = try container.decodeIfPresent(ChromaMap.self, forKey: .chroma)
        let mono = try container.decodeIfPresent(MonoMix.self, forKey: .mono)
        let fit = try container.decodeIfPresent(FitMetadata.self, forKey: .fit)
        let source = try container.decodeIfPresent(String.self, forKey: .source)
        try self.init(
            version: version,
            id: id,
            name: name,
            kind: kind,
            exposure: exposure,
            tone: tone,
            chroma: chroma,
            mono: mono,
            fit: fit,
            source: source
        )
    }

    /// Loads and validates a `ColorProfile` from a JSON file on disk.
    public static func load(from url: URL) throws -> ColorProfile {
        let data = try Data(contentsOf: url)
        return try decode(from: data)
    }

    /// Decodes and validates a `ColorProfile` from JSON `Data`.
    public static func decode(from data: Data) throws -> ColorProfile {
        try JSONDecoder().decode(ColorProfile.self, from: data)
    }

    /// Applies this colour profile to a linear Display P3 pixel.
    ///
    /// - Parameters:
    ///   - rgb: Scene-linear extended Display P3 RGB (when `renderedInput == false`) or already-rendered
    ///     extended linear Display P3 RGB (when `renderedInput == true`, e.g., HEIC/JPEG decoded via `expandToHDR`).
    ///   - renderedInput: When `true`, skips the scene-to-display tone curve, applies the chroma map at
    ///     `renderedInputChromaStrength` (`0.6`) on the colour normalised by `max(1, maxComponent)` and rescales,
    ///     and clamps below at `0` only so HDR highlights `> 1` keep their ratios. Mono profiles still collapse
    ///     to weighted grey without clamping above `1`.
    /// - Returns: Exact `rgb` for `.native`; display-linear Display P3 clamped to `[0, 1]` for non-native
    ///   profiles with `renderedInput == false`; non-negative extended linear Display P3 for `renderedInput == true`.
    public func apply(_ rgb: SIMD3<Float>, renderedInput: Bool = false) -> SIMD3<Float> {
        if kind == .native {
            return rgb
        }

        var cur = rgb
        if let mono {
            let w = mono.weightVector
            let y = max(0.0, cur.x * w.x + cur.y * w.y + cur.z * w.z)
            cur = SIMD3<Float>(y, y, y)
        }

        if !renderedInput {
            if let tone {
                cur = applyTone(cur, tone: tone)
            } else {
                cur = clamp01(cur * exposure)
            }
            if let chroma {
                cur = applyChroma(cur, chroma: chroma, strength: 1.0, clampUpper: true)
            }
            return clamp01(cur)
        }

        if let chroma {
            cur = applyChroma(cur, chroma: chroma, strength: Self.renderedInputChromaStrength, clampUpper: false)
        }
        return clampLower0(cur)
    }

    /// Applies this colour profile to every pixel in an `RGBImage`.
    public func apply(to image: RGBImage, renderedInput: Bool = false) -> RGBImage {
        var outPixels = [SIMD3<Float>]()
        outPixels.reserveCapacity(image.pixels.count)
        for p in image.pixels {
            outPixels.append(apply(p, renderedInput: renderedInput))
        }
        return RGBImage(width: image.width, height: image.height, pixels: outPixels)
    }

    @inline(__always)
    private func applyTone(_ rgb: SIMD3<Float>, tone: ToneCurve) -> SIMD3<Float> {
        let x = SIMD3<Float>(
            max(0.0, rgb.x * exposure),
            max(0.0, rgb.y * exposure),
            max(0.0, rgb.z * exposure)
        )
        switch tone.mode {
        case .perChannel:
            return clamp01(SIMD3<Float>(
                tone.evaluate(x.x),
                tone.evaluate(x.y),
                tone.evaluate(x.z)
            ))
        case .luminance:
            let y = OklabP3.luminance(x)
            if y <= 1e-8 {
                return .zero
            }
            let ty = tone.evaluate(y)
            return clamp01(x * (ty / y))
        }
    }

    @inline(__always)
    private func applyChroma(
        _ rgb: SIMD3<Float>,
        chroma: ChromaMap,
        strength: Float,
        clampUpper: Bool
    ) -> SIMD3<Float> {
        let nonNeg = clampLower0(rgb)
        let maxComp = max(nonNeg.x, max(nonNeg.y, nonNeg.z))
        let scale: Float = clampUpper ? 1.0 : max(1.0, maxComp)
        let norm = scale > 1.0 ? (nonNeg / scale) : nonNeg
        let lab = OklabP3.p3ToOklab(norm)
        let c = hypot(lab.y, lab.z)
        if c <= Self.neutralChromaEps {
            return clampUpper ? clamp01(nonNeg) : nonNeg
        }

        let hRad = atan2(lab.z, lab.y)
        var hDeg = hRad * (180.0 / Float.pi)
        if hDeg < 0.0 {
            hDeg += 360.0
        }
        if hDeg >= 360.0 {
            hDeg -= 360.0
        }

        let sampled = chroma.sample(hueDeg: hDeg, lightness: lab.x)
        let gEff = 1.0 + strength * (sampled.gain - 1.0)
        let sEffRad = strength * sampled.hueShiftDeg * (Float.pi / 180.0)
        let cPrime = max(0.0, c * gEff)
        let hPrime = hRad + sEffRad
        let labPrime = SIMD3<Float>(lab.x, cPrime * cos(hPrime), cPrime * sin(hPrime))
        let mapped = OklabP3.oklabToP3(labPrime)
        if clampUpper {
            return clamp01(mapped)
        }
        return clampLower0(mapped) * scale
    }

    @inline(__always)
    private func clampLower0(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3<Float>(
            max(rgb.x, 0.0),
            max(rgb.y, 0.0),
            max(rgb.z, 0.0)
        )
    }

    @inline(__always)
    private func clamp01(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3<Float>(
            min(max(rgb.x, 0.0), 1.0),
            min(max(rgb.y, 0.0), 1.0),
            min(max(rgb.z, 0.0), 1.0)
        )
    }
}
