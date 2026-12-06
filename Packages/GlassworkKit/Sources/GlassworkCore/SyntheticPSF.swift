import Foundation

/// Analytic aberration-free PSF (circular disc or regular N-gon iris with optional curved blades).
///
/// Used both in unit tests and as a bank-free fallback in the app.
public struct SyntheticPSF: PSFProvider, Sendable, Equatable {
    public let size: Int
    /// Number of aperture blades (`< 3` renders a circular disc; `>= 3` renders a regular N-gon).
    public let blades: Int
    /// Blade curvature in `[0, 1]`: `0` = straight polygon edges, `1` = circular disc.
    public let bladeCurvature: Float
    /// Iris rotation angle in radians.
    public let bladeRotationRadians: Float
    /// Half-width padding factor (`extentMM = max(radiusMM * paddingFactor, minExtentMM)`).
    public let paddingFactor: Float
    /// Sub-texel supersampling grid (`oversample × oversample`) per texel.
    public let oversample: Int
    public let focalLengthMM: Float?

    public var isFieldDependent: Bool { false }
    public var rotatesWithFieldAngle: Bool { false }
    public var fieldHeightGrid: [Float] { [0.0] }

    public init(
        size: Int = 32,
        blades: Int = 0,
        bladeCurvature: Float = 0.0,
        bladeRotationRadians: Float = 0.0,
        paddingFactor: Float = 1.15,
        oversample: Int = 4,
        focalLengthMM: Float? = nil
    ) {
        precondition(size > 0, "PSF size must be positive")
        precondition(paddingFactor >= 1.0, "paddingFactor must be >= 1.0")
        precondition(oversample >= 1, "oversample must be >= 1")
        self.size = size
        self.blades = blades
        self.bladeCurvature = min(max(bladeCurvature, 0.0), 1.0)
        self.bladeRotationRadians = bladeRotationRadians
        self.paddingFactor = paddingFactor
        self.oversample = oversample
        self.focalLengthMM = focalLengthMM
    }

    public func psf(stop: Float = 1.4, defocusMM: Float, fieldHeight: Float = 0.0) -> PSFSample {
        let radiusMM = abs(defocusMM) * 0.5
        let minExtent: Float = 0.004

        if radiusMM < 1e-6 {
            var rgb = [SIMD3<Float>](repeating: .zero, count: size * size)
            // Centered impulse split symmetrically across center texel(s)
            if size % 2 == 1 {
                let c = size / 2
                rgb[c * size + c] = SIMD3<Float>(repeating: 1.0)
            } else {
                let c0 = size / 2 - 1
                let c1 = size / 2
                let q = SIMD3<Float>(repeating: 0.25)
                rgb[c0 * size + c0] = q
                rgb[c0 * size + c1] = q
                rgb[c1 * size + c0] = q
                rgb[c1 * size + c1] = q
            }
            return PSFSample(size: size, extentMM: minExtent, rgb: rgb)
        }

        let extentMM = max(radiusMM * paddingFactor, minExtent)
        let normRadius = radiusMM / extentMM
        let n = blades
        let usePolygon = n >= 3 && bladeCurvature < 0.9999

        // Precompute blade outward normals and arc geometry in normalized coordinates
        var normalsX: [Float] = []
        var normalsY: [Float] = []
        var apothem: Float = 0
        var arcRadiusSq: Float = 0
        var arcCenterOffset: Float = 0
        let useCurvedArcs = usePolygon && bladeCurvature > 1e-4

        if usePolygon {
            normalsX.reserveCapacity(n)
            normalsY.reserveCapacity(n)
            let halfStep = Float.pi / Float(n)
            apothem = normRadius * cos(halfStep)
            if useCurvedArcs {
                let arcR = normRadius / bladeCurvature
                arcRadiusSq = arcR * arcR
                let halfChord = normRadius * sin(halfStep)
                arcCenterOffset = sqrt(max(0.0, arcRadiusSq - halfChord * halfChord)) - apothem
            }
            for k in 0..<n {
                let angle = bladeRotationRadians + (2.0 * Float.pi * Float(k)) / Float(n)
                normalsX.append(cos(angle))
                normalsY.append(sin(angle))
            }
        }

        let normRadiusSq = normRadius * normRadius
        let texelWidth = 2.0 / Float(size)
        let subStep = texelWidth / Float(oversample)
        let invSamples = 1.0 / Float(oversample * oversample)

        var weights = [Float](repeating: 0, count: size * size)
        var totalWeight: Double = 0

        for iy in 0..<size {
            let yStart = -1.0 + Float(iy) * texelWidth + 0.5 * subStep
            for ix in 0..<size {
                let xStart = -1.0 + Float(ix) * texelWidth + 0.5 * subStep
                var hits = 0
                for sy in 0..<oversample {
                    let y = yStart + Float(sy) * subStep
                    for sx in 0..<oversample {
                        let x = xStart + Float(sx) * subStep
                        let inside: Bool
                        if !usePolygon {
                            inside = (x * x + y * y) <= normRadiusSq
                        } else if !useCurvedArcs {
                            var ok = true
                            for k in 0..<n {
                                if x * normalsX[k] + y * normalsY[k] > apothem {
                                    ok = false
                                    break
                                }
                            }
                            inside = ok
                        } else {
                            var ok = true
                            for k in 0..<n {
                                // Arc center is at -arcCenterOffset * normal_k
                                let dx = x + arcCenterOffset * normalsX[k]
                                let dy = y + arcCenterOffset * normalsY[k]
                                if dx * dx + dy * dy > arcRadiusSq {
                                    ok = false
                                    break
                                }
                            }
                            inside = ok
                        }
                        if inside {
                            hits += 1
                        }
                    }
                }
                if hits > 0 {
                    let w = Float(hits) * invSamples
                    weights[iy * size + ix] = w
                    totalWeight += Double(w)
                }
            }
        }

        var rgb = [SIMD3<Float>](repeating: .zero, count: size * size)
        if totalWeight > 0 {
            let invTotal = Float(1.0 / totalWeight)
            for i in 0..<weights.count {
                let v = weights[i] * invTotal
                rgb[i] = SIMD3<Float>(repeating: v)
            }
        } else {
            let c = size / 2
            rgb[c * size + c] = SIMD3<Float>(repeating: 1.0)
        }

        return PSFSample(size: size, extentMM: extentMM, rgb: rgb)
    }
}
