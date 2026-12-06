import Foundation

/// How object depths from the source photo are mapped to the virtual full-frame lens.
public enum DistanceMapping: String, Codable, Sendable, CaseIterable {
    /// Pulls the virtual camera back by `(k - 1) * zf` (when `k = f / fSrcEq > 1`)
    /// so subject magnification at `zf` matches the source framing without cropping.
    case equivalentMagnification
    /// Applies metric depth directly to the virtual lens on the uncropped frame.
    case realDistance
}

/// Optical and sensor-geometry math per `docs/architecture.md`.
public enum LensMath: Sendable {
    /// Full-frame 35 mm sensor width in mm.
    public static let fullFrameWidthMM: Float = 36.0
    /// Full-frame 35 mm sensor height in mm.
    public static let fullFrameHeightMM: Float = 24.0
    /// Full-frame 35 mm sensor diagonal in mm (`hypot(36, 24)`).
    public static let fullFrameDiagonalMM: Float = 43.2666
    /// Full-frame 35 mm sensor half-diagonal in mm.
    public static let fullFrameHalfDiagonalMM: Float = 21.6333
    /// Fallback 35 mm-equivalent focal length when EXIF metadata is absent.
    public static let defaultEquivalent35mmMM: Float = 24.0

    /// Conversion factor from sensor millimeters to pixels for an image of size `width × height`.
    /// `pxPerMM = hypot(W, H) / 43.2666`.
    public static func pxPerMM(width: Int, height: Int) -> Float {
        precondition(width > 0 && height > 0, "Image dimensions must be positive")
        let diag = hypot(Double(width), Double(height))
        return Float(diag / Double(fullFrameDiagonalMM))
    }

    /// Focal length in pixels from EXIF `FocalLenIn35mmFilm` (orientation-independent).
    /// `fPx = FocalLenIn35mmFilm * hypot(W, H) / 43.2666`. Missing or non-positive defaults to 24 mm.
    public static func fPx(fromEquivalent35mm focalLength35mm: Float?, width: Int, height: Int) -> Float {
        precondition(width > 0 && height > 0, "Image dimensions must be positive")
        let f35: Double
        if let value = focalLength35mm, value.isFinite, value > 0 {
            f35 = Double(value)
        } else {
            f35 = Double(defaultEquivalent35mmMM)
        }
        let diag = hypot(Double(width), Double(height))
        return Float(f35 * diag / Double(fullFrameDiagonalMM))
    }

    /// The source photo's 35 mm-equivalent focal length in mm from its pixel focal length.
    /// `fSrcEq = 43.2666 * fPx / hypot(W, H)`.
    public static func sourceEquivalentFocalLength(fPx: Float, width: Int, height: Int) -> Float {
        precondition(width > 0 && height > 0, "Image dimensions must be positive")
        let diag = hypot(Double(width), Double(height))
        return Float(Double(fullFrameDiagonalMM) * Double(fPx) / diag)
    }

    /// Metric depth in meters from the depth model's inverse depth output.
    /// `z = fPx_model / (W_model * inverse_depth)`; `inverse_depth <= 0` maps to `.infinity`.
    public static func depthMeters(fromInverseDepth inverseDepth: Float, fPxModel: Float, modelWidth: Int) -> Float {
        guard modelWidth > 0, fPxModel.isFinite, fPxModel > 0 else {
            return .infinity
        }
        guard inverseDepth.isFinite, inverseDepth > 0 else {
            return .infinity
        }
        return Float(Double(fPxModel) / (Double(modelWidth) * Double(inverseDepth)))
    }

    /// Signed Circle of Confusion diameter in sensor millimeters.
    ///
    /// Sign convention: negative = front defocus (`z < zf`), positive = back defocus (`z > zf`),
    /// `0` = in focus (`z == zf`). Handles `z = .infinity`.
    ///
    /// In `.equivalentMagnification`, `k = f / fSrcEq`; if `k <= 1` (or `fSrcEq` is nil/invalid),
    /// falls back to `.realDistance`.
    public static func signedCoCMM(
        depthMeters z: Float,
        focusDistanceMeters zf: Float,
        focalLengthMM f: Float,
        fNumber: Float,
        mapping: DistanceMapping = .equivalentMagnification,
        sourceEquivalentFocalLengthMM fSrcEq: Float? = nil
    ) -> Float {
        guard f.isFinite, f > 0,
              fNumber.isFinite, fNumber > 0,
              zf.isFinite, zf > 0,
              !z.isNaN, z > 0
        else {
            return 0
        }

        if z == zf {
            return 0
        }

        let fd = Double(f)
        let nd = Double(fNumber)
        let zfd = Double(zf)

        let k: Double
        switch mapping {
        case .realDistance:
            k = 1.0
        case .equivalentMagnification:
            if let src = fSrcEq, src.isFinite, src > 0 {
                let ratio = fd / Double(src)
                k = ratio > 1.0 ? ratio : 1.0
            } else {
                k = 1.0
            }
        }

        let zfPrimeMM = k * zfd * 1000.0
        let denom = zfPrimeMM - fd
        guard denom > 1e-6 else {
            return 0
        }

        let cInf = (fd / nd) * (fd / denom)
        if z.isInfinite {
            return Float(cInf)
        }

        let zd = Double(z)
        let zPrime = zd + (k - 1.0) * zfd
        guard zPrime > 1e-9 else {
            return 0
        }

        return Float(cInf * ((zd - zfd) / zPrime))
    }

    /// Convenience helper returning signed CoC diameter directly in pixels.
    public static func signedCoCPx(
        depthMeters z: Float,
        focusDistanceMeters zf: Float,
        focalLengthMM f: Float,
        fNumber: Float,
        width: Int,
        height: Int,
        fPx: Float,
        mapping: DistanceMapping = .equivalentMagnification
    ) -> Float {
        let fSrcEq = sourceEquivalentFocalLength(fPx: fPx, width: width, height: height)
        let cocMM = signedCoCMM(
            depthMeters: z,
            focusDistanceMeters: zf,
            focalLengthMM: f,
            fNumber: fNumber,
            mapping: mapping,
            sourceEquivalentFocalLengthMM: fSrcEq
        )
        return cocMM * pxPerMM(width: width, height: height)
    }
}
