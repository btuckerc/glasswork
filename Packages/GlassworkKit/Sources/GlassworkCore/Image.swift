import Foundation

/// Scene-linear extended Display P3 RGB image stored row-major (`y * width + x`).
/// Component values may exceed `1.0` for HDR radiance.
public struct RGBImage: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public var pixels: [SIMD3<Float>]

    public init(width: Int, height: Int, repeating color: SIMD3<Float> = .zero) {
        precondition(width > 0 && height > 0, "Image dimensions must be positive")
        self.width = width
        self.height = height
        self.pixels = [SIMD3<Float>](repeating: color, count: width * height)
    }

    public init(width: Int, height: Int, pixels: [SIMD3<Float>]) {
        precondition(width > 0 && height > 0, "Image dimensions must be positive")
        precondition(pixels.count == width * height, "Pixel count must equal width * height")
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    public init(width: Int, height: Int, interleavedRGB: [Float]) {
        precondition(width > 0 && height > 0, "Image dimensions must be positive")
        precondition(interleavedRGB.count == width * height * 3, "Float count must equal width * height * 3")
        var pixels = [SIMD3<Float>]()
        pixels.reserveCapacity(width * height)
        for i in 0..<(width * height) {
            let base = i * 3
            pixels.append(SIMD3<Float>(interleavedRGB[base], interleavedRGB[base + 1], interleavedRGB[base + 2]))
        }
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    @inline(__always)
    public subscript(x: Int, y: Int) -> SIMD3<Float> {
        get {
            precondition(x >= 0 && x < width && y >= 0 && y < height, "Pixel coordinate out of bounds")
            return pixels[y * width + x]
        }
        set {
            precondition(x >= 0 && x < width && y >= 0 && y < height, "Pixel coordinate out of bounds")
            pixels[y * width + x] = newValue
        }
    }

    /// Exports pixels as interleaved `[r0, g0, b0, r1, ...]`.
    public func interleavedRGB() -> [Float] {
        var out = [Float]()
        out.reserveCapacity(pixels.count * 3)
        for p in pixels {
            out.append(p.x)
            out.append(p.y)
            out.append(p.z)
        }
        return out
    }
}

/// Metric depth map in meters stored row-major (`y * width + x`). `.infinity` is valid (sky).
public struct DepthMap: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public var depths: [Float]

    public init(width: Int, height: Int, repeating depthMeters: Float) {
        precondition(width > 0 && height > 0, "Depth map dimensions must be positive")
        self.width = width
        self.height = height
        self.depths = [Float](repeating: depthMeters, count: width * height)
    }

    public init(width: Int, height: Int, depths: [Float]) {
        precondition(width > 0 && height > 0, "Depth map dimensions must be positive")
        precondition(depths.count == width * height, "Depth count must equal width * height")
        self.width = width
        self.height = height
        self.depths = depths
    }

    /// Constructs a metric depth map from a model's inverse-depth buffer.
    public init(width: Int, height: Int, inverseDepths: [Float], fPxModel: Float, modelWidth: Int) {
        precondition(width > 0 && height > 0, "Depth map dimensions must be positive")
        precondition(inverseDepths.count == width * height, "Inverse depth count must equal width * height")
        self.width = width
        self.height = height
        self.depths = inverseDepths.map {
            LensMath.depthMeters(fromInverseDepth: $0, fPxModel: fPxModel, modelWidth: modelWidth)
        }
    }

    @inline(__always)
    public subscript(x: Int, y: Int) -> Float {
        get {
            precondition(x >= 0 && x < width && y >= 0 && y < height, "Depth coordinate out of bounds")
            return depths[y * width + x]
        }
        set {
            precondition(x >= 0 && x < width && y >= 0 && y < height, "Depth coordinate out of bounds")
            depths[y * width + x] = newValue
        }
    }
}
