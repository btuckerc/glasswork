import Foundation

/// Portable IEEE-754 binary16 (little-endian `UInt16`) codec for Linux and iOS.
public enum Float16Codec: Sendable {
    /// Decodes a single IEEE-754 binary16 bit pattern to `Float`.
    @inline(__always)
    public static func decode(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let mant = UInt32(bits & 0x03FF)

        if exp == 0 {
            if mant == 0 {
                return Float(bitPattern: sign)
            }
            // Subnormal binary16: (-1)^s * 2^-14 * (mant / 1024) = (-1)^s * mant * 2^-24
            let value = Float(mant) * 5.960464477539063e-8
            return sign != 0 ? -value : value
        }

        if exp == 0x1F {
            if mant == 0 {
                return Float(bitPattern: sign | 0x7F80_0000)
            }
            return Float(bitPattern: sign | 0x7FC0_0000 | (mant << 13))
        }

        let f32Exp = UInt32(exp + 112) << 23
        let f32Mant = mant << 13
        return Float(bitPattern: sign | f32Exp | f32Mant)
    }

    /// Encodes a `Float` to IEEE-754 binary16 bit pattern using round-to-nearest-even.
    @inline(__always)
    public static func encode(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF)
        let mant = bits & 0x007F_FFFF

        // Inf / NaN
        if exp == 0xFF {
            if mant == 0 {
                return sign | 0x7C00
            }
            let payload = UInt16(mant >> 13)
            return sign | 0x7E00 | (payload == 0 ? 1 : payload)
        }

        let unbiasedExp = exp - 127

        // Overflow to infinity (max binary16 normal is 65504 -> exp 15)
        if unbiasedExp > 15 {
            return sign | 0x7C00
        }

        // Subnormal or underflow to zero
        if unbiasedExp < -14 {
            if unbiasedExp < -25 {
                return sign
            }
            // Implicit leading 1 bit + mantissa
            let fullMant = mant | 0x0080_0000
            let shift = (-14 - unbiasedExp) + 13 // in [14, 24]
            let half = UInt32(1) << (shift - 1)
            let mask = (UInt32(1) << shift) - 1
            let remainder = fullMant & mask
            var rounded = fullMant >> shift
            if remainder > half || (remainder == half && (rounded & 1) != 0) {
                rounded += 1
            }
            return sign | UInt16(rounded)
        }

        // Normal binary16
        let hExp = UInt16(unbiasedExp + 15)
        let remainder = mant & 0x1FFF
        var hMant = mant >> 13
        if remainder > 0x1000 || (remainder == 0x1000 && (hMant & 1) != 0) {
            hMant += 1
            if hMant == 0x0400 {
                hMant = 0
                let nextExp = hExp + 1
                if nextExp >= 31 {
                    return sign | 0x7C00
                }
                return sign | (nextExp << 10)
            }
        }
        return sign | (hExp << 10) | UInt16(hMant)
    }

    /// Encodes RGBA texels (`SIMD3<Float>` RGB with A = 0) into little-endian float16 bytes.
    public static func encodeRGBA(_ rgbTexels: [SIMD3<Float>]) -> Data {
        var bytes = Data(capacity: rgbTexels.count * 8)
        bytes.count = rgbTexels.count * 8
        bytes.withUnsafeMutableBytes { raw in
            let out = raw.bindMemory(to: UInt8.self)
            for i in 0..<rgbTexels.count {
                let c = rgbTexels[i]
                let r = encode(c.x).littleEndian
                let g = encode(c.y).littleEndian
                let b = encode(c.z).littleEndian
                let base = i * 8
                out[base + 0] = UInt8(truncatingIfNeeded: r)
                out[base + 1] = UInt8(truncatingIfNeeded: r >> 8)
                out[base + 2] = UInt8(truncatingIfNeeded: g)
                out[base + 3] = UInt8(truncatingIfNeeded: g >> 8)
                out[base + 4] = UInt8(truncatingIfNeeded: b)
                out[base + 5] = UInt8(truncatingIfNeeded: b >> 8)
                out[base + 6] = 0
                out[base + 7] = 0
            }
        }
        return bytes
    }

    /// Decodes little-endian RGBA float16 bytes (8 bytes per texel) into `[SIMD3<Float>]` RGB.
    public static func decodeRGBA(_ data: Data) -> [SIMD3<Float>] {
        let texelCount = data.count / 8
        var result = [SIMD3<Float>](repeating: .zero, count: texelCount)
        data.withUnsafeBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            for i in 0..<texelCount {
                let base = i * 8
                let rBits = UInt16(bytes[base + 0]) | (UInt16(bytes[base + 1]) << 8)
                let gBits = UInt16(bytes[base + 2]) | (UInt16(bytes[base + 3]) << 8)
                let bBits = UInt16(bytes[base + 4]) | (UInt16(bytes[base + 5]) << 8)
                result[i] = SIMD3<Float>(decode(rBits), decode(gBits), decode(bBits))
            }
        }
        return result
    }
}
