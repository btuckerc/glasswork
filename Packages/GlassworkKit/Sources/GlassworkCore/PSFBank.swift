import Foundation

/// A single evaluated Point Spread Function over the sensor square `[-extentMM, +extentMM]^2`.
///
/// Layout is row-major (`y * size + x`) with `+x` pointing radially outward and `+y` down.
/// Texel `(ix, iy)` has normalized coordinate `((i + 0.5) / size) * 2 - 1`.
public struct PSFSample: Sendable, Equatable {
    public let size: Int
    public let extentMM: Float
    public let rgb: [SIMD3<Float>]
    /// Per-channel energy sum of all texels (`(1, 1, 1)` on-axis; `< 1` off-axis with vignetting).
    public let energyRGB: SIMD3<Float>

    public init(size: Int, extentMM: Float, rgb: [SIMD3<Float>]) {
        precondition(size > 0, "PSF size must be positive")
        precondition(rgb.count == size * size, "PSF rgb count must equal size * size")
        self.size = size
        self.extentMM = extentMM
        self.rgb = rgb
        var sumR: Double = 0
        var sumG: Double = 0
        var sumB: Double = 0
        for c in rgb {
            sumR += Double(c.x)
            sumG += Double(c.y)
            sumB += Double(c.z)
        }
        self.energyRGB = SIMD3<Float>(Float(sumR), Float(sumG), Float(sumB))
    }

    public var meanEnergy: Float {
        (energyRGB.x + energyRGB.y + energyRGB.z) / 3.0
    }

    @inline(__always)
    public subscript(x: Int, y: Int) -> SIMD3<Float> {
        rgb[y * size + x]
    }
}

/// Protocol implemented by both ray-traced `PSFLensData` and analytic `SyntheticPSF`.
public protocol PSFProvider: Sendable {
    var focalLengthMM: Float? { get }
    var isFieldDependent: Bool { get }
    var rotatesWithFieldAngle: Bool { get }
    var fieldHeightGrid: [Float] { get }
    func psf(stop: Float, defocusMM: Float, fieldHeight: Float) -> PSFSample
}

/// Top-level `manifest.json` schema for a PSF bank per `docs/architecture.md`.
public struct PSFManifest: Codable, Sendable, Equatable {
    public let version: Int
    public let psfSize: Int
    public let wavelengthsNM: [Float]
    public let lenses: [PSFLensEntry]

    public init(version: Int = 2, psfSize: Int, wavelengthsNM: [Float], lenses: [PSFLensEntry]) {
        self.version = version
        self.psfSize = psfSize
        self.wavelengthsNM = wavelengthsNM
        self.lenses = lenses
    }
}

/// Metadata entry for a single lens inside `manifest.json`.
public struct PSFLensEntry: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let name: String
    public let focalLengthMM: Float
    public let blades: Int
    public let stops: [Float]
    public let defocusMM: [Float]
    public let fieldHeights: [Float]
    /// Per-(stop, defocus, field) half-extent in sensor mm, indexed `[stop][defocus][field]`.
    public let extentMM: [[[Float]]]
    public let file: String

    public init(
        id: String,
        name: String,
        focalLengthMM: Float,
        blades: Int,
        stops: [Float],
        defocusMM: [Float],
        fieldHeights: [Float],
        extentMM: [[[Float]]],
        file: String
    ) {
        self.id = id
        self.name = name
        self.focalLengthMM = focalLengthMM
        self.blades = blades
        self.stops = stops
        self.defocusMM = defocusMM
        self.fieldHeights = fieldHeights
        self.extentMM = extentMM
        self.file = file
    }
}

/// Interpolation parameters for a defocus lookup (reusable by GPU/Metal shaders).
public struct PSFDefocusLookup: Sendable, Equatable {
    public let lowerIndex: Int
    public let upperIndex: Int
    public let t: Float
    public let extentScale: Float

    public init(lowerIndex: Int, upperIndex: Int, t: Float, extentScale: Float) {
        self.lowerIndex = lowerIndex
        self.upperIndex = upperIndex
        self.t = t
        self.extentScale = extentScale
    }
}

/// Interpolation parameters for a field-height lookup (reusable by GPU/Metal shaders).
public struct PSFFieldLookup: Sendable, Equatable {
    public let lowerIndex: Int
    public let upperIndex: Int
    public let t: Float

    public init(lowerIndex: Int, upperIndex: Int, t: Float) {
        self.lowerIndex = lowerIndex
        self.upperIndex = upperIndex
        self.t = t
    }
}

/// Errors thrown when loading or validating a PSF bank.
public enum PSFBankError: Error, Sendable, Equatable {
    case unsupportedVersion(Int)
    case invalidPSFSize(Int)
    case duplicateLensID(String)
    case missingLensFile(lensID: String, file: String)
    case invalidLensMetadata(lensID: String, reason: String)
    case invalidDataSize(lensID: String, expectedBytes: Int, actualBytes: Int)
}

/// Loaded PSF data for a single lens, exposing both raw float16 bytes for direct Metal
/// `texture2d_array` (`rgba16Float`) upload and decoded CPU interpolation.
public struct PSFLensData: PSFProvider, Sendable {
    public let entry: PSFLensEntry
    public let psfSize: Int
    /// Raw little-endian RGBA float16 bytes in layout `[stop][defocus][field][y][x][rgba]`.
    public let rawFloat16Bytes: Data
    /// Decoded RGB texels matching the same flat `[stop][defocus][field][y][x]` layout.
    public let decodedRGB: [SIMD3<Float>]
    /// Flat per-slice half-extents in mm matching `[stop][defocus][field]` layout (`sliceIndex(...)`).
    public let flatExtentsMM: [Float]

    public var focalLengthMM: Float? { entry.focalLengthMM }
    public var isFieldDependent: Bool { entry.fieldHeights.count > 1 }
    public var rotatesWithFieldAngle: Bool { true }
    public var fieldHeightGrid: [Float] { entry.fieldHeights }

    /// Total number of 2D PSF slices (`stops * defocus * fields`).
    public var sliceCount: Int {
        entry.stops.count * entry.defocusMM.count * entry.fieldHeights.count
    }

    /// Number of texels per 2D PSF slice (`psfSize * psfSize`).
    public var texelsPerSlice: Int {
        psfSize * psfSize
    }

    /// Bytes per row for Metal texture upload (`psfSize * 4 * 2`).
    public var bytesPerRow: Int {
        psfSize * 4 * MemoryLayout<UInt16>.size
    }

    /// Bytes per 2D slice for Metal texture upload (`psfSize * psfSize * 4 * 2`).
    public var bytesPerSlice: Int {
        texelsPerSlice * 4 * MemoryLayout<UInt16>.size
    }

    public init(entry: PSFLensEntry, psfSize: Int, rawFloat16Bytes: Data) throws {
        guard psfSize > 0 else {
            throw PSFBankError.invalidPSFSize(psfSize)
        }
        try Self.validate(entry: entry)

        let expectedSlices = entry.stops.count * entry.defocusMM.count * entry.fieldHeights.count
        let expectedBytes = expectedSlices * psfSize * psfSize * 4 * MemoryLayout<UInt16>.size
        guard rawFloat16Bytes.count == expectedBytes else {
            throw PSFBankError.invalidDataSize(
                lensID: entry.id,
                expectedBytes: expectedBytes,
                actualBytes: rawFloat16Bytes.count
            )
        }

        var flatExtents = [Float]()
        flatExtents.reserveCapacity(expectedSlices)
        for stopRow in entry.extentMM {
            for defocusRow in stopRow {
                flatExtents.append(contentsOf: defocusRow)
            }
        }

        self.entry = entry
        self.psfSize = psfSize
        self.rawFloat16Bytes = rawFloat16Bytes
        self.decodedRGB = Float16Codec.decodeRGBA(rawFloat16Bytes)
        self.flatExtentsMM = flatExtents
    }

    private static func validate(entry: PSFLensEntry) throws {
        guard !entry.stops.isEmpty else {
            throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "stops must be non-empty")
        }
        guard !entry.defocusMM.isEmpty else {
            throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "defocusMM must be non-empty")
        }
        guard !entry.fieldHeights.isEmpty else {
            throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "fieldHeights must be non-empty")
        }
        for i in 1..<entry.defocusMM.count {
            guard entry.defocusMM[i] > entry.defocusMM[i - 1] else {
                throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "defocusMM must be strictly increasing")
            }
        }
        for i in 1..<entry.fieldHeights.count {
            guard entry.fieldHeights[i] > entry.fieldHeights[i - 1] else {
                throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "fieldHeights must be strictly increasing")
            }
        }
        guard entry.extentMM.count == entry.stops.count else {
            throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "extentMM outer count must match stops count")
        }
        for stopRow in entry.extentMM {
            guard stopRow.count == entry.defocusMM.count else {
                throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "extentMM defocus count must match defocusMM count")
            }
            for fieldRow in stopRow {
                guard fieldRow.count == entry.fieldHeights.count else {
                    throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "extentMM field count must match fieldHeights count")
                }
                guard fieldRow.allSatisfy({ $0.isFinite && $0 > 0 }) else {
                    throw PSFBankError.invalidLensMetadata(lensID: entry.id, reason: "extentMM entries must be finite and positive")
                }
            }
        }
    }

    /// Flat slice index matching `[stop][defocus][field]` layout for a Metal `texture2d_array`.
    @inline(__always)
    public func sliceIndex(stopIndex: Int, defocusIndex: Int, fieldIndex: Int) -> Int {
        ((stopIndex * entry.defocusMM.count) + defocusIndex) * entry.fieldHeights.count + fieldIndex
    }

    /// Byte offset of a slice inside `rawFloat16Bytes`.
    @inline(__always)
    public func sliceByteOffset(stopIndex: Int, defocusIndex: Int, fieldIndex: Int) -> Int {
        sliceIndex(stopIndex: stopIndex, defocusIndex: defocusIndex, fieldIndex: fieldIndex) * bytesPerSlice
    }

    /// Returns the index of the stop nearest to `stop`.
    public func nearestStopIndex(for stop: Float) -> Int {
        var bestIdx = 0
        var bestDist = abs(entry.stops[0] - stop)
        for i in 1..<entry.stops.count {
            let d = abs(entry.stops[i] - stop)
            if d < bestDist {
                bestDist = d
                bestIdx = i
            }
        }
        return bestIdx
    }

    /// Computes bracketing defocus bin indices, linear interpolation factor `t`, and
    /// extent scale factor when `|defocusMM|` exceeds the outermost bin on its side.
    public func defocusLookup(for defocusMM: Float) -> PSFDefocusLookup {
        let bins = entry.defocusMM
        let count = bins.count
        if count == 1 {
            let b = bins[0]
            let scale = (abs(b) > 1e-9 && abs(defocusMM) > abs(b)) ? (abs(defocusMM) / abs(b)) : 1.0
            return PSFDefocusLookup(lowerIndex: 0, upperIndex: 0, t: 0, extentScale: scale)
        }
        if defocusMM <= bins[0] {
            let endBin = bins[0]
            let scale = (abs(endBin) > 1e-9 && defocusMM < endBin && endBin < 0)
                ? (abs(defocusMM) / abs(endBin))
                : 1.0
            return PSFDefocusLookup(lowerIndex: 0, upperIndex: 0, t: 0, extentScale: scale)
        }
        let last = count - 1
        if defocusMM >= bins[last] {
            let endBin = bins[last]
            let scale = (abs(endBin) > 1e-9 && defocusMM > endBin && endBin > 0)
                ? (abs(defocusMM) / abs(endBin))
                : 1.0
            return PSFDefocusLookup(lowerIndex: last, upperIndex: last, t: 0, extentScale: scale)
        }

        // Binary search for upper bound: bins[lo] <= defocusMM <= bins[lo + 1]
        var lo = 0
        var hi = last
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1
            if bins[mid] <= defocusMM {
                lo = mid
            } else {
                hi = mid
            }
        }
        let span = bins[hi] - bins[lo]
        let t = span > 0 ? (defocusMM - bins[lo]) / span : 0
        return PSFDefocusLookup(lowerIndex: lo, upperIndex: hi, t: t, extentScale: 1.0)
    }

    /// Computes bracketing field-height indices and linear interpolation factor `t`.
    public func fieldLookup(for fieldHeight: Float) -> PSFFieldLookup {
        let fields = entry.fieldHeights
        let count = fields.count
        if count == 1 || fieldHeight <= fields[0] {
            return PSFFieldLookup(lowerIndex: 0, upperIndex: 0, t: 0)
        }
        let last = count - 1
        if fieldHeight >= fields[last] {
            return PSFFieldLookup(lowerIndex: last, upperIndex: last, t: 0)
        }
        var lo = 0
        var hi = last
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1
            if fields[mid] <= fieldHeight {
                lo = mid
            } else {
                hi = mid
            }
        }
        let span = fields[hi] - fields[lo]
        let t = span > 0 ? (fieldHeight - fields[lo]) / span : 0
        return PSFFieldLookup(lowerIndex: lo, upperIndex: hi, t: t)
    }

    /// Returns the stored half-extent in mm for an exact `(stopIndex, defocusIndex, fieldIndex)` slice.
    @inline(__always)
    public func extentMM(stopIndex: Int, defocusIndex: Int, fieldIndex: Int) -> Float {
        entry.extentMM[stopIndex][defocusIndex][fieldIndex]
    }

    /// Returns the defocus-interpolated, extrapolation-scaled half-extent (mm) for each field height.
    public func fieldExtentsMM(stopIndex: Int, defocusLookup d: PSFDefocusLookup) -> [Float] {
        let fieldCount = entry.fieldHeights.count
        let loRow = entry.extentMM[stopIndex][d.lowerIndex]
        let hiRow = entry.extentMM[stopIndex][d.upperIndex]
        var result = [Float]()
        result.reserveCapacity(fieldCount)
        let w0 = 1.0 - d.t
        let w1 = d.t
        for fi in 0..<fieldCount {
            result.append((w0 * loRow[fi] + w1 * hiRow[fi]) * d.extentScale)
        }
        return result
    }

    /// Evaluates the interpolated half-extent in mm matching `psf(stop:defocusMM:fieldHeight:)`.
    public func extentMM(stop: Float, defocusMM: Float, fieldHeight: Float) -> Float {
        let si = nearestStopIndex(for: stop)
        let d = defocusLookup(for: defocusMM)
        let f = fieldLookup(for: fieldHeight)
        return interpolatedExtentMM(stopIndex: si, defocusLookup: d, fieldLookup: f)
    }

    @inline(__always)
    private func interpolatedExtentMM(
        stopIndex si: Int,
        defocusLookup d: PSFDefocusLookup,
        fieldLookup f: PSFFieldLookup
    ) -> Float {
        let e00 = entry.extentMM[si][d.lowerIndex][f.lowerIndex]
        let e01 = entry.extentMM[si][d.lowerIndex][f.upperIndex]
        let e10 = entry.extentMM[si][d.upperIndex][f.lowerIndex]
        let e11 = entry.extentMM[si][d.upperIndex][f.upperIndex]
        let e0 = (1.0 - f.t) * e00 + f.t * e01
        let e1 = (1.0 - f.t) * e10 + f.t * e11
        return ((1.0 - d.t) * e0 + d.t * e1) * d.extentScale
    }

    /// Evaluates the interpolated PSF at the nearest stop, linearly interpolating between
    /// adjacent defocus bins and adjacent field heights, and scaling extent past the end bin.
    public func psf(stop: Float, defocusMM: Float, fieldHeight: Float) -> PSFSample {
        let si = nearestStopIndex(for: stop)
        let d = defocusLookup(for: defocusMM)
        let f = fieldLookup(for: fieldHeight)

        let extentMM = interpolatedExtentMM(stopIndex: si, defocusLookup: d, fieldLookup: f)

        let n = texelsPerSlice
        let off00 = sliceIndex(stopIndex: si, defocusIndex: d.lowerIndex, fieldIndex: f.lowerIndex) * n
        let off01 = sliceIndex(stopIndex: si, defocusIndex: d.lowerIndex, fieldIndex: f.upperIndex) * n
        let off10 = sliceIndex(stopIndex: si, defocusIndex: d.upperIndex, fieldIndex: f.lowerIndex) * n
        let off11 = sliceIndex(stopIndex: si, defocusIndex: d.upperIndex, fieldIndex: f.upperIndex) * n

        let w00 = (1.0 - d.t) * (1.0 - f.t)
        let w01 = (1.0 - d.t) * f.t
        let w10 = d.t * (1.0 - f.t)
        let w11 = d.t * f.t

        var rgb = [SIMD3<Float>](repeating: .zero, count: n)
        if d.lowerIndex == d.upperIndex && f.lowerIndex == f.upperIndex {
            for k in 0..<n {
                rgb[k] = decodedRGB[off00 + k]
            }
        } else if d.lowerIndex == d.upperIndex {
            let wf0 = 1.0 - f.t
            let wf1 = f.t
            for k in 0..<n {
                rgb[k] = decodedRGB[off00 + k] * wf0 + decodedRGB[off01 + k] * wf1
            }
        } else if f.lowerIndex == f.upperIndex {
            let wd0 = 1.0 - d.t
            let wd1 = d.t
            for k in 0..<n {
                rgb[k] = decodedRGB[off00 + k] * wd0 + decodedRGB[off10 + k] * wd1
            }
        } else {
            for k in 0..<n {
                rgb[k] = decodedRGB[off00 + k] * w00
                    + decodedRGB[off01 + k] * w01
                    + decodedRGB[off10 + k] * w10
                    + decodedRGB[off11 + k] * w11
            }
        }

        return PSFSample(size: psfSize, extentMM: extentMM, rgb: rgb)
    }
}

/// Collection of ray-traced lens PSFs loaded from `manifest.json` + `<id>.psf` binaries.
public struct PSFBank: Sendable {
    public let manifest: PSFManifest
    public let lenses: [PSFLensData]
    private let lensIndexByID: [String: Int]

    /// Loads `manifest.json` and every referenced `.psf` binary from `directoryURL`.
    public init(directoryURL: URL) throws {
        let manifestURL = directoryURL.appendingPathComponent("manifest.json")
        let manifestData = try Data(contentsOf: manifestURL)
        let manifest = try JSONDecoder().decode(PSFManifest.self, from: manifestData)

        var filesByName: [String: Data] = [:]
        filesByName.reserveCapacity(manifest.lenses.count)
        for entry in manifest.lenses {
            let fileURL = directoryURL.appendingPathComponent(entry.file)
            do {
                filesByName[entry.file] = try Data(contentsOf: fileURL)
            } catch {
                throw PSFBankError.missingLensFile(lensID: entry.id, file: entry.file)
            }
        }

        try self.init(manifest: manifest, lensFiles: filesByName)
    }

    /// Initializes a PSF bank directly from a decoded manifest and in-memory `.psf` file buffers
    /// keyed by `entry.file` (or `entry.id`).
    public init(manifest: PSFManifest, lensFiles: [String: Data]) throws {
        guard manifest.version == 2 else {
            throw PSFBankError.unsupportedVersion(manifest.version)
        }
        guard manifest.psfSize > 0 else {
            throw PSFBankError.invalidPSFSize(manifest.psfSize)
        }

        var loaded: [PSFLensData] = []
        loaded.reserveCapacity(manifest.lenses.count)
        var indexByID: [String: Int] = [:]
        indexByID.reserveCapacity(manifest.lenses.count)

        for entry in manifest.lenses {
            if indexByID[entry.id] != nil {
                throw PSFBankError.duplicateLensID(entry.id)
            }
            guard let data = lensFiles[entry.file] ?? lensFiles[entry.id] else {
                throw PSFBankError.missingLensFile(lensID: entry.id, file: entry.file)
            }
            let lensData = try PSFLensData(entry: entry, psfSize: manifest.psfSize, rawFloat16Bytes: data)
            indexByID[entry.id] = loaded.count
            loaded.append(lensData)
        }

        self.manifest = manifest
        self.lenses = loaded
        self.lensIndexByID = indexByID
    }

    /// Returns the loaded lens data for `id`, if present.
    public func lens(id: String) -> PSFLensData? {
        guard let idx = lensIndexByID[id] else { return nil }
        return lenses[idx]
    }

    /// Evaluates the interpolated PSF for a lens ID in the bank.
    public func psf(lens id: String, stop: Float, defocusMM: Float, fieldHeight: Float) -> PSFSample? {
        guard let lensData = lens(id: id) else { return nil }
        return lensData.psf(stop: stop, defocusMM: defocusMM, fieldHeight: fieldHeight)
    }
}
