import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

public enum DraftError: Error, LocalizedError, Equatable, Sendable {
    case invalidSchemaVersion(Int)
    case invalidDraftMetadata(String)
    case draftNotFound(UUID)
    case invalidDepthCache(String)
    case atomicReplaceFailed(Int32)
    case emptySourceData
    case emptyThumbnailData

    public var errorDescription: String? {
        switch self {
        case .invalidSchemaVersion(let version):
            return "Unsupported draft schema version \(version)."
        case .invalidDraftMetadata(let reason):
            return "Invalid draft metadata: \(reason)."
        case .draftNotFound(let id):
            return "Draft \(id.uuidString) was not found."
        case .invalidDepthCache(let reason):
            return "Invalid depth cache: \(reason)."
        case .atomicReplaceFailed(let code):
            return "Failed to atomically replace draft file (errno \(code))."
        case .emptySourceData:
            return "Draft source photo data is empty."
        case .emptyThumbnailData:
            return "Draft thumbnail data is empty."
        }
    }
}

/// Complete editor settings stored with a draft.
public struct DraftSettings: Codable, Sendable, Equatable, Hashable {
    public var lensID: String
    public var stop: Float
    public var focusPointX: Double
    public var focusPointY: Double
    /// Focus distance in meters; `.infinity` is encoded as `null` in JSON.
    public var focusDistanceMeters: Float
    public var mapping: DistanceMapping
    public var colorProfileID: String

    private enum CodingKeys: String, CodingKey {
        case lensID
        case stop
        case focusPointX
        case focusPointY
        case focusDistanceMeters
        case mapping
        case colorProfileID
    }

    public init(
        lensID: String,
        stop: Float,
        focusPointX: Double,
        focusPointY: Double,
        focusDistanceMeters: Float,
        mapping: DistanceMapping,
        colorProfileID: String
    ) {
        self.lensID = lensID
        self.stop = stop
        self.focusPointX = focusPointX
        self.focusPointY = focusPointY
        self.focusDistanceMeters = focusDistanceMeters
        self.mapping = mapping
        self.colorProfileID = colorProfileID
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.lensID = try container.decode(String.self, forKey: .lensID)
        self.stop = try container.decode(Float.self, forKey: .stop)
        self.focusPointX = try container.decode(Double.self, forKey: .focusPointX)
        self.focusPointY = try container.decode(Double.self, forKey: .focusPointY)
        if let finite = try container.decodeIfPresent(Float.self, forKey: .focusDistanceMeters),
           finite.isFinite, finite > 0
        {
            self.focusDistanceMeters = finite
        } else {
            self.focusDistanceMeters = .infinity
        }
        self.mapping = try container.decode(DistanceMapping.self, forKey: .mapping)
        self.colorProfileID = try container.decode(String.self, forKey: .colorProfileID)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(lensID, forKey: .lensID)
        try container.encode(stop, forKey: .stop)
        try container.encode(focusPointX, forKey: .focusPointX)
        try container.encode(focusPointY, forKey: .focusPointY)
        if focusDistanceMeters.isFinite && focusDistanceMeters > 0 {
            try container.encode(focusDistanceMeters, forKey: .focusDistanceMeters)
        } else {
            try container.encodeNil(forKey: .focusDistanceMeters)
        }
        try container.encode(mapping, forKey: .mapping)
        try container.encode(colorProfileID, forKey: .colorProfileID)
    }

    func validate() throws {
        guard !lensID.isEmpty else {
            throw DraftError.invalidDraftMetadata("lensID must not be empty")
        }
        guard stop.isFinite && stop > 0 else {
            throw DraftError.invalidDraftMetadata("stop must be finite and positive")
        }
        guard focusPointX.isFinite && focusPointY.isFinite else {
            throw DraftError.invalidDraftMetadata("focusPoint must be finite")
        }
        guard focusDistanceMeters.isInfinite || (focusDistanceMeters.isFinite && focusDistanceMeters > 0) else {
            throw DraftError.invalidDraftMetadata("focusDistanceMeters must be positive or infinity")
        }
        guard !colorProfileID.isEmpty else {
            throw DraftError.invalidDraftMetadata("colorProfileID must not be empty")
        }
    }
}

/// Metadata stored in `draft.json` inside `Drafts/<uuid>/`.
public struct Draft: Identifiable, Codable, Sendable, Equatable {
    public static let currentSchemaVersion = 1

    public let version: Int
    public let id: UUID
    public let createdAt: Date
    public var updatedAt: Date
    public let sourceFileName: String
    public let sourceUTTypeIdentifier: String
    public let thumbnailFileName: String
    public var hasDepthCache: Bool
    public var settings: DraftSettings

    public init(
        version: Int = Draft.currentSchemaVersion,
        id: UUID,
        createdAt: Date,
        updatedAt: Date,
        sourceFileName: String,
        sourceUTTypeIdentifier: String,
        thumbnailFileName: String = DraftStore.thumbnailFileName,
        hasDepthCache: Bool = false,
        settings: DraftSettings
    ) {
        self.version = version
        self.id = id
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.sourceFileName = sourceFileName
        self.sourceUTTypeIdentifier = sourceUTTypeIdentifier
        self.thumbnailFileName = thumbnailFileName
        self.hasDepthCache = hasDepthCache
        self.settings = settings
    }

    func validate() throws {
        guard version == Self.currentSchemaVersion else {
            throw DraftError.invalidSchemaVersion(version)
        }
        guard Self.isSafeSingleFileName(sourceFileName) else {
            throw DraftError.invalidDraftMetadata("unsafe sourceFileName '\(sourceFileName)'")
        }
        guard Self.isSafeSingleFileName(thumbnailFileName) else {
            throw DraftError.invalidDraftMetadata("unsafe thumbnailFileName '\(thumbnailFileName)'")
        }
        guard !sourceUTTypeIdentifier.isEmpty else {
            throw DraftError.invalidDraftMetadata("sourceUTTypeIdentifier must not be empty")
        }
        try settings.validate()
    }

    static func isSafeSingleFileName(_ name: String) -> Bool {
        guard !name.isEmpty, name != ".", name != ".." else {
            return false
        }
        return !name.contains("/") && !name.contains("\\") && !name.contains("\0")
    }
}

/// Optional cached coarse Depth Pro 2 inverse-depth output (`depth.bin`) so reopening skips ML inference.
///
/// Binary layout (little-endian):
/// - `[0..<4]`: ASCII magic `"GWDC"`
/// - `[4..<8]`: `UInt32` version (`1`)
/// - `[8..<12]`: `UInt32` `modelWidth`
/// - `[12..<16]`: `UInt32` `modelHeight`
/// - `[16..<20]`: `UInt32` `fPxModel.bitPattern`
/// - `[20...]`: `modelWidth * modelHeight` IEEE-754 binary16 values (`2` bytes each)
public struct DraftDepthCache: Sendable, Equatable {
    public static let magic: [UInt8] = [0x47, 0x57, 0x44, 0x43] // "GWDC"
    public static let formatVersion: UInt32 = 1
    public static let headerByteCount = 20
    public static let maxModelDimension = 8192

    public let modelWidth: Int
    public let modelHeight: Int
    public let fPxModel: Float
    public let inverseDepthFloat16: Data

    public init(
        modelWidth: Int,
        modelHeight: Int,
        fPxModel: Float,
        inverseDepthFloat16: Data
    ) throws {
        guard modelWidth > 0, modelHeight > 0,
              modelWidth <= Self.maxModelDimension,
              modelHeight <= Self.maxModelDimension
        else {
            throw DraftError.invalidDepthCache("invalid model dimensions \(modelWidth)x\(modelHeight)")
        }
        guard fPxModel.isFinite && fPxModel > 0 else {
            throw DraftError.invalidDepthCache("fPxModel must be finite and positive")
        }
        let (pixelCount, overflow1) = modelWidth.multipliedReportingOverflow(by: modelHeight)
        let (expectedBytes, overflow2) = pixelCount.multipliedReportingOverflow(by: 2)
        guard !overflow1, !overflow2, inverseDepthFloat16.count == expectedBytes else {
            throw DraftError.invalidDepthCache(
                "payload size \(inverseDepthFloat16.count) does not match \(modelWidth)x\(modelHeight) float16"
            )
        }
        self.modelWidth = modelWidth
        self.modelHeight = modelHeight
        self.fPxModel = fPxModel
        self.inverseDepthFloat16 = inverseDepthFloat16
    }

    public init(
        modelWidth: Int,
        modelHeight: Int,
        fPxModel: Float,
        inverseDepthFloats: [Float]
    ) throws {
        guard modelWidth > 0, modelHeight > 0,
              modelWidth <= Self.maxModelDimension,
              modelHeight <= Self.maxModelDimension
        else {
            throw DraftError.invalidDepthCache("invalid model dimensions \(modelWidth)x\(modelHeight)")
        }
        let (pixelCount, overflow) = modelWidth.multipliedReportingOverflow(by: modelHeight)
        guard !overflow, inverseDepthFloats.count == pixelCount else {
            throw DraftError.invalidDepthCache(
                "float count \(inverseDepthFloats.count) does not match \(modelWidth)x\(modelHeight)"
            )
        }
        var data = Data(count: pixelCount * 2)
        data.withUnsafeMutableBytes { raw in
            let out = raw.bindMemory(to: UInt8.self)
            for i in 0..<pixelCount {
                let bits = Float16Codec.encode(inverseDepthFloats[i]).littleEndian
                out[i * 2] = UInt8(truncatingIfNeeded: bits)
                out[i * 2 + 1] = UInt8(truncatingIfNeeded: bits >> 8)
            }
        }
        try self.init(
            modelWidth: modelWidth,
            modelHeight: modelHeight,
            fPxModel: fPxModel,
            inverseDepthFloat16: data
        )
    }

    public func decodeInverseDepthFloats() -> [Float] {
        let count = modelWidth * modelHeight
        var values = [Float](repeating: 0, count: count)
        inverseDepthFloat16.withUnsafeBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            for i in 0..<count {
                let bits = UInt16(bytes[i * 2]) | (UInt16(bytes[i * 2 + 1]) << 8)
                values[i] = Float16Codec.decode(bits)
            }
        }
        return values
    }

    public func encode() -> Data {
        var data = Data(capacity: Self.headerByteCount + inverseDepthFloat16.count)
        data.append(contentsOf: Self.magic)
        appendUInt32LE(Self.formatVersion, to: &data)
        appendUInt32LE(UInt32(modelWidth), to: &data)
        appendUInt32LE(UInt32(modelHeight), to: &data)
        appendUInt32LE(fPxModel.bitPattern, to: &data)
        data.append(inverseDepthFloat16)
        return data
    }

    public static func decode(from data: Data) throws -> DraftDepthCache {
        guard data.count >= headerByteCount else {
            throw DraftError.invalidDepthCache("truncated header (\(data.count) bytes)")
        }
        let magicBytes = Array(data.prefix(4))
        guard magicBytes == magic else {
            throw DraftError.invalidDepthCache("unexpected magic bytes")
        }
        let version = readUInt32LE(from: data, offset: 4)
        guard version == formatVersion else {
            throw DraftError.invalidDepthCache("unsupported version \(version)")
        }
        let width = Int(readUInt32LE(from: data, offset: 8))
        let height = Int(readUInt32LE(from: data, offset: 12))
        let fPxBits = readUInt32LE(from: data, offset: 16)
        let fPxModel = Float(bitPattern: fPxBits)
        let payload = Data(data.dropFirst(headerByteCount))
        return try DraftDepthCache(
            modelWidth: width,
            modelHeight: height,
            fPxModel: fPxModel,
            inverseDepthFloat16: payload
        )
    }

    private func appendUInt32LE(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func readUInt32LE(from data: Data, offset: Int) -> UInt32 {
        let base = data.startIndex + offset
        let b0 = UInt32(data[base + 0])
        let b1 = UInt32(data[base + 1]) << 8
        let b2 = UInt32(data[base + 2]) << 16
        let b3 = UInt32(data[base + 3]) << 24
        return b0 | b1 | b2 | b3
    }
}

/// Summary of a draft folder on disk whose metadata, source file, or thumbnail is missing or unreadable.
public struct UnreadableDraft: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let updatedAt: Date
    public let metadata: Draft?
    public let reason: String

    public init(id: UUID, updatedAt: Date, metadata: Draft? = nil, reason: String) {
        self.id = id
        self.updatedAt = updatedAt
        self.metadata = metadata
        self.reason = reason
    }
}

/// One draft entry on disk: either a readable valid draft or an unreadable/corrupt draft folder.
public enum DraftEntry: Identifiable, Sendable, Equatable {
    case valid(Draft)
    case unreadable(UnreadableDraft)

    public var id: UUID {
        switch self {
        case .valid(let draft):
            return draft.id
        case .unreadable(let broken):
            return broken.id
        }
    }

    public var updatedAt: Date {
        switch self {
        case .valid(let draft):
            return draft.updatedAt
        case .unreadable(let broken):
            return broken.updatedAt
        }
    }

    public var draft: Draft? {
        switch self {
        case .valid(let draft):
            return draft
        case .unreadable(let broken):
            return broken.metadata
        }
    }

    public var isUnreadable: Bool {
        if case .unreadable = self {
            return true
        }
        return false
    }
}

/// Manages persistent photo editing drafts on disk under `rootURL/<uuid>/`.
///
/// Each draft directory contains:
/// - `draft.json` (metadata and settings)
/// - `source.<ext>` (original photo bytes exactly as loaded)
/// - `thumb.jpg` (rendered preview JPEG thumbnail)
/// - `depth.bin` (optional Float16 coarse inverse-depth cache)
///
/// Both creates and updates write the complete new version into a sibling `.tmp-*` directory and swap
/// directories atomically (`<id>` → `<id>.old`, `.tmp-*` → `<id>`, delete `.old`). Opening the store
/// recovers interrupted swaps and removes stray temp/old directories. Listing ignores temp/old folders
/// and never deletes anything; `list()` returns valid drafts, while `listEntries()` also surfaces
/// unreadable/corrupt folders computed at list time (never persisted). Drafts are deleted only when
/// `delete(id:)` is called explicitly. Directories are excluded from iCloud backup on Apple platforms.
public struct DraftStore: Sendable {
    public static let metadataFileName = "draft.json"
    public static let thumbnailFileName = "thumb.jpg"
    public static let depthCacheFileName = "depth.bin"
    static let tempPrefix = ".tmp-"
    static let backupSuffix = ".old"

    public let rootURL: URL

    public init(rootURL: URL) {
        self.rootURL = rootURL
        recoverLeftovers()
    }

    public func draftDirectoryURL(for id: UUID) -> URL {
        rootURL.appendingPathComponent(id.uuidString, isDirectory: true)
    }

    func backupDirectoryURL(for id: UUID) -> URL {
        rootURL.appendingPathComponent("\(id.uuidString)\(Self.backupSuffix)", isDirectory: true)
    }

    public func sourceURL(for draft: Draft) -> URL {
        draftDirectoryURL(for: draft.id).appendingPathComponent(draft.sourceFileName, isDirectory: false)
    }

    public func thumbnailURL(for draft: Draft) -> URL {
        draftDirectoryURL(for: draft.id).appendingPathComponent(draft.thumbnailFileName, isDirectory: false)
    }

    public func depthCacheURL(for id: UUID) -> URL {
        draftDirectoryURL(for: id).appendingPathComponent(Self.depthCacheFileName, isDirectory: false)
    }

    /// Recovers leftovers from any interrupted create/update swap:
    /// - If `<id>` is missing and `<id>.old` exists, restores `<id>.old` → `<id>`.
    /// - If both `<id>` and `<id>.old` exist, removes the leftover `<id>.old`.
    /// - Deletes stray `.tmp-*` staging directories/files.
    public func recoverLeftovers() {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: rootURL,
            includingPropertiesForKeys: nil,
            options: []
        ) else {
            return
        }

        for entry in entries {
            let name = entry.lastPathComponent
            if name.hasPrefix(Self.tempPrefix) {
                try? fm.removeItem(at: entry)
                continue
            }
            if name.hasSuffix(Self.backupSuffix) {
                let baseName = String(name.dropLast(Self.backupSuffix.count))
                guard let id = UUID(uuidString: baseName) else {
                    continue
                }
                let liveDir = draftDirectoryURL(for: id)
                if !fm.fileExists(atPath: liveDir.path) {
                    _ = posixRename(from: entry, to: liveDir)
                } else {
                    try? fm.removeItem(at: entry)
                }
            }
        }
    }

    /// Creates a new draft atomically (staged in a hidden temp folder then moved into place).
    @discardableResult
    public func create(
        id: UUID = UUID(),
        sourceData: Data,
        sourceExtension: String,
        sourceUTTypeIdentifier: String,
        settings: DraftSettings,
        thumbnailJPEG: Data,
        depthCache: DraftDepthCache? = nil,
        now: Date = Date()
    ) throws -> Draft {
        guard !sourceData.isEmpty else {
            throw DraftError.emptySourceData
        }
        return try createInternal(
            id: id,
            sourceExtension: sourceExtension,
            sourceUTTypeIdentifier: sourceUTTypeIdentifier,
            settings: settings,
            thumbnailJPEG: thumbnailJPEG,
            depthCache: depthCache,
            now: now,
            stageSource: { destinationURL in
                try sourceData.write(to: destinationURL)
            },
            onCommitted: nil
        )
    }

    /// Creates a new draft from a source file on disk without loading its bytes into memory.
    /// When `moveSource` is true, the source file is hard-linked (or copied across volumes) into the
    /// draft and removed once the draft is committed; when false, the source file is copied and kept.
    @discardableResult
    public func create(
        id: UUID = UUID(),
        sourceFileURL: URL,
        moveSource: Bool = false,
        sourceExtension: String,
        sourceUTTypeIdentifier: String,
        settings: DraftSettings,
        thumbnailJPEG: Data,
        depthCache: DraftDepthCache? = nil,
        now: Date = Date()
    ) throws -> Draft {
        guard isReadableNonEmptyRegularFile(sourceFileURL) else {
            throw DraftError.emptySourceData
        }
        return try createInternal(
            id: id,
            sourceExtension: sourceExtension,
            sourceUTTypeIdentifier: sourceUTTypeIdentifier,
            settings: settings,
            thumbnailJPEG: thumbnailJPEG,
            depthCache: depthCache,
            now: now,
            stageSource: { destinationURL in
                if moveSource {
                    try linkOrCopyFile(from: sourceFileURL, to: destinationURL)
                } else {
                    try FileManager.default.copyItem(at: sourceFileURL, to: destinationURL)
                }
            },
            onCommitted: moveSource ? {
                try? FileManager.default.removeItem(at: sourceFileURL)
            } : nil
        )
    }

    private func createInternal(
        id: UUID,
        sourceExtension: String,
        sourceUTTypeIdentifier: String,
        settings: DraftSettings,
        thumbnailJPEG: Data,
        depthCache: DraftDepthCache?,
        now: Date,
        stageSource: (URL) throws -> Void,
        onCommitted: (() -> Void)?
    ) throws -> Draft {
        guard !thumbnailJPEG.isEmpty else {
            throw DraftError.emptyThumbnailData
        }

        let sanitizedExt = Self.sanitizeExtension(sourceExtension)
        let sourceFileName = "source.\(sanitizedExt)"
        let draft = Draft(
            version: Draft.currentSchemaVersion,
            id: id,
            createdAt: now,
            updatedAt: now,
            sourceFileName: sourceFileName,
            sourceUTTypeIdentifier: sourceUTTypeIdentifier,
            thumbnailFileName: Self.thumbnailFileName,
            hasDepthCache: depthCache != nil,
            settings: settings
        )
        try draft.validate()

        try ensureRootDirectory()

        let fm = FileManager.default
        let stagingDir = rootURL.appendingPathComponent(
            "\(Self.tempPrefix)\(id.uuidString)-\(UUID().uuidString)",
            isDirectory: true
        )
        let finalDir = draftDirectoryURL(for: id)

        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        do {
            try stageSource(stagingDir.appendingPathComponent(sourceFileName))
            try thumbnailJPEG.write(to: stagingDir.appendingPathComponent(Self.thumbnailFileName))
            if let depthCache {
                try depthCache.encode().write(to: stagingDir.appendingPathComponent(Self.depthCacheFileName))
            }
            let jsonData = try Self.makeEncoder().encode(draft)
            try jsonData.write(to: stagingDir.appendingPathComponent(Self.metadataFileName))
            try excludeFromBackup(stagingDir)

            try fm.moveItem(at: stagingDir, to: finalDir)
        } catch {
            try? fm.removeItem(at: stagingDir)
            throw error
        }

        onCommitted?()
        return draft
    }

    /// Atomically updates an existing draft by staging a complete new directory (hard-linking or copying
    /// the immutable `source.<ext>` and preserved `depth.bin`) and swapping `<id>` → `<id>.old`,
    /// `.tmp-*` → `<id>`, then removing `<id>.old`.
    @discardableResult
    public func update(
        id: UUID,
        settings: DraftSettings,
        thumbnailJPEG: Data,
        depthCache: DraftDepthCache? = nil,
        now: Date = Date()
    ) throws -> Draft {
        try performUpdate(
            id: id,
            settings: settings,
            thumbnailJPEG: thumbnailJPEG,
            depthCache: depthCache,
            now: now,
            beforeSwap: nil
        )
    }

    @discardableResult
    func performUpdate(
        id: UUID,
        settings: DraftSettings,
        thumbnailJPEG: Data,
        depthCache: DraftDepthCache? = nil,
        now: Date = Date(),
        beforeSwap: ((URL) throws -> Void)? = nil
    ) throws -> Draft {
        guard !thumbnailJPEG.isEmpty else {
            throw DraftError.emptyThumbnailData
        }
        try settings.validate()

        let existing = try load(id: id)
        let finalDir = draftDirectoryURL(for: id)
        let backupDir = backupDirectoryURL(for: id)
        let fm = FileManager.default

        let existingSourceURL = finalDir.appendingPathComponent(existing.sourceFileName)
        let existingDepthURL = depthCacheURL(for: id)
        let preserveExistingDepth = (depthCache == nil) && isReadableNonEmptyRegularFile(existingDepthURL)
        let hasDepthCache = (depthCache != nil) || preserveExistingDepth

        var updated = existing
        updated.updatedAt = now
        updated.settings = settings
        updated.hasDepthCache = hasDepthCache
        try updated.validate()

        let jsonData = try Self.makeEncoder().encode(updated)
        let stagingDir = rootURL.appendingPathComponent(
            "\(Self.tempPrefix)\(id.uuidString)-\(UUID().uuidString)",
            isDirectory: true
        )

        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        do {
            try linkOrCopyFile(
                from: existingSourceURL,
                to: stagingDir.appendingPathComponent(existing.sourceFileName)
            )
            try thumbnailJPEG.write(to: stagingDir.appendingPathComponent(existing.thumbnailFileName))
            if let depthCache {
                try depthCache.encode().write(to: stagingDir.appendingPathComponent(Self.depthCacheFileName))
            } else if preserveExistingDepth {
                try linkOrCopyFile(
                    from: existingDepthURL,
                    to: stagingDir.appendingPathComponent(Self.depthCacheFileName)
                )
            }
            try jsonData.write(to: stagingDir.appendingPathComponent(Self.metadataFileName))
            try excludeFromBackup(stagingDir)
            try beforeSwap?(stagingDir)
        } catch {
            try? fm.removeItem(at: stagingDir)
            throw error
        }

        if fm.fileExists(atPath: backupDir.path) {
            do {
                try fm.removeItem(at: backupDir)
            } catch {
                try? fm.removeItem(at: stagingDir)
                throw error
            }
        }

        // Swap step 1: current -> <id>.old
        let moveOldCode = posixRename(from: finalDir, to: backupDir)
        if moveOldCode != 0 {
            try? fm.removeItem(at: stagingDir)
            throw DraftError.atomicReplaceFailed(moveOldCode)
        }

        // Swap step 2: staging -> <id> (rollback to <id>.old on failure)
        let moveNewCode = posixRename(from: stagingDir, to: finalDir)
        if moveNewCode != 0 {
            _ = posixRename(from: backupDir, to: finalDir)
            try? fm.removeItem(at: stagingDir)
            throw DraftError.atomicReplaceFailed(moveNewCode)
        }

        // Swap step 3: remove <id>.old (if interrupted before this, recoverLeftovers removes it on open)
        try? fm.removeItem(at: backupDir)

        return updated
    }

    /// Loads and validates a single draft by UUID directly from disk.
    public func load(id: UUID) throws -> Draft {
        let dir = draftDirectoryURL(for: id)
        guard (try? dir.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
            throw DraftError.draftNotFound(id)
        }
        return try loadFromDirectory(dir, expectedID: id)
    }

    /// Lists all draft folders on disk (both valid and unreadable), sorted newest-first by `updatedAt`.
    /// Ignores `.tmp-*` staging directories and `*.old` swap backups; never deletes any draft folder.
    public func listEntries() -> [DraftEntry] {
        var result = draftDirectories().map { item in
            inspectDirectory(item.url, expectedID: item.id)
        }

        result.sort { lhs, rhs in
            if lhs.updatedAt != rhs.updatedAt {
                return lhs.updatedAt > rhs.updatedAt
            }
            if let lDraft = lhs.draft, let rDraft = rhs.draft, lDraft.createdAt != rDraft.createdAt {
                return lDraft.createdAt > rDraft.createdAt
            }
            return lhs.id.uuidString < rhs.id.uuidString
        }
        return result
    }

    /// Returns the combined size on disk (in bytes) of all draft folders under `rootURL`
    /// (both valid and unreadable), ignoring `.tmp-*` staging and `*.old` backup directories.
    public func totalSizeBytes() -> Int64 {
        draftDirectories().reduce(into: Int64(0)) { total, item in
            total += Self.directorySizeBytes(at: item.url)
        }
    }

    /// Lists all valid drafts sorted newest-first by `updatedAt`.
    /// Corrupt, incomplete, temp, or `.old` directories are skipped without throwing.
    public func list() -> [Draft] {
        listEntries().compactMap { entry in
            if case .valid(let draft) = entry {
                return draft
            }
            return nil
        }
    }

    /// Returns the validated, readable source file URL for a draft without reading its bytes into memory.
    public func validatedSourceURL(for draft: Draft) throws -> URL {
        try draft.validate()
        let url = sourceURL(for: draft)
        guard isReadableNonEmptyRegularFile(url) else {
            throw DraftError.emptySourceData
        }
        return url
    }

    public func loadSourceData(for draft: Draft) throws -> Data {
        let url = try validatedSourceURL(for: draft)
        let data = try Data(contentsOf: url)
        guard !data.isEmpty else {
            throw DraftError.emptySourceData
        }
        return data
    }

    public func loadThumbnailData(for draft: Draft) throws -> Data {
        try draft.validate()
        let url = thumbnailURL(for: draft)
        guard isReadableNonEmptyRegularFile(url) else {
            throw DraftError.emptyThumbnailData
        }
        let data = try Data(contentsOf: url)
        guard !data.isEmpty else {
            throw DraftError.emptyThumbnailData
        }
        return data
    }

    /// Reads and validates optional `depth.bin`. Returns `nil` when missing or unreadable so callers recompute.
    public func loadDepthCache(for draft: Draft) -> DraftDepthCache? {
        let url = depthCacheURL(for: draft.id)
        guard let data = try? Data(contentsOf: url) else {
            return nil
        }
        return try? DraftDepthCache.decode(from: data)
    }

    /// Deletes a draft folder by UUID (including unreadable/partial drafts and any leftover `.old`). No-op if already absent.
    public func delete(id: UUID) throws {
        let fm = FileManager.default
        let dir = draftDirectoryURL(for: id)
        if fm.fileExists(atPath: dir.path) {
            try fm.removeItem(at: dir)
        }
        let backup = backupDirectoryURL(for: id)
        if fm.fileExists(atPath: backup.path) {
            try fm.removeItem(at: backup)
        }
    }

    // MARK: - Helpers

    private func draftDirectories() -> [(id: UUID, url: URL)] {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: rootURL,
            includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey],
            options: []
        ) else {
            return []
        }

        var result: [(id: UUID, url: URL)] = []
        for entry in entries {
            let name = entry.lastPathComponent
            if name.hasPrefix(".") || name.hasSuffix(Self.backupSuffix) {
                continue
            }
            guard (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                  let folderUUID = UUID(uuidString: name)
            else {
                continue
            }
            result.append((id: folderUUID, url: entry))
        }
        return result
    }

    private static func directorySizeBytes(at directoryURL: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: directoryURL,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey],
            options: []
        ) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(
                forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]
            ),
                  values.isRegularFile == true,
                  values.isSymbolicLink != true,
                  let size = values.fileSize,
                  size > 0
            else {
                continue
            }
            total += Int64(size)
        }
        return total
    }

    private func inspectDirectory(_ directoryURL: URL, expectedID: UUID) -> DraftEntry {
        let metadataURL = directoryURL.appendingPathComponent(Self.metadataFileName)
        let draft: Draft
        do {
            let data = try Data(contentsOf: metadataURL)
            draft = try Self.makeDecoder().decode(Draft.self, from: data)
            try draft.validate()
            guard draft.id == expectedID else {
                throw DraftError.invalidDraftMetadata("draft id does not match folder name")
            }
        } catch {
            let modDate = (try? directoryURL.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate)
                ?? Date.distantPast
            return .unreadable(
                UnreadableDraft(
                    id: expectedID,
                    updatedAt: modDate,
                    metadata: nil,
                    reason: error.localizedDescription
                )
            )
        }

        let sourcePath = directoryURL.appendingPathComponent(draft.sourceFileName)
        guard isReadableNonEmptyRegularFile(sourcePath) else {
            return .unreadable(
                UnreadableDraft(
                    id: expectedID,
                    updatedAt: draft.updatedAt,
                    metadata: draft,
                    reason: "Missing or unreadable source file \(draft.sourceFileName)."
                )
            )
        }

        let thumbPath = directoryURL.appendingPathComponent(draft.thumbnailFileName)
        guard isReadableNonEmptyRegularFile(thumbPath) else {
            return .unreadable(
                UnreadableDraft(
                    id: expectedID,
                    updatedAt: draft.updatedAt,
                    metadata: draft,
                    reason: "Missing or unreadable thumbnail file \(draft.thumbnailFileName)."
                )
            )
        }

        return .valid(draft)
    }

    private func loadFromDirectory(_ directoryURL: URL, expectedID: UUID) throws -> Draft {
        let metadataURL = directoryURL.appendingPathComponent(Self.metadataFileName)
        let data = try Data(contentsOf: metadataURL)
        let draft = try Self.makeDecoder().decode(Draft.self, from: data)
        try draft.validate()
        guard draft.id == expectedID else {
            throw DraftError.invalidDraftMetadata("draft id does not match folder name")
        }

        let sourcePath = directoryURL.appendingPathComponent(draft.sourceFileName)
        let thumbPath = directoryURL.appendingPathComponent(draft.thumbnailFileName)
        guard isReadableNonEmptyRegularFile(sourcePath) else {
            throw DraftError.invalidDraftMetadata("missing or unreadable source file \(draft.sourceFileName)")
        }
        guard isReadableNonEmptyRegularFile(thumbPath) else {
            throw DraftError.invalidDraftMetadata("missing or unreadable thumbnail file \(draft.thumbnailFileName)")
        }

        return draft
    }

    private func isReadableNonEmptyRegularFile(_ url: URL) -> Bool {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]),
              values.isRegularFile == true,
              values.isSymbolicLink != true,
              let size = values.fileSize,
              size > 0,
              FileManager.default.isReadableFile(atPath: url.path)
        else {
            return false
        }
        return true
    }

    private func linkOrCopyFile(from sourceURL: URL, to destinationURL: URL) throws {
        let result = sourceURL.path.withCString { srcPtr in
            destinationURL.path.withCString { dstPtr in
                link(srcPtr, dstPtr)
            }
        }
        if result == 0 {
            return
        }
        try FileManager.default.copyItem(at: sourceURL, to: destinationURL)
    }

    private func posixRename(from sourceURL: URL, to destinationURL: URL) -> Int32 {
        let rc = sourceURL.path.withCString { srcPtr in
            destinationURL.path.withCString { dstPtr in
                rename(srcPtr, dstPtr)
            }
        }
        return rc == 0 ? 0 : errno
    }

    private func ensureRootDirectory() throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: rootURL.path) {
            try fm.createDirectory(at: rootURL, withIntermediateDirectories: true)
        }
        try excludeFromBackup(rootURL)
    }

    private func excludeFromBackup(_ url: URL) throws {
        #if os(iOS) || os(macOS) || os(tvOS) || os(watchOS) || os(visionOS)
        var mutableURL = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try mutableURL.setResourceValues(values)
        #else
        _ = url
        #endif
    }

    private static func sanitizeExtension(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: CharacterSet(charactersIn: ". \t\r\n")).lowercased()
        let allowed = trimmed.filter { $0.isASCII && ($0.isLetter || $0.isNumber) }
        return allowed.isEmpty ? "dat" : String(allowed.prefix(12))
    }

    private static func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .custom { date, encoder in
            var container = encoder.singleValueContainer()
            let formatted = date.formatted(Date.ISO8601FormatStyle(includingFractionalSeconds: true))
            try container.encode(formatted)
        }
        return encoder
    }

    private static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { decoder in
            let container = try decoder.singleValueContainer()
            let text = try container.decode(String.self)
            if let date = try? Date.ISO8601FormatStyle(includingFractionalSeconds: true).parse(text) {
                return date
            }
            if let date = try? Date.ISO8601FormatStyle(includingFractionalSeconds: false).parse(text) {
                return date
            }
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Invalid ISO-8601 date string: \(text)"
            )
        }
        return decoder
    }
}
