import Foundation
import Testing
@testable import GlassworkCore

@Suite("DraftStore")
struct DraftStoreTests {
    private func makeTempRoot() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glasswork-drafts-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func sampleSettings(
        lensID: String = "summilux-35",
        stop: Float = 2.8,
        focusPointX: Double = 0.42,
        focusPointY: Double = 0.61,
        focusDistanceMeters: Float = 2.35,
        mapping: DistanceMapping = .equivalentMagnification,
        colorProfileID: String = "leica-standard"
    ) -> DraftSettings {
        DraftSettings(
            lensID: lensID,
            stop: stop,
            focusPointX: focusPointX,
            focusPointY: focusPointY,
            focusDistanceMeters: focusDistanceMeters,
            mapping: mapping,
            colorProfileID: colorProfileID
        )
    }

    @Test("Round trip preserves exact source bytes, settings, infinity focus, thumbnail, and depth cache")
    func roundTripWithDepthCacheAndInfinity() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)

        let sourceBytes = Data((0..<4096).map { UInt8(($0 * 37 + 11) & 0xFF) })
        let thumbBytes = Data([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0xFF, 0xD9])
        let depthValues: [Float] = [0.05, 0.25, 0.5, 1.25, 2.5, 0.0]
        let depthCache = try DraftDepthCache(
            modelWidth: 3,
            modelHeight: 2,
            fPxModel: 614.5,
            inverseDepthFloats: depthValues
        )

        let createdTime = Date(timeIntervalSince1970: 1_765_000_000.125)
        let settings = sampleSettings(
            lensID: "nikkor-85",
            stop: 2.0,
            focusPointX: 0.33,
            focusPointY: 0.77,
            focusDistanceMeters: 3.15,
            mapping: .realDistance,
            colorProfileID: "leica-mono"
        )

        let created = try store.create(
            sourceData: sourceBytes,
            sourceExtension: "DNG",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: settings,
            thumbnailJPEG: thumbBytes,
            depthCache: depthCache,
            now: createdTime
        )

        // Check expected directory layout on disk
        let draftDir = store.draftDirectoryURL(for: created.id)
        let fm = FileManager.default
        #expect(fm.fileExists(atPath: draftDir.appendingPathComponent("draft.json").path))
        #expect(fm.fileExists(atPath: draftDir.appendingPathComponent("source.dng").path))
        #expect(fm.fileExists(atPath: draftDir.appendingPathComponent("thumb.jpg").path))
        #expect(fm.fileExists(atPath: draftDir.appendingPathComponent("depth.bin").path))

        let listed = store.list()
        #expect(listed.count == 1)
        let loaded = try #require(listed.first)
        #expect(loaded.id == created.id)
        #expect(loaded.version == Draft.currentSchemaVersion)
        #expect(loaded.sourceFileName == "source.dng")
        #expect(loaded.sourceUTTypeIdentifier == "com.adobe.raw-image")
        #expect(loaded.thumbnailFileName == "thumb.jpg")
        #expect(loaded.hasDepthCache == true)
        #expect(loaded.settings == settings)
        #expect(abs(loaded.createdAt.timeIntervalSince(createdTime)) < 0.002)
        #expect(abs(loaded.updatedAt.timeIntervalSince(createdTime)) < 0.002)

        #expect(try store.loadSourceData(for: loaded) == sourceBytes)
        #expect(try store.loadThumbnailData(for: loaded) == thumbBytes)

        let loadedDepth = try #require(store.loadDepthCache(for: loaded))
        #expect(loadedDepth.modelWidth == 3)
        #expect(loadedDepth.modelHeight == 2)
        #expect(loadedDepth.fPxModel == 614.5)
        let decodedFloats = loadedDepth.decodeInverseDepthFloats()
        #expect(decodedFloats.count == depthValues.count)
        for i in 0..<depthValues.count {
            #expect(abs(decodedFloats[i] - depthValues[i]) < 1e-3)
        }

        // Infinity focus distance encodes/decodes cleanly without JSON errors
        let infSettings = sampleSettings(focusDistanceMeters: .infinity)
        let infDraft = try store.create(
            sourceData: Data("heic-bytes".utf8),
            sourceExtension: "../heic",
            sourceUTTypeIdentifier: "public.heic",
            settings: infSettings,
            thumbnailJPEG: thumbBytes,
            now: createdTime.addingTimeInterval(10)
        )
        let reloadedInf = try store.load(id: infDraft.id)
        #expect(reloadedInf.sourceFileName == "source.heic")
        #expect(reloadedInf.settings.focusDistanceMeters.isInfinite)
    }

    @Test("Update keeps the draft id, createdAt, and original source bytes while updating settings and thumb")
    func updateKeepsIDAndSource() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)

        let originalSource = Data("original-proraw-bytes-immutable".utf8)
        let thumbV1 = Data("thumb-v1".utf8)
        let thumbV2 = Data("thumb-v2-updated".utf8)
        let t0 = Date(timeIntervalSince1970: 1_765_000_100.0)
        let t1 = Date(timeIntervalSince1970: 1_765_000_250.5)

        let created = try store.create(
            sourceData: originalSource,
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: sampleSettings(lensID: "summilux-35", stop: 2.8, colorProfileID: "leica-standard"),
            thumbnailJPEG: thumbV1,
            now: t0
        )

        let updatedSettings = sampleSettings(
            lensID: "biotar-58",
            stop: 2.0,
            focusPointX: 0.72,
            focusPointY: 0.28,
            focusDistanceMeters: 1.45,
            mapping: .realDistance,
            colorProfileID: "native"
        )
        let newDepth = try DraftDepthCache(
            modelWidth: 2,
            modelHeight: 2,
            fPxModel: 500.0,
            inverseDepthFloats: [0.2, 0.4, 0.6, 0.8]
        )

        let updated = try store.update(
            id: created.id,
            settings: updatedSettings,
            thumbnailJPEG: thumbV2,
            depthCache: newDepth,
            now: t1
        )

        #expect(updated.id == created.id)
        #expect(updated.sourceFileName == created.sourceFileName)
        #expect(updated.sourceUTTypeIdentifier == created.sourceUTTypeIdentifier)
        #expect(abs(updated.createdAt.timeIntervalSince(t0)) < 0.002)
        #expect(abs(updated.updatedAt.timeIntervalSince(t1)) < 0.002)
        #expect(updated.settings == updatedSettings)
        #expect(updated.hasDepthCache == true)

        let listed = store.list()
        #expect(listed.count == 1)
        let reloaded = try #require(listed.first)
        #expect(reloaded.id == created.id)
        #expect(reloaded.settings == updatedSettings)
        #expect(try store.loadSourceData(for: reloaded) == originalSource)
        #expect(try store.loadThumbnailData(for: reloaded) == thumbV2)
        #expect(store.loadDepthCache(for: reloaded) == newDepth)

        // Updating with depthCache: nil retains existing depth.bin on disk
        let t2 = t1.addingTimeInterval(30)
        let updatedAgain = try store.update(
            id: created.id,
            settings: sampleSettings(lensID: "planar-50", stop: 4.0),
            thumbnailJPEG: thumbV1,
            depthCache: nil,
            now: t2
        )
        #expect(updatedAgain.hasDepthCache == true)
        #expect(store.loadDepthCache(for: updatedAgain) == newDepth)
    }

    @Test("Corrupt or partial drafts are skipped safely and remain removable")
    func corruptDraftsSkippedAndRemovable() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)
        let fm = FileManager.default

        let valid = try store.create(
            sourceData: Data("good-photo".utf8),
            sourceExtension: "jpg",
            sourceUTTypeIdentifier: "public.jpeg",
            settings: sampleSettings(),
            thumbnailJPEG: Data("good-thumb".utf8)
        )

        // 1. Corrupt draft.json
        let badJSONID = UUID()
        let badJSONDir = store.draftDirectoryURL(for: badJSONID)
        try fm.createDirectory(at: badJSONDir, withIntermediateDirectories: true)
        try Data("{not valid json".utf8).write(to: badJSONDir.appendingPathComponent("draft.json"))
        try Data("src".utf8).write(to: badJSONDir.appendingPathComponent("source.jpg"))
        try Data("thumb".utf8).write(to: badJSONDir.appendingPathComponent("thumb.jpg"))

        // 2. Partial draft missing source file
        let missingSourceID = UUID()
        let missingSourceDir = store.draftDirectoryURL(for: missingSourceID)
        try fm.createDirectory(at: missingSourceDir, withIntermediateDirectories: true)
        let validJSON = try Data(contentsOf: store.draftDirectoryURL(for: valid.id).appendingPathComponent("draft.json"))
        let patchedJSON = String(decoding: validJSON, as: UTF8.self)
            .replacingOccurrences(of: valid.id.uuidString, with: missingSourceID.uuidString)
        try Data(patchedJSON.utf8).write(to: missingSourceDir.appendingPathComponent("draft.json"))
        try Data("thumb".utf8).write(to: missingSourceDir.appendingPathComponent("thumb.jpg"))

        // 3. Partial draft missing thumb.jpg
        let missingThumbID = UUID()
        let missingThumbDir = store.draftDirectoryURL(for: missingThumbID)
        try fm.createDirectory(at: missingThumbDir, withIntermediateDirectories: true)
        let patchedThumbJSON = String(decoding: validJSON, as: UTF8.self)
            .replacingOccurrences(of: valid.id.uuidString, with: missingThumbID.uuidString)
        try Data(patchedThumbJSON.utf8).write(to: missingThumbDir.appendingPathComponent("draft.json"))
        try Data("src".utf8).write(to: missingThumbDir.appendingPathComponent("source.jpg"))

        // 4. Hidden temp staging dir (simulating interrupted write)
        let tempDir = root.appendingPathComponent(".tmp-interrupted-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        try Data("partial".utf8).write(to: tempDir.appendingPathComponent("source.dng"))

        // 5. Corrupt depth.bin inside an otherwise valid draft returns nil (recompute fallback)
        try Data("corrupt-depth".utf8).write(to: store.depthCacheURL(for: valid.id))

        let listed = store.list()
        #expect(listed.map(\.id) == [valid.id])
        #expect(store.loadDepthCache(for: valid) == nil)

        // Corrupt folders are still removable via delete(id:)
        try store.delete(id: badJSONID)
        #expect(!fm.fileExists(atPath: badJSONDir.path))
        try store.delete(id: missingSourceID)
        #expect(!fm.fileExists(atPath: missingSourceDir.path))
    }

    @Test("Delete removes the draft folder completely and is idempotent")
    func deleteRemovesFolder() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)

        let created = try store.create(
            sourceData: Data("photo".utf8),
            sourceExtension: "png",
            sourceUTTypeIdentifier: "public.png",
            settings: sampleSettings(),
            thumbnailJPEG: Data("thumb".utf8)
        )
        let dir = store.draftDirectoryURL(for: created.id)
        #expect(FileManager.default.fileExists(atPath: dir.path))
        #expect(store.list().count == 1)

        try store.delete(id: created.id)
        #expect(!FileManager.default.fileExists(atPath: dir.path))
        #expect(store.list().isEmpty)

        // Second delete is a safe no-op
        try store.delete(id: created.id)
    }

    @Test("Listing a missing root returns empty and validation rejects bad schema/depth cache")
    func missingRootAndValidationErrors() throws {
        let missingRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("glasswork-missing-\(UUID().uuidString)", isDirectory: true)
        let store = DraftStore(rootURL: missingRoot)
        #expect(store.list().isEmpty)

        // DraftDepthCache rejects bad magic, wrong version, truncated payload, non-positive fPx
        #expect(throws: DraftError.self) {
            _ = try DraftDepthCache.decode(from: Data("short".utf8))
        }
        #expect(throws: DraftError.self) {
            _ = try DraftDepthCache.decode(from: Data(repeating: 0, count: 32))
        }
        #expect(throws: DraftError.self) {
            _ = try DraftDepthCache(modelWidth: 2, modelHeight: 2, fPxModel: 0, inverseDepthFloats: [1, 1, 1, 1])
        }
        let validCache = try DraftDepthCache(modelWidth: 2, modelHeight: 2, fPxModel: 500, inverseDepthFloats: [0.5, 1, 1.5, 2])
        var truncated = validCache.encode()
        truncated.removeLast()
        #expect(throws: DraftError.self) {
            _ = try DraftDepthCache.decode(from: truncated)
        }

        // Unsupported draft schema version and folder/id mismatch are skipped by list()
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let populatedStore = DraftStore(rootURL: root)
        let good = try populatedStore.create(
            sourceData: Data("src".utf8),
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: sampleSettings(),
            thumbnailJPEG: Data("jpg".utf8)
        )
        let badVerID = UUID()
        let badVerDir = populatedStore.draftDirectoryURL(for: badVerID)
        try FileManager.default.createDirectory(at: badVerDir, withIntermediateDirectories: true)
        let goodJSON = String(
            decoding: try Data(contentsOf: populatedStore.draftDirectoryURL(for: good.id).appendingPathComponent("draft.json")),
            as: UTF8.self
        )
        let badVerJSON = goodJSON
            .replacingOccurrences(of: good.id.uuidString, with: badVerID.uuidString)
            .replacingOccurrences(of: "\"version\" : 1", with: "\"version\" : 99")
        try Data(badVerJSON.utf8).write(to: badVerDir.appendingPathComponent("draft.json"))
        try Data("src".utf8).write(to: badVerDir.appendingPathComponent("source.dng"))
        try Data("jpg".utf8).write(to: badVerDir.appendingPathComponent("thumb.jpg"))

        let mismatchID = UUID()
        let mismatchDir = populatedStore.draftDirectoryURL(for: mismatchID)
        try FileManager.default.createDirectory(at: mismatchDir, withIntermediateDirectories: true)
        try Data(goodJSON.utf8).write(to: mismatchDir.appendingPathComponent("draft.json")) // keeps good.id inside mismatchID folder
        try Data("src".utf8).write(to: mismatchDir.appendingPathComponent("source.dng"))
        try Data("jpg".utf8).write(to: mismatchDir.appendingPathComponent("thumb.jpg"))

        #expect(populatedStore.list().map(\.id) == [good.id])
    }

    @Test("Atomic update: failed staging or failed swap leaves old version intact with no leftover temp/old dirs")
    func atomicUpdateFailureLeavesOldVersionIntact() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)
        let fm = FileManager.default

        let originalSource = Data("original-source-bytes".utf8)
        let thumbV1 = Data("thumb-v1".utf8)
        let thumbV2 = Data("thumb-v2".utf8)
        let depthV1 = try DraftDepthCache(
            modelWidth: 2,
            modelHeight: 2,
            fPxModel: 512.0,
            inverseDepthFloats: [0.25, 0.5, 0.75, 1.0]
        )
        let depthV2 = try DraftDepthCache(
            modelWidth: 2,
            modelHeight: 2,
            fPxModel: 600.0,
            inverseDepthFloats: [1.0, 2.0, 3.0, 4.0]
        )
        let t0 = Date(timeIntervalSince1970: 1_765_002_000.0)
        let t1 = t0.addingTimeInterval(60)
        let settingsV1 = sampleSettings(lensID: "summilux-35", stop: 2.8, colorProfileID: "leica-standard")
        let settingsV2 = sampleSettings(lensID: "nikkor-85", stop: 1.4, colorProfileID: "leica-mono")

        let created = try store.create(
            sourceData: originalSource,
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: settingsV1,
            thumbnailJPEG: thumbV1,
            depthCache: depthV1,
            now: t0
        )

        enum SimulatedFailure: Error { case diskFull }

        // 1. Failure after staging files but before swap
        #expect(throws: SimulatedFailure.self) {
            _ = try store.performUpdate(
                id: created.id,
                settings: settingsV2,
                thumbnailJPEG: thumbV2,
                depthCache: depthV2,
                now: t1,
                beforeSwap: { _ in
                    throw SimulatedFailure.diskFull
                }
            )
        }

        let afterStagingFailure = try store.load(id: created.id)
        #expect(afterStagingFailure.settings == settingsV1)
        #expect(try store.loadSourceData(for: afterStagingFailure) == originalSource)
        #expect(try store.loadThumbnailData(for: afterStagingFailure) == thumbV1)
        #expect(store.loadDepthCache(for: afterStagingFailure) == depthV1)
        let entriesAfterStaging = try fm.contentsOfDirectory(atPath: root.path)
        #expect(entriesAfterStaging == [created.id.uuidString])

        // 2. Failure during swap step 2 (staging removed before rename into finalDir) triggers rollback from .old
        #expect(throws: DraftError.self) {
            _ = try store.performUpdate(
                id: created.id,
                settings: settingsV2,
                thumbnailJPEG: thumbV2,
                depthCache: depthV2,
                now: t1,
                beforeSwap: { stagingDir in
                    try fm.removeItem(at: stagingDir)
                }
            )
        }

        let afterSwapFailure = try store.load(id: created.id)
        #expect(afterSwapFailure.settings == settingsV1)
        #expect(try store.loadSourceData(for: afterSwapFailure) == originalSource)
        #expect(try store.loadThumbnailData(for: afterSwapFailure) == thumbV1)
        #expect(store.loadDepthCache(for: afterSwapFailure) == depthV1)
        let entriesAfterSwapFailure = try fm.contentsOfDirectory(atPath: root.path)
        #expect(entriesAfterSwapFailure == [created.id.uuidString])
    }

    @Test("Interrupted swap recovery restores missing <id> from <id>.old, cleans stray temp/old dirs, and listing ignores temp/old")
    func interruptedSwapRecoveryOnStoreOpen() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let fm = FileManager.default
        let store = DraftStore(rootURL: root)

        let t0 = Date(timeIntervalSince1970: 1_765_003_000.0)
        let t1 = t0.addingTimeInterval(45)

        // Draft A: simulate crash after rename(<id> -> <id>.old), before rename(.tmp -> <id>)
        let draftA = try store.create(
            sourceData: Data("source-A".utf8),
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: sampleSettings(lensID: "summilux-35", stop: 2.8),
            thumbnailJPEG: Data("thumb-A".utf8),
            now: t0
        )
        let dirA = store.draftDirectoryURL(for: draftA.id)
        let oldDirA = store.backupDirectoryURL(for: draftA.id)
        try fm.moveItem(at: dirA, to: oldDirA)

        // Draft B: simulate crash after rename(.tmp -> <id>), before deleting <id>.old
        let draftB = try store.create(
            sourceData: Data("source-B".utf8),
            sourceExtension: "heic",
            sourceUTTypeIdentifier: "public.heic",
            settings: sampleSettings(lensID: "planar-50", stop: 2.0),
            thumbnailJPEG: Data("thumb-B-v1".utf8),
            now: t0
        )
        let oldDirB = store.backupDirectoryURL(for: draftB.id)
        try fm.copyItem(at: store.draftDirectoryURL(for: draftB.id), to: oldDirB)
        let updatedBSettings = sampleSettings(lensID: "biotar-58", stop: 4.0)
        _ = try store.update(
            id: draftB.id,
            settings: updatedBSettings,
            thumbnailJPEG: Data("thumb-B-v2".utf8),
            now: t1
        )
        // Recreate stale <id>.old after update to simulate crash before step 3 cleanup
        try fm.createDirectory(at: oldDirB, withIntermediateDirectories: true)
        try Data("stale-old".utf8).write(to: oldDirB.appendingPathComponent("draft.json"))

        // Stray .tmp-* directory
        let strayTmp = root.appendingPathComponent(".tmp-\(draftA.id.uuidString)-stray", isDirectory: true)
        try fm.createDirectory(at: strayTmp, withIntermediateDirectories: true)
        try Data("partial".utf8).write(to: strayTmp.appendingPathComponent("thumb.jpg"))

        // Before reopening, listing on existing store ignores .tmp-* and *.old
        #expect(store.list().map(\.id) == [draftB.id])
        #expect(store.listEntries().map(\.id) == [draftB.id])

        // Reopening store recovers draft A from <id>.old, keeps v2 of draft B, and deletes .old and .tmp-*
        let reopened = DraftStore(rootURL: root)
        let listed = reopened.list()
        #expect(Set(listed.map(\.id)) == Set([draftA.id, draftB.id]))

        let restoredA = try reopened.load(id: draftA.id)
        #expect(restoredA.settings == draftA.settings)
        #expect(try reopened.loadSourceData(for: restoredA) == Data("source-A".utf8))
        #expect(try reopened.loadThumbnailData(for: restoredA) == Data("thumb-A".utf8))

        let keptB = try reopened.load(id: draftB.id)
        #expect(keptB.settings == updatedBSettings)
        #expect(try reopened.loadThumbnailData(for: keptB) == Data("thumb-B-v2".utf8))

        let remainingNames = Set(try fm.contentsOfDirectory(atPath: root.path))
        #expect(remainingNames == Set([draftA.id.uuidString, draftB.id.uuidString]))
    }

    @Test("Create from sourceFileURL moves or copies without reading source bytes into memory")
    func createFromSourceFileURL() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)
        let fm = FileManager.default

        let spoolDir = root.appendingPathComponent("spool", isDirectory: true)
        try fm.createDirectory(at: spoolDir, withIntermediateDirectories: true)

        let payload = Data("proraw-file-bytes-12345".utf8)
        let spoolFile = spoolDir.appendingPathComponent("captured.dng")
        try payload.write(to: spoolFile)

        let movedDraft = try store.create(
            sourceFileURL: spoolFile,
            moveSource: true,
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: sampleSettings(),
            thumbnailJPEG: Data("thumb".utf8)
        )
        #expect(!fm.fileExists(atPath: spoolFile.path))
        let validatedURL = try store.validatedSourceURL(for: movedDraft)
        #expect(try Data(contentsOf: validatedURL) == payload)

        // With moveSource: false, original file stays intact
        let fixtureFile = spoolDir.appendingPathComponent("fixture.heic")
        let fixtureBytes = Data("heic-fixture-bytes".utf8)
        try fixtureBytes.write(to: fixtureFile)
        let copiedDraft = try store.create(
            sourceFileURL: fixtureFile,
            moveSource: false,
            sourceExtension: "heic",
            sourceUTTypeIdentifier: "public.heic",
            settings: sampleSettings(),
            thumbnailJPEG: Data("thumb".utf8)
        )
        #expect(fm.fileExists(atPath: fixtureFile.path))
        #expect(try store.loadSourceData(for: copiedDraft) == fixtureBytes)
    }

    @Test("Broken drafts are surfaced as unreadable entries without auto-deleting and remain removable on explicit delete")
    func brokenDraftsSurfacedAsUnreadableWithoutDeleting() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)
        let fm = FileManager.default

        let valid = try store.create(
            sourceData: Data("valid-source".utf8),
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: sampleSettings(),
            thumbnailJPEG: Data("valid-thumb".utf8)
        )

        // 1. Draft with missing source file (valid draft.json)
        let missingSource = try store.create(
            sourceData: Data("will-delete-source".utf8),
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: sampleSettings(lensID: "planar-50", stop: 2.0),
            thumbnailJPEG: Data("thumb".utf8)
        )
        try fm.removeItem(at: store.sourceURL(for: missingSource))

        // 2. Draft with empty thumbnail file (valid draft.json)
        let emptyThumb = try store.create(
            sourceData: Data("source".utf8),
            sourceExtension: "heic",
            sourceUTTypeIdentifier: "public.heic",
            settings: sampleSettings(lensID: "biotar-58", stop: 2.8),
            thumbnailJPEG: Data("thumb".utf8)
        )
        try Data().write(to: store.thumbnailURL(for: emptyThumb))

        // 3. Draft with corrupt draft.json
        let corruptJSONID = UUID()
        let corruptJSONDir = store.draftDirectoryURL(for: corruptJSONID)
        try fm.createDirectory(at: corruptJSONDir, withIntermediateDirectories: true)
        try Data("{broken".utf8).write(to: corruptJSONDir.appendingPathComponent("draft.json"))
        try Data("src".utf8).write(to: corruptJSONDir.appendingPathComponent("source.jpg"))
        try Data("thumb".utf8).write(to: corruptJSONDir.appendingPathComponent("thumb.jpg"))

        // list() still returns only valid drafts
        #expect(store.list().map(\.id) == [valid.id])

        // listEntries() surfaces valid + all 3 unreadable drafts, without deleting any of them
        let entries = store.listEntries()
        #expect(entries.count == 4)

        let byID = Dictionary(uniqueKeysWithValues: entries.map { ($0.id, $0) })
        if case .valid(let v) = byID[valid.id] {
            #expect(v.id == valid.id)
        } else {
            Issue.record("Expected valid draft entry")
        }

        if case .unreadable(let brokenSrc) = byID[missingSource.id] {
            #expect(brokenSrc.metadata?.id == missingSource.id)
            #expect(!brokenSrc.reason.isEmpty)
        } else {
            Issue.record("Expected unreadable entry for missing source")
        }

        if case .unreadable(let brokenThumb) = byID[emptyThumb.id] {
            #expect(brokenThumb.metadata?.id == emptyThumb.id)
            #expect(!brokenThumb.reason.isEmpty)
        } else {
            Issue.record("Expected unreadable entry for empty thumbnail")
        }

        if case .unreadable(let brokenJSON) = byID[corruptJSONID] {
            #expect(brokenJSON.metadata == nil)
            #expect(!brokenJSON.reason.isEmpty)
        } else {
            Issue.record("Expected unreadable entry for corrupt json")
        }

        // Verify none of the broken folders were deleted by listing
        #expect(fm.fileExists(atPath: store.draftDirectoryURL(for: missingSource.id).path))
        #expect(fm.fileExists(atPath: store.draftDirectoryURL(for: emptyThumb.id).path))
        #expect(fm.fileExists(atPath: corruptJSONDir.path))

        // Explicit user delete removes each broken draft cleanly
        try store.delete(id: missingSource.id)
        try store.delete(id: emptyThumb.id)
        try store.delete(id: corruptJSONID)
        #expect(store.listEntries().map(\.id) == [valid.id])
    }

    @Test("Listing never deletes anything and drafts are never auto-pruned")
    func listingNeverDeletesAnything() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)
        let fm = FileManager.default
        let base = Date(timeIntervalSince1970: 1_765_004_000.0)
        let src = Data("src-bytes".utf8)
        let thumb = Data("thumb-bytes".utf8)

        // Create 35 drafts to verify there is no 30-draft cap or automatic pruning
        var validIDs: [UUID] = []
        for i in 0..<35 {
            let draft = try store.create(
                sourceData: src,
                sourceExtension: "heic",
                sourceUTTypeIdentifier: "public.heic",
                settings: sampleSettings(),
                thumbnailJPEG: thumb,
                now: base.addingTimeInterval(Double(i))
            )
            validIDs.append(draft.id)
        }

        // Create corrupt draft folders (corrupt JSON and missing draft.json)
        let corruptID = UUID()
        let corruptDir = store.draftDirectoryURL(for: corruptID)
        try fm.createDirectory(at: corruptDir, withIntermediateDirectories: true)
        let corruptJSONFile = corruptDir.appendingPathComponent("draft.json")
        let corruptSourceFile = corruptDir.appendingPathComponent("source.dng")
        try Data("{corrupt".utf8).write(to: corruptJSONFile)
        try Data("original-photo".utf8).write(to: corruptSourceFile)

        let missingJSONID = UUID()
        let missingJSONDir = store.draftDirectoryURL(for: missingJSONID)
        try fm.createDirectory(at: missingJSONDir, withIntermediateDirectories: true)
        let orphanSource = missingJSONDir.appendingPathComponent("source.jpg")
        try Data("orphan".utf8).write(to: orphanSource)

        // Listing repeatedly never deletes corrupt drafts or valid drafts, and writes no marker files
        for _ in 0..<3 {
            let listedValid = store.list()
            let listedAll = store.listEntries()
            #expect(listedValid.count == 35)
            #expect(listedValid.map(\.id) == Array(validIDs.reversed()))
            #expect(listedAll.count == 37)
            #expect(listedAll.contains(where: { $0.id == corruptID && $0.isUnreadable }))
            #expect(listedAll.contains(where: { $0.id == missingJSONID && $0.isUnreadable }))
        }

        #expect(fm.fileExists(atPath: corruptDir.path))
        #expect(try Data(contentsOf: corruptJSONFile) == Data("{corrupt".utf8))
        #expect(try Data(contentsOf: corruptSourceFile) == Data("original-photo".utf8))
        #expect(!fm.fileExists(atPath: corruptDir.appendingPathComponent("unreadable").path))

        #expect(fm.fileExists(atPath: missingJSONDir.path))
        #expect(try Data(contentsOf: orphanSource) == Data("orphan".utf8))
        #expect(!fm.fileExists(atPath: missingJSONDir.appendingPathComponent("unreadable").path))

        for id in validIDs {
            #expect(fm.fileExists(atPath: store.draftDirectoryURL(for: id).path))
        }
    }

    @Test("totalSizeBytes sums draft folder files and ignores temp and backup directories")
    func totalSizeBytesSumsDraftFolders() throws {
        let missingRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("glasswork-size-missing-\(UUID().uuidString)", isDirectory: true)
        #expect(DraftStore(rootURL: missingRoot).totalSizeBytes() == 0)

        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)
        let fm = FileManager.default
        #expect(store.totalSizeBytes() == 0)

        let sourceBytes = Data(repeating: 0xAB, count: 4096)
        let thumbBytes = Data(repeating: 0xCD, count: 512)
        let depthCache = try DraftDepthCache(
            modelWidth: 4,
            modelHeight: 4,
            fPxModel: 512,
            inverseDepthFloats: Array(repeating: 0.5, count: 16)
        )
        let draft = try store.create(
            sourceData: sourceBytes,
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: sampleSettings(),
            thumbnailJPEG: thumbBytes,
            depthCache: depthCache
        )
        let draftDir = store.draftDirectoryURL(for: draft.id)
        let draftJSONBytes = try Data(contentsOf: draftDir.appendingPathComponent("draft.json")).count
        let expectedValidBytes = Int64(sourceBytes.count + thumbBytes.count + depthCache.encode().count + draftJSONBytes)

        // Include an unreadable draft folder on disk (counts toward total size)
        let corruptID = UUID()
        let corruptDir = store.draftDirectoryURL(for: corruptID)
        try fm.createDirectory(at: corruptDir, withIntermediateDirectories: true)
        let corruptPayload = Data(repeating: 0xEF, count: 256)
        try corruptPayload.write(to: corruptDir.appendingPathComponent("draft.json"))

        // Stray .tmp-* and *.old folders are ignored by totalSizeBytes()
        let strayTmp = root.appendingPathComponent(".tmp-ignored", isDirectory: true)
        try fm.createDirectory(at: strayTmp, withIntermediateDirectories: true)
        try Data(repeating: 0x11, count: 1024).write(to: strayTmp.appendingPathComponent("blob"))

        let strayOld = root.appendingPathComponent("\(UUID().uuidString).old", isDirectory: true)
        try fm.createDirectory(at: strayOld, withIntermediateDirectories: true)
        try Data(repeating: 0x22, count: 2048).write(to: strayOld.appendingPathComponent("blob"))

        #expect(store.totalSizeBytes() == expectedValidBytes + Int64(corruptPayload.count))

        try store.delete(id: draft.id)
        #expect(store.totalSizeBytes() == Int64(corruptPayload.count))

        try store.delete(id: corruptID)
        #expect(store.totalSizeBytes() == 0)
    }

    @Test("load(id:) reads updated settings, thumbnail, and depth cache from disk even when a listed entry is stale")
    func loadByIDReadsCurrentDiskStateOverStaleListing() throws {
        let root = try makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DraftStore(rootURL: root)
        let fm = FileManager.default

        let originalSource = Data("original-proraw-bytes".utf8)
        let thumbV1 = Data("thumb-v1".utf8)
        let thumbV2 = Data("thumb-v2".utf8)
        let depthV1 = try DraftDepthCache(
            modelWidth: 2,
            modelHeight: 2,
            fPxModel: 500.0,
            inverseDepthFloats: [0.1, 0.2, 0.3, 0.4]
        )
        let depthV2 = try DraftDepthCache(
            modelWidth: 2,
            modelHeight: 2,
            fPxModel: 620.0,
            inverseDepthFloats: [0.5, 1.0, 1.5, 2.0]
        )
        let t0 = Date(timeIntervalSince1970: 1_765_005_000.0)
        let t1 = t0.addingTimeInterval(120.5)
        let settingsV1 = sampleSettings(
            lensID: "summilux-35",
            stop: 2.8,
            focusPointX: 0.25,
            focusPointY: 0.75,
            focusDistanceMeters: 1.8,
            mapping: .equivalentMagnification,
            colorProfileID: "leica-standard"
        )
        let settingsV2 = sampleSettings(
            lensID: "nikkor-85",
            stop: 1.4,
            focusPointX: 0.65,
            focusPointY: 0.35,
            focusDistanceMeters: 3.4,
            mapping: .realDistance,
            colorProfileID: "leica-mono"
        )

        let created = try store.create(
            sourceData: originalSource,
            sourceExtension: "dng",
            sourceUTTypeIdentifier: "com.adobe.raw-image",
            settings: settingsV1,
            thumbnailJPEG: thumbV1,
            depthCache: depthV1,
            now: t0
        )

        // Snapshot a stale shelf listing before updating on disk
        let staleEntry = try #require(store.listEntries().first)
        #expect(staleEntry.id == created.id)
        #expect(staleEntry.draft?.settings == settingsV1)

        // Update the draft on disk
        _ = try store.update(
            id: created.id,
            settings: settingsV2,
            thumbnailJPEG: thumbV2,
            depthCache: depthV2,
            now: t1
        )

        // The previously captured shelf entry is still stale, while load(id:) reads the updated disk state
        #expect(staleEntry.draft?.settings == settingsV1)
        let loaded = try store.load(id: staleEntry.id)
        #expect(loaded.id == created.id)
        #expect(loaded.settings == settingsV2)
        #expect(abs(loaded.updatedAt.timeIntervalSince(t1)) < 0.002)
        #expect(try Data(contentsOf: store.validatedSourceURL(for: loaded)) == originalSource)
        #expect(try store.loadThumbnailData(for: loaded) == thumbV2)
        #expect(store.loadDepthCache(for: loaded) == depthV2)

        // If the draft becomes unreadable on disk, load(id:) fails without deleting it; retrying after recovery succeeds
        let sourceURL = store.sourceURL(for: loaded)
        try fm.removeItem(at: sourceURL)
        let unreadableEntry = try #require(store.listEntries().first)
        #expect(unreadableEntry.isUnreadable)
        #expect(throws: DraftError.self) {
            _ = try store.load(id: unreadableEntry.id)
        }
        #expect(fm.fileExists(atPath: store.draftDirectoryURL(for: created.id).path))

        // Restoring the source file allows the next load(id:) retry to succeed even using the stale unreadable entry's id
        try originalSource.write(to: sourceURL)
        let recovered = try store.load(id: unreadableEntry.id)
        #expect(recovered.settings == settingsV2)
    }
}
