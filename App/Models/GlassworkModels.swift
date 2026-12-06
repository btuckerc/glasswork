import CoreGraphics
import Foundation
import GlassworkCore
import Metal

enum PhotoSourceKind: String, Sendable, Equatable {
    case raw
    case hdr
    case sdr

    var editorSubtitle: String {
        switch self {
        case .raw:
            return "RAW LENS EMULATION"
        case .hdr:
            return "HDR LENS EMULATION"
        case .sdr:
            return "LENS EMULATION"
        }
    }

    /// True for already-rendered inputs (HEIC/JPEG/PNG decoded via `expandToHDR`);
    /// false for scene-linear ProRAW DNG decoded via `CIRAWFilter`.
    var isRenderedInput: Bool {
        self != .raw
    }
}

struct LensOption: Identifiable, Sendable, Equatable, Hashable {
    static let bypassID = "bypass"
    static let defaultID = "summilux-35"
    static let defaultStop: Float = 2.8
    static let preferredOrder: [String] = [
        "summilux-35",
        "planar-50",
        "biotar-58",
        "nikkor-85",
    ]

    let id: String
    let isBypass: Bool
    let makerLine: String
    let modelLine: String
    let detailLine: String
    let headerShortName: String
    let focalLengthMM: Float
    let stops: [Float]
    let blades: Int

    static let bypass = LensOption(
        id: bypassID,
        isBypass: true,
        makerLine: "BYPASS",
        modelLine: "OFF",
        detailLine: "NATIVE",
        headerShortName: "BYPASS",
        focalLengthMM: 0,
        stops: [],
        blades: 0
    )

    func headerTitle(stop: Float) -> String {
        if isBypass {
            return "BYPASS · NATIVE"
        }
        return "\(headerShortName) · \(Self.formatStop(stop))"
    }

    func preferredDefaultStop() -> Float {
        Self.nearestStop(to: Self.defaultStop, in: stops)
    }

    static func nearestStop(to target: Float, in stops: [Float]) -> Float {
        guard var best = stops.first else { return target }
        var bestDist = abs(best - target)
        for s in stops.dropFirst() {
            let d = abs(s - target)
            if d < bestDist {
                bestDist = d
                best = s
            }
        }
        return best
    }

    static func ordered(_ options: [LensOption]) -> [LensOption] {
        let nonBypass = options.filter { !$0.isBypass }
        let bypasses = options.filter { $0.isBypass }
        let sortedNonBypass = nonBypass.enumerated().sorted { lhs, rhs in
            let lhsRank = preferredOrder.firstIndex(of: lhs.element.id) ?? Int.max
            let rhsRank = preferredOrder.firstIndex(of: rhs.element.id) ?? Int.max
            if lhsRank != rhsRank {
                return lhsRank < rhsRank
            }
            return lhs.offset < rhs.offset
        }.map(\.element)
        return sortedNonBypass + bypasses
    }

    static func fallbackShortName(for lensID: String) -> String {
        switch lensID.lowercased() {
        case bypassID:
            return "BYPASS"
        case "summilux-35":
            return "SUMMILUX 35"
        case "planar-50":
            return "PLANAR 50"
        case "biotar-58":
            return "BIOTAR 58"
        case "nikkor-85":
            return "NIKKOR 85"
        default:
            return lensID.replacingOccurrences(of: "-", with: " ").uppercased()
        }
    }

    static func defaultOption(in options: [LensOption]) -> LensOption {
        options.first(where: { $0.id == defaultID })
            ?? options.first(where: { !$0.isBypass })
            ?? .bypass
    }

    static func formatStop(_ stop: Float) -> String {
        let rounded = (stop * 10).rounded() / 10
        return String(format: "f/%.1f", rounded)
    }

    static func from(entry: PSFLensEntry) -> LensOption {
        let lowerID = entry.id.lowercased()
        let lowerName = entry.name.lowercased()
        let mm = Int(entry.focalLengthMM.rounded())

        if lowerID.contains("planar") || lowerName.contains("planar") {
            return LensOption(
                id: entry.id,
                isBypass: false,
                makerLine: "ZEISS",
                modelLine: "PLANAR",
                detailLine: "\(mm)MM · T*",
                headerShortName: "PLANAR \(mm)",
                focalLengthMM: entry.focalLengthMM,
                stops: entry.stops,
                blades: entry.blades
            )
        }

        if lowerID.contains("summilux") || lowerName.contains("summilux") {
            let suffix = lowerName.contains("asph") || lowerID.contains("asph") ? "ASPH" : "M"
            return LensOption(
                id: entry.id,
                isBypass: false,
                makerLine: "LEICA",
                modelLine: "SUMMILUX",
                detailLine: "\(mm)MM · \(suffix)",
                headerShortName: "SUMMILUX \(mm)",
                focalLengthMM: entry.focalLengthMM,
                stops: entry.stops,
                blades: entry.blades
            )
        }

        if lowerID.contains("nikkor") || lowerName.contains("nikkor") || lowerName.contains("nikon") {
            return LensOption(
                id: entry.id,
                isBypass: false,
                makerLine: "NIKON",
                modelLine: "NIKKOR",
                detailLine: "\(mm)MM · 1.4D",
                headerShortName: "NIKKOR \(mm)",
                focalLengthMM: entry.focalLengthMM,
                stops: entry.stops,
                blades: entry.blades
            )
        }

        if lowerID.contains("helios") || lowerName.contains("helios") || lowerID.contains("biotar") || lowerName.contains("biotar") {
            let isBiotar = lowerID.contains("biotar") || lowerName.contains("biotar")
            return LensOption(
                id: entry.id,
                isBypass: false,
                makerLine: isBiotar ? "ZEISS" : "HELIOS",
                modelLine: isBiotar ? "BIOTAR" : "44-2",
                detailLine: "\(mm)MM · SWIRL",
                headerShortName: "\(isBiotar ? "BIOTAR" : "HELIOS") \(mm)",
                focalLengthMM: entry.focalLengthMM,
                stops: entry.stops,
                blades: entry.blades
            )
        }

        if lowerID.contains("synth") || lowerName.contains("synthetic") {
            let bladeLabel = entry.blades >= 3 ? "\(entry.blades) BLADES" : "DISC"
            return LensOption(
                id: entry.id,
                isBypass: false,
                makerLine: "SYNTHETIC",
                modelLine: entry.blades >= 3 ? "IRIS \(mm)" : "DISC \(mm)",
                detailLine: "\(mm)MM · \(bladeLabel)",
                headerShortName: "SYNTH \(mm)",
                focalLengthMM: entry.focalLengthMM,
                stops: entry.stops,
                blades: entry.blades
            )
        }

        // Generic parser for any future lens entry in manifest.json
        let tokens = entry.name
            .split(whereSeparator: { $0.isWhitespace })
            .map(String.init)
        let maker = (tokens.first ?? "OPTICS").uppercased()
        let model = (tokens.dropFirst().first ?? entry.id).uppercased()
        let bladesText = entry.blades >= 3 ? "\(entry.blades)B" : "DISC"
        return LensOption(
            id: entry.id,
            isBypass: false,
            makerLine: maker,
            modelLine: model,
            detailLine: "\(mm)MM · \(bladesText)",
            headerShortName: "\(model) \(mm)",
            focalLengthMM: entry.focalLengthMM,
            stops: entry.stops,
            blades: entry.blades
        )
    }
}

struct ColorProfileOption: Identifiable, Sendable, Equatable, Hashable {
    static let leicaStandardID = "leica-standard"
    static let leicaMonoID = "leica-mono"
    static let nativeID = "native"
    static let defaultID = leicaStandardID

    let id: String
    let chipLabel: String
    let isNative: Bool

    static let native = ColorProfileOption(
        id: nativeID,
        chipLabel: "NATIVE",
        isNative: true
    )

    static func chipLabel(for profileID: String) -> String {
        switch profileID {
        case leicaStandardID:
            return "LEICA"
        case leicaMonoID:
            return "MONO"
        case nativeID:
            return "NATIVE"
        default:
            return profileID.uppercased()
        }
    }

    static func from(profile: ColorProfile) -> ColorProfileOption {
        let chip: String
        switch profile.id {
        case leicaStandardID:
            chip = "LEICA"
        case leicaMonoID:
            chip = "MONO"
        case nativeID:
            chip = "NATIVE"
        default:
            chip = profile.name.uppercased()
        }
        return ColorProfileOption(
            id: profile.id,
            chipLabel: chip,
            isNative: profile.kind == .native
        )
    }

    static func defaultOption(in options: [ColorProfileOption]) -> ColorProfileOption {
        options.first(where: { $0.id == defaultID })
            ?? options.first(where: { $0.id == nativeID })
            ?? .native
    }
}

struct PhotoMetadata: Sendable, Equatable {
    let focalLength35mm: Float
    let focalLengthExifPresent: Bool
    let nativeFNumber: Float?
    let sourceKind: PhotoSourceKind
    let previewWidth: Int
    let previewHeight: Int
    let exportWidth: Int
    let exportHeight: Int

    var nativeLensCaption: String {
        let safeF35 = (focalLength35mm.isFinite && (8.0...1200.0).contains(focalLength35mm))
            ? focalLength35mm
            : LensMath.defaultEquivalent35mmMM
        let mm = Int(safeF35.rounded())
        if let f = nativeFNumber, f.isFinite, f > 0 {
            let formatted = String(format: "f/%.2f", f)
                .replacingOccurrences(of: #"0$"#, with: "", options: .regularExpression)
            return "\(mm)mm · \(formatted)"
        }
        return "\(mm)mm"
    }
}

struct RenderSettings: Sendable, Equatable {
    var lensID: String
    var stop: Float
    var focusDistanceMeters: Float
    var mapping: DistanceMapping
    var colorProfileID: String
}

/// Thread-safe read-only wrapper for handing completed Metal textures across actor boundaries.
/// Callers must ensure GPU writes to the texture have completed before wrapping.
struct TextureBox: @unchecked Sendable {
    let texture: any MTLTexture

    var width: Int { texture.width }
    var height: Int { texture.height }
}

/// Immutable wrapper for Core Graphics image metadata dictionaries extracted via CGImageSource.
struct ImagePropertiesBox: @unchecked Sendable {
    let properties: [CFString: Any]
}

struct SessionLoadOutput: Sendable {
    let metadata: PhotoMetadata
    let previewOriginal: TextureBox
    let previewDepth: TextureBox
    let depthMilliseconds: Double
    let initialFocusDistanceMeters: Float
    let resolvedUTTypeIdentifier: String
}

struct DraftArtifacts: Sendable {
    let thumbnailJPEG: Data
    let depthCache: DraftDepthCache?
}

struct PreviewRenderOutput: Sendable {
    let renderedTexture: TextureBox
    let renderMilliseconds: Double
    /// True only when a non-native colour profile's tone curve ran (`renderedInput == false`),
    /// producing SDR display-linear `[0, 1]` Display P3 output so display skips its highlight roll-off.
    let isDisplayLinear: Bool
}

struct ExportRenderOutput: Sendable {
    let exportMilliseconds: Double
    let savedToPhotos: Bool
    let exportedFileURL: URL?
}

#if DEBUG
struct ColorSelfTestResult: Sendable, Equatable {
    let profileID: String
    let renderedInput: Bool
    let maxAbs: Float
    /// Absolute error for `[0, 1]` values and relative error (`abs / max(1, |expected|)`) for HDR `> 1`.
    let maxNormalizedError: Float
}

struct SmokeHookConfig: Sendable, Equatable {
    let fixturePath: String?
    let lensID: String?
    let stop: Float?
    let focusPoint: CGPoint?
    /// Exact focus distance (overrides the depth sampled at focusPoint), for oracle comparisons.
    let focusMeters: Float?
    let mapping: DistanceMapping?
    /// -GWColor <id>: colour profile for smoke runs (nil defaults to `native` in smoke runs).
    let colorProfileID: String?
    /// -GWColorSelfTest 1: verify Metal colour pass against CPU `ColorProfile.apply` and exit.
    let runColorSelfTest: Bool
    /// -GWDraftSelfTest 1: create, list, reload, verify, and delete a draft from `-GWFixture`, then exit.
    let runDraftSelfTest: Bool
    /// -GWExport 1: run full-res export via the Export path in smoke runs.
    let runExport: Bool
    /// -GWDone 1: save draft via the Done path in smoke runs and print `GW done draft=<uuid>`.
    let runDone: Bool
    /// -GWSaveToPhotos 1: also save the export to Photos in the simulator (evidence runs).
    let saveToPhotos: Bool

    static func parseFromProcessArguments() -> SmokeHookConfig? {
        let args = ProcessInfo.processInfo.arguments
        func value(after flag: String) -> String? {
            guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else {
                return nil
            }
            return args[idx + 1]
        }

        let rawFixture = value(after: "-GWFixture")
        let fixturePath = (rawFixture?.isEmpty == false) ? rawFixture : nil
        let runColorSelfTest = value(after: "-GWColorSelfTest") == "1"
        let runDraftSelfTest = value(after: "-GWDraftSelfTest") == "1"

        guard fixturePath != nil || runColorSelfTest || runDraftSelfTest else {
            return nil
        }

        let lensID = value(after: "-GWLens")
        let stop = value(after: "-GWStop").flatMap(Float.init)

        var focusPoint: CGPoint?
        if let focusStr = value(after: "-GWFocus") {
            let parts = focusStr.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            if parts.count == 2 {
                let x = min(max(parts[0], 0.0), 1.0)
                let y = min(max(parts[1], 0.0), 1.0)
                focusPoint = CGPoint(x: x, y: y)
            }
        }

        let mapping: DistanceMapping?
        if let mapStr = value(after: "-GWMapping")?.lowercased() {
            switch mapStr {
            case "real", "realdist", "realdistance":
                mapping = .realDistance
            case "equiv", "equivmag", "equivalentmagnification":
                mapping = .equivalentMagnification
            default:
                mapping = nil
            }
        } else {
            mapping = nil
        }

        let colorProfileID = value(after: "-GWColor").flatMap { $0.isEmpty ? nil : $0 }
        let runExport = value(after: "-GWExport") == "1"
        let runDone = value(after: "-GWDone") == "1"
        let saveToPhotos = value(after: "-GWSaveToPhotos") == "1"
        let focusMeters = value(after: "-GWFocusMeters").flatMap(Float.init).flatMap { $0.isFinite && $0 > 0 ? $0 : nil }

        return SmokeHookConfig(
            fixturePath: fixturePath,
            lensID: lensID,
            stop: stop,
            focusPoint: focusPoint,
            focusMeters: focusMeters,
            mapping: mapping,
            colorProfileID: colorProfileID,
            runColorSelfTest: runColorSelfTest,
            runDraftSelfTest: runDraftSelfTest,
            runExport: runExport,
            runDone: runDone,
            saveToPhotos: saveToPhotos
        )
    }
}
#endif
