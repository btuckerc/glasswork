import Foundation
import GlassworkCore
import Metal
import simd

enum ColorProfileBankError: Error, LocalizedError {
    case unknownProfile(String)
    case bufferAllocationFailed(String)

    var errorDescription: String? {
        switch self {
        case .unknownProfile(let id):
            return "Unknown colour profile: \(id)."
        case .bufferAllocationFailed(let name):
            return "Failed to allocate Metal buffer for colour profile (\(name))."
        }
    }
}

/// GPU-ready tables for a single `ColorProfile` (precomputed Fritsch–Carlson tone knots and Oklab chroma map).
final class ColorProfileGPU {
    let profile: ColorProfile
    let option: ColorProfileOption
    let toneKnotsBuffer: any MTLBuffer
    let toneKnotCount: UInt32
    let bandCentersBuffer: any MTLBuffer
    let bandCount: UInt32
    let chromaTableBuffer: any MTLBuffer
    let hueNodes: UInt32

    init(
        profile: ColorProfile,
        option: ColorProfileOption,
        toneKnotsBuffer: any MTLBuffer,
        toneKnotCount: UInt32,
        bandCentersBuffer: any MTLBuffer,
        bandCount: UInt32,
        chromaTableBuffer: any MTLBuffer,
        hueNodes: UInt32
    ) {
        self.profile = profile
        self.option = option
        self.toneKnotsBuffer = toneKnotsBuffer
        self.toneKnotCount = toneKnotCount
        self.bandCentersBuffer = bandCentersBuffer
        self.bandCount = bandCount
        self.chromaTableBuffer = chromaTableBuffer
        self.hueNodes = hueNodes
    }
}

/// Loads `Resources/Color/{leica-standard,leica-mono,native}.json` into GPU buffers and runs
/// the `color_profile_apply` Metal compute pass. Falls back to `native` only if files are missing.
final class ColorProfileBankGPU {
    private static let expectedProfileIDs: [String] = [
        ColorProfileOption.leicaStandardID,
        ColorProfileOption.leicaMonoID,
        ColorProfileOption.nativeID,
    ]

    private let metal: MetalContext
    let colorOptions: [ColorProfileOption]
    let allProfiles: [ColorProfileGPU]
    private let profilesByID: [String: ColorProfileGPU]

    init(metal: MetalContext) throws {
        self.metal = metal

        let profilesToUpload: [ColorProfile]
        if let colorDir = Bundle.main.url(forResource: "Color", withExtension: nil) {
            var loaded: [ColorProfile] = []
            var failures: [String] = []
            for id in Self.expectedProfileIDs {
                let url = colorDir.appendingPathComponent("\(id).json")
                guard FileManager.default.fileExists(atPath: url.path) else {
                    failures.append("\(id).json (missing)")
                    continue
                }
                do {
                    loaded.append(try ColorProfile.load(from: url))
                } catch {
                    failures.append("\(id).json (\(error))")
                }
            }
            if failures.isEmpty {
                profilesToUpload = loaded
            } else {
                #if DEBUG
                print("GW ColorProfile load incomplete (\(failures.joined(separator: ", "))); falling back to native only.")
                #endif
                profilesToUpload = [Self.makeFallbackNative()]
            }
        } else {
            #if DEBUG
            print("GW ColorProfile folder missing in bundle; falling back to native only.")
            #endif
            profilesToUpload = [Self.makeFallbackNative()]
        }

        var options: [ColorProfileOption] = []
        var gpuList: [ColorProfileGPU] = []
        var byID: [String: ColorProfileGPU] = [:]

        for profile in profilesToUpload {
            let gpuProfile = try Self.upload(profile: profile, metal: metal)
            options.append(gpuProfile.option)
            gpuList.append(gpuProfile)
            byID[profile.id] = gpuProfile
        }

        self.colorOptions = options
        self.allProfiles = gpuList
        self.profilesByID = byID
    }

    var defaultColorOption: ColorProfileOption {
        ColorProfileOption.defaultOption(in: colorOptions)
    }

    func profile(id: String) -> ColorProfileGPU? {
        profilesByID[id]
    }

    /// Applies the selected colour profile after the bokeh composite.
    /// Returns `(sourceTexture, isDisplayLinear: false)` without GPU work for `.native`.
    /// `isDisplayLinear` is `true` only when a non-native profile's tone curve ran
    /// (`renderedInput == false`), producing SDR display-linear Display P3 in `[0, 1]`;
    /// already-rendered inputs keep extended HDR highlights and return `isDisplayLinear: false`
    /// so display and export keep their highlight roll-off.
    func apply(
        profileID: String,
        sourceTexture: any MTLTexture,
        renderedInput: Bool,
        outputStorageMode: MTLStorageMode = .private
    ) throws -> (texture: any MTLTexture, isDisplayLinear: Bool) {
        let gpuProfile = profilesByID[profileID] ?? profilesByID[ColorProfileOption.nativeID]
        guard let gpuProfile, gpuProfile.profile.kind != .native else {
            return (sourceTexture, false)
        }
        let dst = try apply(
            gpuProfile: gpuProfile,
            sourceTexture: sourceTexture,
            renderedInput: renderedInput,
            outputStorageMode: outputStorageMode
        )
        return (dst, !renderedInput)
    }

    func apply(
        gpuProfile: ColorProfileGPU,
        sourceTexture: any MTLTexture,
        renderedInput: Bool,
        outputStorageMode: MTLStorageMode = .private
    ) throws -> any MTLTexture {
        if gpuProfile.profile.kind == .native {
            return sourceTexture
        }

        let width = sourceTexture.width
        let height = sourceTexture.height
        let dstTex = try metal.makeTexture2D(
            width: width,
            height: height,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead, .shaderWrite],
            storageMode: outputStorageMode
        )

        guard let cb = metal.commandQueue.makeCommandBuffer() else {
            throw MetalContextError.commandQueueUnavailable
        }
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw MetalContextError.commandEncoderUnavailable("colorProfileApply")
        }

        let profile = gpuProfile.profile
        let monoVec = profile.mono?.weightVector ?? .zero
        let toneModeRaw: UInt32
        if let tone = profile.tone {
            toneModeRaw = (tone.mode == .luminance) ? 1 : 0
        } else {
            toneModeRaw = 0
        }
        let chromaStrength: Float
        if profile.chroma != nil {
            chromaStrength = renderedInput ? ColorProfile.renderedInputChromaStrength : 1.0
        } else {
            chromaStrength = 0.0
        }

        var params = ColorProfileParams(
            width: UInt32(width),
            height: UInt32(height),
            exposure: profile.exposure,
            chromaStrength: chromaStrength,
            hasMono: profile.mono != nil ? 1 : 0,
            hasTone: profile.tone != nil ? 1 : 0,
            toneMode: toneModeRaw,
            renderedInput: renderedInput ? 1 : 0,
            toneKnotCount: gpuProfile.toneKnotCount,
            hueNodes: gpuProfile.hueNodes,
            bandCount: gpuProfile.bandCount,
            monoWeights: SIMD4<Float>(monoVec.x, monoVec.y, monoVec.z, 0.0)
        )

        enc.setComputePipelineState(metal.colorProfileApplyPSO)
        enc.setTexture(sourceTexture, index: 0)
        enc.setTexture(dstTex, index: 1)
        enc.setBytes(&params, length: MemoryLayout<ColorProfileParams>.stride, index: 0)
        enc.setBuffer(gpuProfile.toneKnotsBuffer, offset: 0, index: 1)
        enc.setBuffer(gpuProfile.bandCentersBuffer, offset: 0, index: 2)
        enc.setBuffer(gpuProfile.chromaTableBuffer, offset: 0, index: 3)
        MetalContext.dispatch2D(
            encoder: enc,
            pipeline: metal.colorProfileApplyPSO,
            width: width,
            height: height
        )
        enc.endEncoding()
        try MetalContext.commitAndWait(cb, label: "ColorProfileBankGPU.apply")

        return dstTex
    }

    private static func makeFallbackNative() -> ColorProfile {
        do {
            return try ColorProfile(id: ColorProfileOption.nativeID, name: "Native", kind: .native)
        } catch {
            preconditionFailure("Failed to construct fallback native ColorProfile: \(error)")
        }
    }

    private static func upload(profile: ColorProfile, metal: MetalContext) throws -> ColorProfileGPU {
        // Pack tone curve knots with CPU-computed Fritsch–Carlson tangents as (log2X, y, tangent, 0).
        let toneKnots: [SIMD4<Float>]
        let toneKnotCount: UInt32
        if let tone = profile.tone {
            var packed = [SIMD4<Float>]()
            packed.reserveCapacity(tone.log2X.count)
            for i in 0..<tone.log2X.count {
                packed.append(SIMD4<Float>(tone.log2X[i], tone.y[i], tone.tangents[i], 0.0))
            }
            toneKnots = packed
            toneKnotCount = UInt32(packed.count)
        } else {
            toneKnots = [SIMD4<Float>(0.0, 0.0, 0.0, 0.0)]
            toneKnotCount = 0
        }

        let bandCenters: [Float]
        let bandCount: UInt32
        let chromaTable: [SIMD2<Float>]
        let hueNodes: UInt32
        if let chroma = profile.chroma {
            bandCenters = chroma.bandCenters
            bandCount = UInt32(chroma.bandCenters.count)
            hueNodes = UInt32(chroma.hueNodes)
            var packed = [SIMD2<Float>]()
            packed.reserveCapacity(chroma.bandCenters.count * chroma.hueNodes)
            for b in 0..<chroma.bandCenters.count {
                for j in 0..<chroma.hueNodes {
                    packed.append(SIMD2<Float>(chroma.gain[b][j], chroma.hueShiftDeg[b][j]))
                }
            }
            chromaTable = packed
        } else {
            bandCenters = [0.0]
            bandCount = 0
            chromaTable = [SIMD2<Float>(1.0, 0.0)]
            hueNodes = 0
        }

        let toneKnotsBuf = try makeSharedBuffer(toneKnots, label: "\(profile.id).toneKnots", device: metal.device)
        let bandCentersBuf = try makeSharedBuffer(bandCenters, label: "\(profile.id).bandCenters", device: metal.device)
        let chromaTableBuf = try makeSharedBuffer(chromaTable, label: "\(profile.id).chromaTable", device: metal.device)

        return ColorProfileGPU(
            profile: profile,
            option: ColorProfileOption.from(profile: profile),
            toneKnotsBuffer: toneKnotsBuf,
            toneKnotCount: toneKnotCount,
            bandCentersBuffer: bandCentersBuf,
            bandCount: bandCount,
            chromaTableBuffer: chromaTableBuf,
            hueNodes: hueNodes
        )
    }

    private static func makeSharedBuffer<T>(
        _ array: [T],
        label: String,
        device: any MTLDevice
    ) throws -> any MTLBuffer {
        guard let buffer = array.withUnsafeBytes({ raw -> (any MTLBuffer)? in
            guard let ptr = raw.baseAddress else { return nil }
            return device.makeBuffer(
                bytes: ptr,
                length: max(MemoryLayout<T>.stride, raw.count),
                options: .storageModeShared
            )
        }) else {
            throw ColorProfileBankError.bufferAllocationFailed(label)
        }
        return buffer
    }

    #if DEBUG
    /// Runs the Metal colour pass against CPU `ColorProfile.apply` on a fixed grid of test colours
    /// for every loaded profile and both `renderedInput` modes.
    func runSelfTest() throws -> [ColorSelfTestResult] {
        let grid = Self.buildSelfTestColorGrid()
        let count = grid.count
        let encodedInput = Float16Codec.encodeRGBA(grid)
        // Decode exact float16 texel inputs so CPU and GPU evaluate identical bit-exact inputs.
        let exactInputs = Float16Codec.decodeRGBA(encodedInput)

        let srcTex = try metal.makeTexture2D(
            width: count,
            height: 1,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead],
            storageMode: .shared
        )
        let bytesPerRow = count * 8
        encodedInput.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            srcTex.replace(
                region: MTLRegionMake2D(0, 0, count, 1),
                mipmapLevel: 0,
                withBytes: ptr,
                bytesPerRow: bytesPerRow
            )
        }

        var results: [ColorSelfTestResult] = []
        results.reserveCapacity(allProfiles.count * 2)

        for gpuProfile in allProfiles {
            for renderedInput in [false, true] {
                let outTex = try apply(
                    gpuProfile: gpuProfile,
                    sourceTexture: srcTex,
                    renderedInput: renderedInput,
                    outputStorageMode: .shared
                )

                var outBytes = Data(count: bytesPerRow)
                outBytes.withUnsafeMutableBytes { raw in
                    guard let ptr = raw.baseAddress else { return }
                    outTex.getBytes(
                        ptr,
                        bytesPerRow: bytesPerRow,
                        from: MTLRegionMake2D(0, 0, count, 1),
                        mipmapLevel: 0
                    )
                }
                let gpuOutputs = Float16Codec.decodeRGBA(outBytes)

                var maxAbs: Float = 0.0
                var maxNormalizedError: Float = 0.0
                for i in 0..<count {
                    let expected = gpuProfile.profile.apply(exactInputs[i], renderedInput: renderedInput)
                    let actual = gpuOutputs[i]
                    if !actual.x.isFinite || !actual.y.isFinite || !actual.z.isFinite {
                        maxAbs = .infinity
                        maxNormalizedError = .infinity
                        break
                    }
                    let dx = abs(actual.x - expected.x)
                    let dy = abs(actual.y - expected.y)
                    let dz = abs(actual.z - expected.z)
                    let d = max(dx, max(dy, dz))
                    if d > maxAbs {
                        maxAbs = d
                    }
                    let dNorm = max(
                        dx / max(1.0, abs(expected.x)),
                        max(
                            dy / max(1.0, abs(expected.y)),
                            dz / max(1.0, abs(expected.z))
                        )
                    )
                    if dNorm > maxNormalizedError {
                        maxNormalizedError = dNorm
                    }
                }

                results.append(ColorSelfTestResult(
                    profileID: gpuProfile.profile.id,
                    renderedInput: renderedInput,
                    maxAbs: maxAbs,
                    maxNormalizedError: maxNormalizedError
                ))
            }
        }

        return results
    }

    private static func buildSelfTestColorGrid() -> [SIMD3<Float>] {
        var colors: [SIMD3<Float>] = []
        colors.reserveCapacity(256)

        // 1. Neutrals from 0 to 8x scene white (includes rendered-input HDR highlights 1.15 & 1.6)
        let neutralLevels: [Float] = [
            0.0, 0.0005, 0.002, 0.01, 0.03, 0.06, 0.12, 0.18,
            0.3, 0.5, 0.75, 1.0, 1.15, 1.5, 1.6, 2.0, 4.0, 6.0, 8.0,
        ]
        for v in neutralLevels {
            colors.append(SIMD3<Float>(v, v, v))
        }

        // 2. Saturated Display P3 primaries & secondaries across 0.05..8x
        let primaryScales: [Float] = [0.05, 0.18, 0.5, 1.0, 2.0, 4.0, 8.0]
        let primaryBases: [SIMD3<Float>] = [
            SIMD3<Float>(1.0, 0.0, 0.0),
            SIMD3<Float>(0.0, 1.0, 0.0),
            SIMD3<Float>(0.0, 0.0, 1.0),
            SIMD3<Float>(1.0, 1.0, 0.0),
            SIMD3<Float>(0.0, 1.0, 1.0),
            SIMD3<Float>(1.0, 0.0, 1.0),
            SIMD3<Float>(1.0, 0.05, 0.02),
            SIMD3<Float>(0.03, 1.0, 0.08),
            SIMD3<Float>(0.02, 0.04, 1.0),
        ]
        for s in primaryScales {
            for base in primaryBases {
                colors.append(base * s)
            }
        }

        // 3. Skin-like tones (light, medium warm, olive, deep) across exposure levels
        let skinBases: [SIMD3<Float>] = [
            SIMD3<Float>(0.52, 0.31, 0.21),
            SIMD3<Float>(0.36, 0.20, 0.12),
            SIMD3<Float>(0.34, 0.22, 0.13),
            SIMD3<Float>(0.14, 0.075, 0.045),
        ]
        let naturalScales: [Float] = [0.25, 0.5, 1.0, 2.0, 4.0]
        for s in naturalScales {
            for base in skinBases {
                colors.append(base * s)
            }
        }

        // 4. Foliage-like tones (sunlit leaf, deep pine, olive moss, grass) across exposure levels
        let foliageBases: [SIMD3<Float>] = [
            SIMD3<Float>(0.16, 0.34, 0.06),
            SIMD3<Float>(0.04, 0.12, 0.04),
            SIMD3<Float>(0.14, 0.19, 0.05),
            SIMD3<Float>(0.22, 0.38, 0.08),
        ]
        for s in naturalScales {
            for base in foliageBases {
                colors.append(base * s)
            }
        }

        // 5. Full 24-angle Oklab hue ring across shadow/mid/highlight bands (exercises all 12 nodes & wrap-around)
        let bandConfigs: [(L: Float, C: Float, scale: Float)] = [
            (0.22, 0.08, 1.0),
            (0.50, 0.12, 1.0),
            (0.84, 0.08, 1.0),
            (0.55, 0.11, 3.0),
        ]
        for cfg in bandConfigs {
            for step in 0..<24 {
                let deg = Float(step) * 15.0
                let rad = deg * (Float.pi / 180.0)
                let lab = SIMD3<Float>(cfg.L, cfg.C * Foundation.cos(rad), cfg.C * Foundation.sin(rad))
                let p3 = OklabP3.oklabToP3(lab)
                let clamped = SIMD3<Float>(max(0.0, p3.x), max(0.0, p3.y), max(0.0, p3.z))
                colors.append(clamped * cfg.scale)
            }
        }

        // 6. Edge cases: negative out-of-gamut channels & mixed high-dynamic-range highlights (> 1 for rendered inputs)
        colors.append(contentsOf: [
            SIMD3<Float>(-0.05, 0.2, 0.5),
            SIMD3<Float>(0.5, -0.02, 0.1),
            SIMD3<Float>(8.0, 4.0, 0.25),
            SIMD3<Float>(0.1, 8.0, 2.0),
            SIMD3<Float>(2.0, 0.05, 8.0),
            SIMD3<Float>(0.15, 0.35, 0.78), // sky blue
            SIMD3<Float>(0.85, 0.52, 0.18), // warm tungsten
            SIMD3<Float>(1.35, 1.10, 0.85), // rendered HDR warm highlight
            SIMD3<Float>(2.20, 1.40, 0.60), // rendered HDR golden highlight
            SIMD3<Float>(1.50, 0.30, 2.10), // rendered HDR magenta highlight
        ])

        return colors
    }
    #endif
}
