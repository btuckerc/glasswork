import Foundation
import GlassworkCore
import Metal
import simd

/// GPU-ready PSF texture array and metadata for one lens.
final class PSFLensGPU {
    let data: PSFLensData
    let option: LensOption
    let textureArray: any MTLTexture // texture2d_array<half>, rgba16Float (alpha = meanRGB)
    let fieldHeightsBuffer: any MTLBuffer
    /// Per-(stop, defocus, field) half-extents in mm matching `[stop][defocus][field]` layout.
    let extentsBuffer: any MTLBuffer
    /// Per-slice energy `(eR, eG, eB, 1.0)` matching `[stop][defocus][field]` layout.
    let sliceEnergies: [SIMD4<Float>]
    let rotatesWithFieldAngle: Bool

    init(
        data: PSFLensData,
        option: LensOption,
        textureArray: any MTLTexture,
        fieldHeightsBuffer: any MTLBuffer,
        extentsBuffer: any MTLBuffer,
        sliceEnergies: [SIMD4<Float>],
        rotatesWithFieldAngle: Bool
    ) {
        self.data = data
        self.option = option
        self.textureArray = textureArray
        self.fieldHeightsBuffer = fieldHeightsBuffer
        self.extentsBuffer = extentsBuffer
        self.sliceEnergies = sliceEnergies
        self.rotatesWithFieldAngle = rotatesWithFieldAngle
    }
}

/// Loads `Resources/PSF/manifest.json` + `.psf` binaries into GPU `texture2d_array`s,
/// falling back to `SyntheticPSF` (disc + 9 blades) if the PSF bank is absent at runtime.
final class PSFBankGPU {
    let lensOptions: [LensOption]
    private let gpuLensesByID: [String: PSFLensGPU]

    init(metal: MetalContext) throws {
        var loadedLenses: [(PSFLensData, Bool)] = []

        if let psfDir = Bundle.main.url(forResource: "PSF", withExtension: nil),
           FileManager.default.fileExists(atPath: psfDir.appendingPathComponent("manifest.json").path)
        {
            do {
                let bank = try PSFBank(directoryURL: psfDir)
                loadedLenses = bank.lenses.map { ($0, true) }
            } catch {
                #if DEBUG
                print("GW PSFBank load failed (\(error)); falling back to SyntheticPSF.")
                #endif
                loadedLenses = try Self.makeSyntheticFallbackLenses()
            }
        } else {
            loadedLenses = try Self.makeSyntheticFallbackLenses()
        }

        if loadedLenses.isEmpty {
            loadedLenses = try Self.makeSyntheticFallbackLenses()
        }

        var options: [LensOption] = []
        var byID: [String: PSFLensGPU] = [:]

        for (lensData, rotates) in loadedLenses {
            let gpuLens = try Self.upload(lensData: lensData, rotates: rotates, metal: metal)
            options.append(gpuLens.option)
            byID[lensData.entry.id] = gpuLens
        }
        options.append(.bypass)

        self.lensOptions = LensOption.ordered(options)
        self.gpuLensesByID = byID
    }

    func lens(id: String) -> PSFLensGPU? {
        gpuLensesByID[id]
    }

    var defaultLensOption: LensOption {
        LensOption.defaultOption(in: lensOptions)
    }

    private static func upload(
        lensData: PSFLensData,
        rotates: Bool,
        metal: MetalContext
    ) throws -> PSFLensGPU {
        let size = lensData.psfSize
        let sliceCount = lensData.sliceCount

        // Staging texture (shared) for raw float16 upload from CPU
        let rawDesc = MTLTextureDescriptor()
        rawDesc.textureType = .type2DArray
        rawDesc.pixelFormat = .rgba16Float
        rawDesc.width = size
        rawDesc.height = size
        rawDesc.arrayLength = sliceCount
        rawDesc.mipmapLevelCount = 1
        rawDesc.usage = [.shaderRead]
        rawDesc.storageMode = .shared

        guard let rawTex = metal.device.makeTexture(descriptor: rawDesc) else {
            throw MetalContextError.textureAllocationFailed(width: size, height: size, format: "PSF raw rgba16Float")
        }

        let bytesPerRow = lensData.bytesPerRow
        let bytesPerSlice = lensData.bytesPerSlice
        let region = MTLRegion(
            origin: MTLOrigin(x: 0, y: 0, z: 0),
            size: MTLSize(width: size, height: size, depth: 1)
        )

        lensData.rawFloat16Bytes.withUnsafeBytes { rawBuf in
            guard let basePtr = rawBuf.baseAddress else { return }
            for slice in 0..<sliceCount {
                let ptr = basePtr.advanced(by: slice * bytesPerSlice)
                rawTex.replace(
                    region: region,
                    mipmapLevel: 0,
                    slice: slice,
                    withBytes: ptr,
                    bytesPerRow: bytesPerRow,
                    bytesPerImage: bytesPerSlice
                )
            }
        }

        // GPU private texture array with alpha = mean(r, g, b)
        let gpuDesc = MTLTextureDescriptor()
        gpuDesc.textureType = .type2DArray
        gpuDesc.pixelFormat = .rgba16Float
        gpuDesc.width = size
        gpuDesc.height = size
        gpuDesc.arrayLength = sliceCount
        gpuDesc.mipmapLevelCount = 1
        gpuDesc.usage = [.shaderRead, .shaderWrite]
        gpuDesc.storageMode = .private

        guard let gpuTex = metal.device.makeTexture(descriptor: gpuDesc) else {
            throw MetalContextError.textureAllocationFailed(width: size, height: size, format: "PSF gpu rgba16Float")
        }

        guard let cb = metal.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            throw MetalContextError.commandQueueUnavailable
        }

        enc.setComputePipelineState(metal.psfFillAlphaPSO)
        enc.setTexture(rawTex, index: 0)
        enc.setTexture(gpuTex, index: 1)
        MetalContext.dispatch3D(
            encoder: enc,
            pipeline: metal.psfFillAlphaPSO,
            width: size,
            height: size,
            depth: sliceCount
        )
        enc.endEncoding()
        try MetalContext.commitAndWait(cb, label: "PSFBankGPU.upload")

        // Precompute exact per-slice energyRGB on CPU
        let n = lensData.texelsPerSlice
        var energies = [SIMD4<Float>]()
        energies.reserveCapacity(sliceCount)
        for s in 0..<sliceCount {
            let start = s * n
            var sumR: Double = 0
            var sumG: Double = 0
            var sumB: Double = 0
            for k in 0..<n {
                let c = lensData.decodedRGB[start + k]
                sumR += Double(c.x)
                sumG += Double(c.y)
                sumB += Double(c.z)
            }
            energies.append(SIMD4<Float>(Float(sumR), Float(sumG), Float(sumB), 1.0))
        }

        let fields = lensData.entry.fieldHeights
        guard let fieldsBuf = fields.withUnsafeBytes({ raw -> (any MTLBuffer)? in
            guard let ptr = raw.baseAddress else { return nil }
            return metal.device.makeBuffer(
                bytes: ptr,
                length: max(MemoryLayout<Float>.stride, raw.count),
                options: .storageModeShared
            )
        }) else {
            throw MetalContextError.textureAllocationFailed(width: fields.count, height: 1, format: "fieldHeights")
        }

        let flatExtents = lensData.flatExtentsMM
        guard let extentsBuf = flatExtents.withUnsafeBytes({ raw -> (any MTLBuffer)? in
            guard let ptr = raw.baseAddress else { return nil }
            return metal.device.makeBuffer(
                bytes: ptr,
                length: max(MemoryLayout<Float>.stride, raw.count),
                options: .storageModeShared
            )
        }) else {
            throw MetalContextError.textureAllocationFailed(width: flatExtents.count, height: 1, format: "extentsMM")
        }

        let option = LensOption.from(entry: lensData.entry)
        return PSFLensGPU(
            data: lensData,
            option: option,
            textureArray: gpuTex,
            fieldHeightsBuffer: fieldsBuf,
            extentsBuffer: extentsBuf,
            sliceEnergies: energies,
            rotatesWithFieldAngle: rotates
        )
    }

    /// Generates fallback lenses backed by `GlassworkCore.SyntheticPSF` (disc + 9 blades)
    /// when `Resources/PSF/manifest.json` is not bundled at runtime.
    private static func makeSyntheticFallbackLenses() throws -> [(PSFLensData, Bool)] {
        let defocusBins: [Float] = [
            -2.4, -1.2, -0.6, -0.3, -0.15, -0.08, -0.04, -0.02, -0.01,
            0.0,
            0.01, 0.02, 0.04, 0.08, 0.15, 0.3, 0.6, 1.2, 2.4,
        ]
        let stops: [Float] = [1.4, 2.0, 2.8, 4.0, 5.6]
        let fieldHeights: [Float] = [0.0]
        let psfSize = 32

        func buildSynthetic(
            id: String,
            name: String,
            focalLengthMM: Float,
            blades: Int,
            curvature: Float
        ) throws -> (PSFLensData, Bool) {
            let synth = SyntheticPSF(
                size: psfSize,
                blades: blades,
                bladeCurvature: curvature,
                paddingFactor: 1.15,
                oversample: 3,
                focalLengthMM: focalLengthMM
            )
            var extentRow: [[Float]] = []
            extentRow.reserveCapacity(defocusBins.count)
            var singleStopTexels: [SIMD3<Float>] = []
            singleStopTexels.reserveCapacity(defocusBins.count * psfSize * psfSize)

            for d in defocusBins {
                let sample = synth.psf(stop: stops[0], defocusMM: d, fieldHeight: 0.0)
                extentRow.append([sample.extentMM])
                singleStopTexels.append(contentsOf: sample.rgb)
            }

            let singleStopBytes = Float16Codec.encodeRGBA(singleStopTexels)
            var allBytes = Data(capacity: singleStopBytes.count * stops.count)
            var extentMM: [[[Float]]] = []
            extentMM.reserveCapacity(stops.count)
            for _ in stops {
                allBytes.append(singleStopBytes)
                extentMM.append(extentRow)
            }

            let entry = PSFLensEntry(
                id: id,
                name: name,
                focalLengthMM: focalLengthMM,
                blades: blades,
                stops: stops,
                defocusMM: defocusBins,
                fieldHeights: fieldHeights,
                extentMM: extentMM,
                file: "\(id).psf"
            )
            let data = try PSFLensData(entry: entry, psfSize: psfSize, rawFloat16Bytes: allBytes)
            return (data, false)
        }

        return [
            try buildSynthetic(
                id: "synthetic-50-9b",
                name: "Synthetic 50mm f/1.4",
                focalLengthMM: 50.0,
                blades: 9,
                curvature: 0.2
            ),
            try buildSynthetic(
                id: "synthetic-85-disc",
                name: "Synthetic 85mm f/1.4",
                focalLengthMM: 85.0,
                blades: 0,
                curvature: 1.0
            ),
        ]
    }
}
