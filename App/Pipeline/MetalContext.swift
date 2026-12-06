import CoreImage
import Foundation
import Metal

enum MetalContextError: Error, LocalizedError {
    case metalUnavailable
    case commandQueueUnavailable
    case commandEncoderUnavailable(String)
    case commandBufferFailed(String)
    case libraryUnavailable
    case missingFunction(String)
    case textureAllocationFailed(width: Int, height: Int, format: String)

    var errorDescription: String? {
        switch self {
        case .metalUnavailable:
            return "Metal GPU device is unavailable."
        case .commandQueueUnavailable:
            return "Failed to create Metal command queue."
        case .commandEncoderUnavailable(let name):
            return "Failed to create Metal command encoder (\(name))."
        case .commandBufferFailed(let detail):
            return "Metal GPU execution failed (\(detail))."
        case .libraryUnavailable:
            return "Failed to load default Metal shader library."
        case .missingFunction(let name):
            return "Missing Metal shader function: \(name)."
        case .textureAllocationFailed(let width, let height, let format):
            return "Failed to allocate \(width)x\(height) \(format) Metal texture."
        }
    }
}

/// Holds the Metal device, command queue, shared CIContext, and precompiled pipeline states.
/// Owned inside `GlassworkEngine` (single actor) for render/compute work; display view also
/// creates its own render pipeline on the same device.
final class MetalContext {
    let device: any MTLDevice
    let commandQueue: any MTLCommandQueue
    let library: any MTLLibrary
    let ciContext: CIContext
    let extendedLinearP3: CGColorSpace
    let displayP3: CGColorSpace
    let sRGB: CGColorSpace

    // Depth & Guided Filter pipelines
    let depthPreprocessPSO: any MTLComputePipelineState
    let guidedPackMomentsPSO: any MTLComputePipelineState
    let boxFilterHRGBA32PSO: any MTLComputePipelineState
    let boxFilterVRGBA32PSO: any MTLComputePipelineState
    let guidedSolveABPSO: any MTLComputePipelineState
    let boxFilterHRG32PSO: any MTLComputePipelineState
    let boxFilterVRG32PSO: any MTLComputePipelineState
    let guidedApplyToDepthPSO: any MTLComputePipelineState

    // Bokeh & PSF pipelines
    let psfFillAlphaPSO: any MTLComputePipelineState
    let psfBlendDefocusPSO: any MTLComputePipelineState
    let bokehComputeCoCPSO: any MTLComputePipelineState
    let bokehClassifyLayersPSO: any MTLComputePipelineState
    let bokehLayerInitPullPSO: any MTLComputePipelineState
    let bokehPullDownPSO: any MTLComputePipelineState
    let bokehPushUpPSO: any MTLComputePipelineState
    let bokehLayerAssemblePSO: any MTLComputePipelineState
    let bokehBoxDownsamplePSO: any MTLComputePipelineState
    let bokehConvolveLayerPSO: any MTLComputePipelineState
    let bokehCompositeLayerPSO: any MTLComputePipelineState
    let bokehCompositeZeroLayerPSO: any MTLComputePipelineState
    let exportToneMapP3PSO: any MTLComputePipelineState
    let depthRenderTurboPSO: any MTLComputePipelineState
    let colorProfileApplyPSO: any MTLComputePipelineState

    init(device: (any MTLDevice)? = nil) throws {
        guard let mtlDevice = device ?? MTLCreateSystemDefaultDevice() else {
            throw MetalContextError.metalUnavailable
        }
        guard let queue = mtlDevice.makeCommandQueue() else {
            throw MetalContextError.commandQueueUnavailable
        }
        guard let lib = mtlDevice.makeDefaultLibrary() else {
            throw MetalContextError.libraryUnavailable
        }
        guard let extLinearP3 = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3),
              let dispP3 = CGColorSpace(name: CGColorSpace.displayP3),
              let srgbCS = CGColorSpace(name: CGColorSpace.sRGB)
        else {
            throw MetalContextError.metalUnavailable
        }

        self.device = mtlDevice
        self.commandQueue = queue
        self.library = lib
        self.extendedLinearP3 = extLinearP3
        self.displayP3 = dispP3
        self.sRGB = srgbCS

        self.ciContext = CIContext(
            mtlDevice: mtlDevice,
            options: [
                .workingFormat: CIFormat.RGBAh,
                .workingColorSpace: extLinearP3,
                .cacheIntermediates: false,
            ]
        )

        func makeCompute(_ name: String) throws -> any MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw MetalContextError.missingFunction(name)
            }
            return try mtlDevice.makeComputePipelineState(function: fn)
        }

        self.depthPreprocessPSO = try makeCompute("depth_preprocess_planar_fp16")
        self.guidedPackMomentsPSO = try makeCompute("guided_pack_moments")
        self.boxFilterHRGBA32PSO = try makeCompute("box_filter_h_rgba32f")
        self.boxFilterVRGBA32PSO = try makeCompute("box_filter_v_rgba32f")
        self.guidedSolveABPSO = try makeCompute("guided_solve_ab")
        self.boxFilterHRG32PSO = try makeCompute("box_filter_h_rg32f")
        self.boxFilterVRG32PSO = try makeCompute("box_filter_v_rg32f")
        self.guidedApplyToDepthPSO = try makeCompute("guided_apply_to_depth")

        self.psfFillAlphaPSO = try makeCompute("psf_fill_alpha")
        self.psfBlendDefocusPSO = try makeCompute("psf_blend_defocus_slices")
        self.bokehComputeCoCPSO = try makeCompute("bokeh_compute_coc")
        self.bokehClassifyLayersPSO = try makeCompute("bokeh_classify_layers")
        self.bokehLayerInitPullPSO = try makeCompute("bokeh_layer_init_pull")
        self.bokehPullDownPSO = try makeCompute("bokeh_pull_down")
        self.bokehPushUpPSO = try makeCompute("bokeh_push_up")
        self.bokehLayerAssemblePSO = try makeCompute("bokeh_layer_assemble")
        self.bokehBoxDownsamplePSO = try makeCompute("bokeh_box_downsample")
        self.bokehConvolveLayerPSO = try makeCompute("bokeh_convolve_layer")
        self.bokehCompositeLayerPSO = try makeCompute("bokeh_composite_layer")
        self.bokehCompositeZeroLayerPSO = try makeCompute("bokeh_composite_zero_layer")
        self.exportToneMapP3PSO = try makeCompute("export_tonemap_p3")
        self.depthRenderTurboPSO = try makeCompute("depth_render_turbo")
        self.colorProfileApplyPSO = try makeCompute("color_profile_apply")
    }

    func makeTexture2D(
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat,
        usage: MTLTextureUsage = [.shaderRead, .shaderWrite],
        storageMode: MTLStorageMode = .private,
        mipmapped: Bool = false
    ) throws -> any MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: max(1, width),
            height: max(1, height),
            mipmapped: mipmapped
        )
        desc.usage = usage
        desc.storageMode = storageMode
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw MetalContextError.textureAllocationFailed(
                width: width,
                height: height,
                format: "\(pixelFormat.rawValue)"
            )
        }
        return tex
    }

    static func checkCommandBuffer(_ commandBuffer: any MTLCommandBuffer, label: String = "Metal") throws {
        if commandBuffer.status == .error {
            let detail = commandBuffer.error?.localizedDescription ?? "Unknown GPU error"
            throw MetalContextError.commandBufferFailed("\(label): \(detail)")
        }
    }

    static func commitAndWait(_ commandBuffer: any MTLCommandBuffer, label: String = "Metal") throws {
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        try checkCommandBuffer(commandBuffer, label: label)
    }

    static func dispatch2D(
        encoder: any MTLComputeCommandEncoder,
        pipeline: any MTLComputePipelineState,
        width: Int,
        height: Int
    ) {
        let w = min(16, pipeline.threadExecutionWidth)
        let h = max(1, min(16, pipeline.maxTotalThreadsPerThreadgroup / w))
        let tgSize = MTLSize(width: w, height: h, depth: 1)
        let gridSize = MTLSize(
            width: (width + w - 1) / w,
            height: (height + h - 1) / h,
            depth: 1
        )
        encoder.dispatchThreadgroups(gridSize, threadsPerThreadgroup: tgSize)
    }

    static func dispatch3D(
        encoder: any MTLComputeCommandEncoder,
        pipeline: any MTLComputePipelineState,
        width: Int,
        height: Int,
        depth: Int
    ) {
        let w = min(8, pipeline.threadExecutionWidth)
        let h = max(1, min(8, pipeline.maxTotalThreadsPerThreadgroup / w))
        let tgSize = MTLSize(width: w, height: h, depth: 1)
        let gridSize = MTLSize(
            width: (width + w - 1) / w,
            height: (height + h - 1) / h,
            depth: max(1, depth)
        )
        encoder.dispatchThreadgroups(gridSize, threadsPerThreadgroup: tgSize)
    }

    static func makeDisplayRenderPipeline(
        device: any MTLDevice,
        colorPixelFormat: MTLPixelFormat
    ) throws -> any MTLRenderPipelineState {
        guard let lib = device.makeDefaultLibrary() else {
            throw MetalContextError.libraryUnavailable
        }
        guard let vert = lib.makeFunction(name: "display_vertex") else {
            throw MetalContextError.missingFunction("display_vertex")
        }
        guard let frag = lib.makeFunction(name: "display_fragment") else {
            throw MetalContextError.missingFunction("display_fragment")
        }
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vert
        desc.fragmentFunction = frag
        desc.colorAttachments[0].pixelFormat = colorPixelFormat
        return try device.makeRenderPipelineState(descriptor: desc)
    }
}
