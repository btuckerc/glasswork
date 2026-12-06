import Foundation
import simd

// Uniform structs shared by Swift and Metal shaders.
// Every struct uses explicit 4-byte/16-byte aligned scalar & SIMD2/SIMD4 types (no SIMD3)
// so Swift and Metal memory layouts match identically.

struct DepthPreprocessParams {
    var modelWidth: UInt32
    var modelHeight: UInt32
    var scaledSrcWidth: Float
    var scaledSrcHeight: Float
    var cropOffsetX: Float
    var cropOffsetY: Float
    var pad0: Float = 0
    var pad1: Float = 0
}

struct GuidedPackParams {
    var dstWidth: UInt32
    var dstHeight: UInt32
    var modelWidth: Float
    var modelHeight: Float
    var scaledSrcWidth: Float
    var scaledSrcHeight: Float
    var cropOffsetX: Float
    var cropOffsetY: Float
    var invDepthToMetricScale: Float // W_model / fPx_model
    var maxMetricInvDepth: Float
    var pad0: Float = 0
    var pad1: Float = 0
}

struct BoxFilterParams {
    var width: UInt32
    var height: UInt32
    var radius: Int32
    var pad0: Int32 = 0
}

struct GuidedSolveParams {
    var width: UInt32
    var height: UInt32
    var eps: Float
    var pad0: Float = 0
}

struct GuidedApplyParams {
    var dstWidth: UInt32
    var dstHeight: UInt32
    var maxMetricInvDepth: Float
    var pad0: Float = 0
}

struct PSFBlendParams {
    var psfSize: UInt32
    var fieldCount: UInt32
    var sliceBase0: UInt32 // (stopIndex * defocusCount + defocus0) * fieldCount
    var sliceBase1: UInt32 // (stopIndex * defocusCount + defocus1) * fieldCount
    var defocusT: Float
    var pad0: Float = 0
    var pad1: Float = 0
    var pad2: Float = 0
}

struct CoCParams {
    var width: UInt32
    var height: UInt32
    var cInfPx: Float
    var focusDistanceMeters: Float
    var kMinus1TimesZf: Float
    var pad0: Float = 0
    var pad1: Float = 0
    var pad2: Float = 0
}

struct ClassifyParams {
    var width: UInt32
    var height: UInt32
    var layerCount: UInt32
    var zeroIndex: UInt32
    var deadZonePx: Float
    var pad0: Float = 0
    var pad1: Float = 0
    var pad2: Float = 0
}

struct BokehStatsBuffer {
    static let activeMaskWordCount = 6
    static let maxTrackedLayers = activeMaskWordCount * 32 // 192 (>= LayerPlan max of 129)

    var maxAbsCoCUInt: UInt32
    var minPixelLayer: UInt32
    var activeMask0: UInt32
    var activeMask1: UInt32
    var activeMask2: UInt32
    var activeMask3: UInt32
    var activeMask4: UInt32
    var activeMask5: UInt32
}

struct LayerIndexParams {
    var width: UInt32
    var height: UInt32
    var layerIndex: UInt32
    var useOcclusionFill: UInt32
}

struct PullPushDownParams {
    var srcWidth: UInt32
    var srcHeight: UInt32
    var dstWidth: UInt32
    var dstHeight: UInt32
}

struct PullPushUpParams {
    var srcWidth: UInt32
    var srcHeight: UInt32
    var dstWidth: UInt32
    var dstHeight: UInt32
}

struct BoxDownsampleParams {
    var srcWidth: UInt32
    var srcHeight: UInt32
    var dstWidth: UInt32
    var dstHeight: UInt32
    var scale: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

struct ConvolveParams {
    var width: UInt32
    var height: UInt32
    var psfSize: UInt32
    var fieldCount: UInt32
    var sliceBase0: UInt32
    var sliceBase1: UInt32
    var defocusT: Float
    var extentScale: Float
    var effectivePxPerMM: Float
    var maxMipLOD: Float
    var maxTapRadius: Int32
    var rotatesWithFieldAngle: UInt32
    var yOffset: UInt32 = 0
    var stripHeight: UInt32 = 0
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
}

struct CompositeParams {
    var dstWidth: UInt32
    var dstHeight: UInt32
    var srcWidth: UInt32
    var srcHeight: UInt32
}

struct DisplayUniforms {
    var imageScale: SIMD2<Float>   // UV scale for aspect-fit
    var imageOffset: SIMD2<Float>  // UV offset for aspect-fit
    var mode: UInt32               // 0 = rendered/original EDR, 1 = depth turbo
    var edrHeadroom: Float
    var focusDistanceMeters: Float
    var skipToneMap: UInt32 = 0    // 0 = apply softRollOffEDR (native/original/renderedInput), 1 = profile tone curve already produced [0, 1]
}

struct ExportToneMapParams {
    var width: UInt32
    var height: UInt32
    var applySRGBOETF: UInt32 // 0 = keep linear P3 (for CIImage), 1 = encode sRGB
    var pad0: UInt32 = 0
}

struct DepthTurboParams {
    var width: UInt32
    var height: UInt32
    var focusDistanceMeters: Float
    var pad0: Float = 0
}

struct ColorProfileParams {
    var width: UInt32
    var height: UInt32
    var exposure: Float
    var chromaStrength: Float
    var hasMono: UInt32
    var hasTone: UInt32
    var toneMode: UInt32
    var renderedInput: UInt32
    var toneKnotCount: UInt32
    var hueNodes: UInt32
    var bandCount: UInt32
    var pad0: UInt32 = 0
    var monoWeights: SIMD4<Float>
}
