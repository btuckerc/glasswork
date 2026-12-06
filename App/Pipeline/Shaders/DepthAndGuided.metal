#include <metal_stdlib>
using namespace metal;

struct DepthPreprocessParams {
    uint modelWidth;
    uint modelHeight;
    float scaledSrcWidth;
    float scaledSrcHeight;
    float cropOffsetX;
    float cropOffsetY;
    float pad0;
    float pad1;
};

struct GuidedPackParams {
    uint dstWidth;
    uint dstHeight;
    float modelWidth;
    float modelHeight;
    float scaledSrcWidth;
    float scaledSrcHeight;
    float cropOffsetX;
    float cropOffsetY;
    float invDepthToMetricScale;
    float maxMetricInvDepth;
    float pad0;
    float pad1;
};

struct BoxFilterParams {
    uint width;
    uint height;
    int radius;
    int pad0;
};

struct GuidedSolveParams {
    uint width;
    uint height;
    float eps;
    float pad0;
};

struct GuidedApplyParams {
    uint dstWidth;
    uint dstHeight;
    float maxMetricInvDepth;
    float pad0;
};

// Display P3 linear luminance weights (ITU-R / Apple Display P3 D65)
constant float3 kDisplayP3Luma = float3(0.22897456f, 0.69173852f, 0.07928691f);

static inline float linearToSRGBChannel(float c) {
    float x = clamp(c, 0.0f, 1.0f);
    if (x <= 0.0031308f) {
        return 12.92f * x;
    }
    return 1.055f * pow(x, 1.0f / 2.4f) - 0.055f;
}

static inline float3 linearToGammaModelRGB(float3 rgb) {
    // Gentle highlight compression above 1.0 before gamma encoding so HDR inputs
    // retain edge contrast in bright skies/windows for Depth Pro 2.
    float3 c = max(rgb, float3(0.0f));
    float y = dot(c, kDisplayP3Luma);
    if (y > 0.9f) {
        float excess = y - 0.9f;
        float yMapped = 0.9f + 0.1f * (excess / (excess + 0.5f));
        c *= (yMapped / max(y, 1e-6f));
    }
    return float3(
        linearToSRGBChannel(c.r),
        linearToSRGBChannel(c.g),
        linearToSRGBChannel(c.b)
    );
}

static inline float computeGuideLuminance(float3 linearRGB) {
    float y = max(0.0f, dot(max(linearRGB, float3(0.0f)), kDisplayP3Luma));
    // Perceptual compressed luminance in [0, 1) so both shadows and HDR highlights
    // yield well-scaled variance for guided filter eps ~ 1e-3.
    float compressed = y / (1.0f + y);
    return sqrt(compressed);
}

// Fit-scale + center-pad source linear RGB into planar float16 [R; G; B] layout (W_m x 3*H_m)
kernel void depth_preprocess_planar_fp16(
    texture2d<float, access::sample> srcLinearRGB [[texture(0)]],
    texture2d<half, access::write> dstPlanarR16F [[texture(1)]],
    constant DepthPreprocessParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.modelWidth || gid.y >= params.modelHeight) {
        return;
    }

    constexpr sampler linearClamp(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 scaledPos = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f) + float2(params.cropOffsetX, params.cropOffsetY);
    float2 uv = scaledPos / float2(params.scaledSrcWidth, params.scaledSrcHeight);

    float3 linearRGB = srcLinearRGB.sample(linearClamp, uv).rgb;
    float3 gammaRGB = linearToGammaModelRGB(linearRGB);

    uint h = params.modelHeight;
    dstPlanarR16F.write(half4(half(gammaRGB.r), half(0.0h), half(0.0h), half(1.0h)), uint2(gid.x, gid.y));
    dstPlanarR16F.write(half4(half(gammaRGB.g), half(0.0h), half(0.0h), half(1.0h)), uint2(gid.x, gid.y + h));
    dstPlanarR16F.write(half4(half(gammaRGB.b), half(0.0h), half(0.0h), half(1.0h)), uint2(gid.x, gid.y + 2u * h));
}

// Map fit-scaled model inverse_depth back into image coordinates and pack
// guided-filter moments (I, p, I*I, I*p) where p = metric inverse depth (1/z in m^-1).
kernel void guided_pack_moments(
    texture2d<float, access::read> srcLinearRGB [[texture(0)]],
    texture2d<float, access::sample> coarseModelInvDepth [[texture(1)]],
    texture2d<float, access::write> dstMoments [[texture(2)]],
    constant GuidedPackParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
        return;
    }

    float3 linearRGB = srcLinearRGB.read(gid).rgb;
    float guideI = computeGuideLuminance(linearRGB);

    float2 imgUV = (float2(gid) + 0.5f) / float2(float(params.dstWidth), float(params.dstHeight));
    float2 scaledPos = imgUV * float2(params.scaledSrcWidth, params.scaledSrcHeight);
    float2 modelPos = scaledPos - float2(params.cropOffsetX, params.cropOffsetY);
    float2 modelUV = modelPos / float2(params.modelWidth, params.modelHeight);
    float2 halfTexel = float2(0.5f / params.modelWidth, 0.5f / params.modelHeight);
    modelUV = clamp(modelUV, halfTexel, float2(1.0f) - halfTexel);

    constexpr sampler linearClamp(coord::normalized, filter::linear, address::clamp_to_edge);
    float rawInvDepth = coarseModelInvDepth.sample(linearClamp, modelUV).r;
    float metricInvZ = max(0.0f, rawInvDepth * params.invDepthToMetricScale);
    if (!isfinite(metricInvZ)) {
        metricInvZ = 0.0f;
    }
    metricInvZ = min(metricInvZ, params.maxMetricInvDepth);

    dstMoments.write(float4(guideI, metricInvZ, guideI * guideI, guideI * metricInvZ), gid);
}

kernel void box_filter_h_rgba32f(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant BoxFilterParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    int maxX = int(params.width) - 1;
    int x0 = max(0, int(gid.x) - params.radius);
    int x1 = min(maxX, int(gid.x) + params.radius);
    float4 sum = float4(0.0f);
    for (int x = x0; x <= x1; ++x) {
        sum += src.read(uint2(uint(x), gid.y));
    }
    float count = float(x1 - x0 + 1);
    dst.write(sum / count, gid);
}

kernel void box_filter_v_rgba32f(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant BoxFilterParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    int maxY = int(params.height) - 1;
    int y0 = max(0, int(gid.y) - params.radius);
    int y1 = min(maxY, int(gid.y) + params.radius);
    float4 sum = float4(0.0f);
    for (int y = y0; y <= y1; ++y) {
        sum += src.read(uint2(gid.x, uint(y)));
    }
    float count = float(y1 - y0 + 1);
    dst.write(sum / count, gid);
}

kernel void guided_solve_ab(
    texture2d<float, access::read> meanMoments [[texture(0)]],
    texture2d<float, access::write> dstAB [[texture(1)]],
    constant GuidedSolveParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    float4 m = meanMoments.read(gid);
    float meanI = m.x;
    float meanP = m.y;
    float corrI = m.z;
    float corrIp = m.w;

    float varI = max(0.0f, corrI - meanI * meanI);
    float covIp = corrIp - meanI * meanP;
    float a = covIp / (varI + params.eps);
    float b = meanP - a * meanI;

    dstAB.write(float4(a, b, 0.0f, 0.0f), gid);
}

kernel void box_filter_h_rg32f(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant BoxFilterParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    int maxX = int(params.width) - 1;
    int x0 = max(0, int(gid.x) - params.radius);
    int x1 = min(maxX, int(gid.x) + params.radius);
    float2 sum = float2(0.0f);
    for (int x = x0; x <= x1; ++x) {
        sum += src.read(uint2(uint(x), gid.y)).rg;
    }
    float count = float(x1 - x0 + 1);
    dst.write(float4(sum / count, 0.0f, 0.0f), gid);
}

kernel void box_filter_v_rg32f(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant BoxFilterParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    int maxY = int(params.height) - 1;
    int y0 = max(0, int(gid.y) - params.radius);
    int y1 = min(maxY, int(gid.y) + params.radius);
    float2 sum = float2(0.0f);
    for (int y = y0; y <= y1; ++y) {
        sum += src.read(uint2(gid.x, uint(y))).rg;
    }
    float count = float(y1 - y0 + 1);
    dst.write(float4(sum / count, 0.0f, 0.0f), gid);
}

// Evaluate filtered inverse depth at any resolution (preview or full 12 MP export)
// and convert metric inverse depth -> metric depth in meters (0 -> INFINITY).
kernel void guided_apply_to_depth(
    texture2d<float, access::read> srcLinearRGB [[texture(0)]],
    texture2d<float, access::sample> meanAB [[texture(1)]],
    texture2d<float, access::write> dstDepthMeters [[texture(2)]],
    constant GuidedApplyParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
        return;
    }

    float3 linearRGB = srcLinearRGB.read(gid).rgb;
    float guideI = computeGuideLuminance(linearRGB);

    constexpr sampler linearClamp(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5f) / float2(float(params.dstWidth), float(params.dstHeight));
    float2 ab = meanAB.sample(linearClamp, uv).rg;

    float filteredInvZ = clamp(ab.x * guideI + ab.y, 0.0f, params.maxMetricInvDepth);
    float depthM = (filteredInvZ > 1e-6f) ? (1.0f / filteredInvZ) : INFINITY;
    dstDepthMeters.write(float4(depthM, 0.0f, 0.0f, 0.0f), gid);
}
