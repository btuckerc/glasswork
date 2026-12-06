#include <metal_stdlib>
using namespace metal;

struct DisplayUniforms {
    float2 imageScale;
    float2 imageOffset;
    uint mode; // 0 = EDR linear P3 image, 1 = Turbo depth visualization
    float edrHeadroom;
    float focusDistanceMeters;
    uint skipToneMap; // 0 = apply softRollOffEDR (native, original, or renderedInput), 1 = profile tone curve already produced display-linear [0, 1]
};

struct DisplayVertexOut {
    float4 position [[position]];
    float2 uv;
};

// Full-screen triangle (3 vertices, no vertex buffer required)
vertex DisplayVertexOut display_vertex(uint vid [[vertex_id]]) {
    float2 pos[3] = {
        float2(-1.0f, -1.0f),
        float2( 3.0f, -1.0f),
        float2(-1.0f,  3.0f)
    };
    float2 uv[3] = {
        float2(0.0f, 1.0f),
        float2(2.0f, 1.0f),
        float2(0.0f, -1.0f)
    };
    DisplayVertexOut out;
    out.position = float4(pos[vid], 0.0f, 1.0f);
    out.uv = uv[vid];
    return out;
}

static inline float3 srgbToLinear(float3 c) {
    float3 low = c / 12.92f;
    float3 high = pow((c + 0.055f) / 1.055f, float3(2.4f));
    return select(high, low, c <= float3(0.04045f));
}

static inline float3 displayTurboSRGB(float t) {
    float x = clamp(t, 0.0f, 1.0f);
    const float4 kRedVec4   = float4( 0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f);
    const float4 kGreenVec4 = float4( 0.09140261f, 2.19418839f,   4.84296658f, -14.18503333f);
    const float4 kBlueVec4  = float4( 0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f);
    const float2 kRedVec2   = float2(-152.94239396f, 59.28637943f);
    const float2 kGreenVec2 = float2(   4.27729857f,  2.82956604f);
    const float2 kBlueVec2  = float2( -89.90310912f, 27.34824973f);

    float4 v4 = float4(1.0f, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return clamp(float3(
        dot(v4, kRedVec4)   + dot(v2, kRedVec2),
        dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
        dot(v4, kBlueVec4)  + dot(v2, kBlueVec2)
    ), float3(0.0f), float3(1.0f));
}

static inline float3 softRollOffEDR(float3 rgb, float headroom) {
    float3 c = max(rgb, float3(0.0f));
    float y = dot(c, float3(0.22897456f, 0.69173852f, 0.07928691f));
    if (y <= 1e-6f) {
        return float3(0.0f);
    }
    float knee = 0.85f;
    float ceiling = max(headroom, 1.0f);
    float yMapped = y;
    if (y > knee) {
        float excess = y - knee;
        float span = max(ceiling - knee, 0.15f);
        yMapped = knee + span * (excess / (excess + span));
    }
    return c * (yMapped / y);
}

fragment float4 display_fragment(
    DisplayVertexOut in [[stage_in]],
    texture2d<float, access::sample> imageTex [[texture(0)]],
    texture2d<float, access::sample> depthTex [[texture(1)]],
    constant DisplayUniforms& uniforms [[buffer(0)]]
) {
    float2 imgUV = (in.uv - uniforms.imageOffset) / uniforms.imageScale;
    if (imgUV.x < 0.0f || imgUV.x > 1.0f || imgUV.y < 0.0f || imgUV.y > 1.0f) {
        // Near-black camera-tool backdrop (#09090B in linear)
        return float4(0.0028f, 0.0028f, 0.0033f, 1.0f);
    }

    constexpr sampler linearClamp(coord::normalized, filter::linear, address::clamp_to_edge);

    if (uniforms.mode == 1u) {
        float z = depthTex.sample(linearClamp, imgUV).r;
        float t = 0.0f;
        if (isfinite(z) && z > 0.0f) {
            float refZ = max(uniforms.focusDistanceMeters, 0.25f);
            t = refZ / (refZ + z);
        }
        float3 srgb = displayTurboSRGB(t);
        // Convert Turbo sRGB into extended linear Display P3 (close to sRGB linear)
        return float4(srgbToLinear(srgb), 1.0f);
    }

    float3 linearP3 = imageTex.sample(linearClamp, imgUV).rgb;
    if (uniforms.skipToneMap != 0u) {
        return float4(clamp(linearP3, float3(0.0f), float3(1.0f)), 1.0f);
    }
    float3 rolled = softRollOffEDR(linearP3, uniforms.edrHeadroom);
    return float4(rolled, 1.0f);
}
