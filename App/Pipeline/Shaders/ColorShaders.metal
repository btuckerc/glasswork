#include <metal_stdlib>
using namespace metal;

struct ColorProfileParams {
    uint width;
    uint height;
    float exposure;
    float chromaStrength;   // 1.0 for raw, 0.6 for renderedInput, 0.0 when no chroma map
    uint hasMono;           // 0 or 1
    uint hasTone;           // 0 or 1
    uint toneMode;          // 0 = perChannel, 1 = luminance
    uint renderedInput;     // 0 = ProRAW scene-linear, 1 = already-rendered (HEIC/JPEG/PNG)
    uint toneKnotCount;     // number of float4 knots in buffer(1)
    uint hueNodes;          // number of hue nodes per lightness band (0 when no chroma map)
    uint bandCount;         // number of lightness bands (0 when no chroma map)
    uint pad0;
    float4 monoWeights;     // (wR, wG, wB, 0)
};

constant float kColorPi = 3.14159265358979323846f;
constant float kNeutralChromaEps = 1e-6f;

// Display P3 (D65) luminance weights and OklabP3 matrices matching GlassworkCore.OklabP3.
constant float3 kP3Luma = float3(0.22897456f, 0.69173852f, 0.07928691f);

constant float3 kP3ToLMSRow0 = float3(0.4813798544f, 0.4621183697f, 0.0565017758f);
constant float3 kP3ToLMSRow1 = float3(0.2288319449f, 0.6532168128f, 0.1179512422f);
constant float3 kP3ToLMSRow2 = float3(0.0839457557f, 0.2241652689f, 0.6918889754f);

constant float3 kLMSToP3Row0 = float3(3.1277689867f, -2.2571357955f, 0.1293668086f);
constant float3 kLMSToP3Row1 = float3(-1.0910090474f, 2.4133317583f, -0.3223227107f);
constant float3 kLMSToP3Row2 = float3(-0.0260108132f, -0.5080413257f, 1.5340521389f);

constant float3 kLMSToLabRow0 = float3(0.2104542553f, 0.7936177850f, -0.0040720468f);
constant float3 kLMSToLabRow1 = float3(1.9779984951f, -2.4285922050f, 0.4505937099f);
constant float3 kLMSToLabRow2 = float3(0.0259040371f, 0.7827717662f, -0.8086757660f);

constant float3 kLabToLMSRow0 = float3(1.0f, 0.3963377774f, 0.2158037573f);
constant float3 kLabToLMSRow1 = float3(1.0f, -0.1055613458f, -0.0638541728f);
constant float3 kLabToLMSRow2 = float3(1.0f, -0.0894841775f, -1.2914855480f);

static inline float signedCbrt(float x) {
    float ax = abs(x);
    if (ax == 0.0f || !isfinite(ax)) {
        return x;
    }
    float r = pow(ax, 1.0f / 3.0f);
    // One Newton refinement step to maintain full float32 accuracy under fast-math.
    if (r > 0.0f && isfinite(r)) {
        r = (2.0f * r + ax / (r * r)) * (1.0f / 3.0f);
    }
    return (x < 0.0f) ? -r : r;
}

static inline float3 p3ToOklab(float3 rgb) {
    float l = signedCbrt(dot(kP3ToLMSRow0, rgb));
    float m = signedCbrt(dot(kP3ToLMSRow1, rgb));
    float s = signedCbrt(dot(kP3ToLMSRow2, rgb));
    float3 lms = float3(l, m, s);
    return float3(
        dot(kLMSToLabRow0, lms),
        dot(kLMSToLabRow1, lms),
        dot(kLMSToLabRow2, lms)
    );
}

static inline float3 oklabToP3(float3 lab) {
    float lc = dot(kLabToLMSRow0, lab);
    float mc = dot(kLabToLMSRow1, lab);
    float sc = dot(kLabToLMSRow2, lab);
    float3 lms = float3(lc * lc * lc, mc * mc * mc, sc * sc * sc);
    return float3(
        dot(kLMSToP3Row0, lms),
        dot(kLMSToP3Row1, lms),
        dot(kLMSToP3Row2, lms)
    );
}

// Evaluates monotone cubic Hermite spline (Fritsch-Carlson tangents precomputed on CPU).
// Each knot float4 stores (log2X, y, tangent, 0).
static inline float evaluateToneCurve(
    float x,
    constant float4* knots,
    uint knotCount
) {
    if (isnan(x) || x <= 0.0f) {
        return 0.0f;
    }
    if (isinf(x)) {
        return knots[knotCount - 1u].y;
    }
    float u = log2(x);
    if (u <= knots[0].x) {
        return knots[0].y;
    }
    if (u >= knots[knotCount - 1u].x) {
        return knots[knotCount - 1u].y;
    }

    uint lo = 0u;
    uint hi = knotCount - 1u;
    while (hi - lo > 1u) {
        uint mid = (lo + hi) >> 1;
        if (knots[mid].x <= u) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    float4 k0 = knots[lo];
    float4 k1 = knots[lo + 1u];
    float h = k1.x - k0.x;
    float t = (u - k0.x) / h;
    float t2 = t * t;
    float t3 = t2 * t;
    float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
    float h10 = t3 - 2.0f * t2 + t;
    float h01 = -2.0f * t3 + 3.0f * t2;
    float h11 = t3 - t2;
    return h00 * k0.y + h10 * h * k0.z + h01 * k1.y + h11 * h * k1.z;
}

static inline float3 applyToneCurve(
    float3 rgb,
    float exposure,
    uint toneMode,
    constant float4* knots,
    uint knotCount
) {
    float3 x = max(rgb * exposure, float3(0.0f));
    if (toneMode == 1u) {
        float y = dot(kP3Luma, x);
        if (y <= 1e-8f) {
            return float3(0.0f);
        }
        float ty = evaluateToneCurve(y, knots, knotCount);
        return clamp(x * (ty / y), float3(0.0f), float3(1.0f));
    }
    return clamp(float3(
        evaluateToneCurve(x.r, knots, knotCount),
        evaluateToneCurve(x.g, knots, knotCount),
        evaluateToneCurve(x.b, knots, knotCount)
    ), float3(0.0f), float3(1.0f));
}

static inline float2 sampleChromaMap(
    float hueDeg,
    float lightness,
    uint hueNodes,
    uint bandCount,
    constant float* bandCenters,
    constant float2* chromaTable
) {
    int nH = int(hueNodes);
    float u = hueDeg * (float(nH) / 360.0f);
    float floorU = floor(u);
    int j0 = ((int(floorU) % nH) + nH) % nH;
    int j1 = (j0 + 1) % nH;
    float fh = u - floorU;

    uint uj0 = uint(j0);
    uint uj1 = uint(j1);
    if (bandCount == 1u) {
        return mix(chromaTable[uj0], chromaTable[uj1], fh);
    }

    uint b0 = 0u;
    uint b1 = 0u;
    float tb = 0.0f;
    if (lightness <= bandCenters[0]) {
        b0 = 0u;
        b1 = 0u;
        tb = 0.0f;
    } else if (lightness >= bandCenters[bandCount - 1u]) {
        b0 = bandCount - 1u;
        b1 = bandCount - 1u;
        tb = 0.0f;
    } else {
        uint idx = 0u;
        while (idx + 1u < bandCount - 1u && lightness > bandCenters[idx + 1u]) {
            idx += 1u;
        }
        b0 = idx;
        b1 = idx + 1u;
        tb = (lightness - bandCenters[b0]) / (bandCenters[b1] - bandCenters[b0]);
    }

    float2 row0 = mix(chromaTable[b0 * hueNodes + uj0], chromaTable[b0 * hueNodes + uj1], fh);
    float2 row1 = mix(chromaTable[b1 * hueNodes + uj0], chromaTable[b1 * hueNodes + uj1], fh);
    return mix(row0, row1, tb);
}

static inline float3 applyChromaMap(
    float3 rgb,
    float strength,
    uint hueNodes,
    uint bandCount,
    constant float* bandCenters,
    constant float2* chromaTable,
    bool clampUpper
) {
    float3 nonNeg = max(rgb, float3(0.0f));
    float maxComp = max(nonNeg.r, max(nonNeg.g, nonNeg.b));
    float scale = clampUpper ? 1.0f : max(1.0f, maxComp);
    float3 norm = (scale > 1.0f) ? (nonNeg / scale) : nonNeg;
    float3 lab = p3ToOklab(norm);
    float c = length(float2(lab.y, lab.z));
    if (c <= kNeutralChromaEps) {
        return clampUpper ? clamp(nonNeg, float3(0.0f), float3(1.0f)) : nonNeg;
    }

    float hRad = atan2(lab.z, lab.y);
    float hDeg = hRad * (180.0f / kColorPi);
    if (hDeg < 0.0f) {
        hDeg += 360.0f;
    }
    if (hDeg >= 360.0f) {
        hDeg -= 360.0f;
    }

    float2 sampled = sampleChromaMap(hDeg, lab.x, hueNodes, bandCount, bandCenters, chromaTable);
    float gEff = 1.0f + strength * (sampled.x - 1.0f);
    float sEffRad = strength * sampled.y * (kColorPi / 180.0f);
    float cPrime = max(0.0f, c * gEff);
    float hPrime = hRad + sEffRad;
    float3 labPrime = float3(lab.x, cPrime * cos(hPrime), cPrime * sin(hPrime));
    float3 mapped = oklabToP3(labPrime);
    if (clampUpper) {
        return clamp(mapped, float3(0.0f), float3(1.0f));
    }
    return max(mapped, float3(0.0f)) * scale;
}

// Camera-rendering colour profile pass mirroring GlassworkCore.ColorProfile.apply(_:renderedInput:).
// Outputs display-linear Display P3 clamped to [0, 1] for raw inputs (renderedInput == 0),
// and non-negative extended linear Display P3 (no upper clamp) for already-rendered inputs (renderedInput == 1).
kernel void color_profile_apply(
    texture2d<float, access::read> srcRGB [[texture(0)]],
    texture2d<half, access::write> dstRGB [[texture(1)]],
    constant ColorProfileParams& params [[buffer(0)]],
    constant float4* toneKnots [[buffer(1)]],
    constant float* bandCenters [[buffer(2)]],
    constant float2* chromaTable [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    float3 cur = srcRGB.read(gid).rgb;

    if (params.hasMono != 0u) {
        float y = max(0.0f, dot(params.monoWeights.xyz, cur));
        cur = float3(y, y, y);
    }

    bool clampUpper = (params.renderedInput == 0u);
    if (clampUpper) {
        if (params.hasTone != 0u && params.toneKnotCount >= 2u) {
            cur = applyToneCurve(cur, params.exposure, params.toneMode, toneKnots, params.toneKnotCount);
        } else {
            cur = clamp(cur * params.exposure, float3(0.0f), float3(1.0f));
        }
    }

    if (params.hueNodes > 0u && params.bandCount > 0u && params.chromaStrength > 0.0f) {
        cur = applyChromaMap(
            cur,
            params.chromaStrength,
            params.hueNodes,
            params.bandCount,
            bandCenters,
            chromaTable,
            clampUpper
        );
    }

    cur = clampUpper ? clamp(cur, float3(0.0f), float3(1.0f)) : max(cur, float3(0.0f));
    dstRGB.write(half4(half3(cur), half(1.0h)), gid);
}
