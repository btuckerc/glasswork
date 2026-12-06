#include <metal_stdlib>
using namespace metal;

struct PSFBlendParams {
    uint psfSize;
    uint fieldCount;
    uint sliceBase0;
    uint sliceBase1;
    float defocusT;
    float pad0;
    float pad1;
    float pad2;
};

struct CoCParams {
    uint width;
    uint height;
    float cInfPx;
    float focusDistanceMeters;
    float kMinus1TimesZf;
    float pad0;
    float pad1;
    float pad2;
};

struct ClassifyParams {
    uint width;
    uint height;
    uint layerCount;
    uint zeroIndex;
    float deadZonePx;
    float pad0;
    float pad1;
    float pad2;
};

struct LayerIndexParams {
    uint width;
    uint height;
    uint layerIndex;
    uint useOcclusionFill;
};

struct PullPushDownParams {
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
};

struct PullPushUpParams {
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
};

struct BoxDownsampleParams {
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
    uint scale;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ConvolveParams {
    uint width;
    uint height;
    uint psfSize;
    uint fieldCount;
    uint sliceBase0;
    uint sliceBase1;
    float defocusT;
    float extentScale;
    float effectivePxPerMM;
    float maxMipLOD;
    int maxTapRadius;
    uint rotatesWithFieldAngle;
    uint yOffset;
    uint stripHeight;
    uint pad0;
    uint pad1;
};

struct CompositeParams {
    uint dstWidth;
    uint dstHeight;
    uint srcWidth;
    uint srcHeight;
};

struct ExportToneMapParams {
    uint width;
    uint height;
    uint applySRGBOETF;
    uint pad0;
};

struct DepthTurboParams {
    uint width;
    uint height;
    float focusDistanceMeters;
    float pad0;
};

// Fill alpha = mean(r, g, b) on mip 0 of a PSF texture2d_array (matching ReferenceRenderer)
kernel void psf_fill_alpha(
    texture2d_array<half, access::read> psfRaw [[texture(0)]],
    texture2d_array<half, access::write> psfOut [[texture(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= psfOut.get_width() || gid.y >= psfOut.get_height() || gid.z >= psfOut.get_array_size()) {
        return;
    }
    half4 c = psfRaw.read(gid.xy, gid.z);
    half meanRGB = (c.r + c.g + c.b) * half(1.0h / 3.0h);
    psfOut.write(half4(c.rgb, meanRGB), gid.xy, gid.z);
}

// Blend adjacent defocus bins (sliceBase0, sliceBase1) for all field heights into layerPSF
kernel void psf_blend_defocus_slices(
    texture2d_array<half, access::read> psfBank [[texture(0)]],
    texture2d_array<half, access::write> layerPSF [[texture(1)]],
    constant PSFBlendParams& params [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.psfSize || gid.y >= params.psfSize || gid.z >= params.fieldCount) {
        return;
    }
    uint s0 = params.sliceBase0 + gid.z;
    uint s1 = params.sliceBase1 + gid.z;
    half4 v0 = psfBank.read(gid.xy, s0);
    if (s0 == s1 || params.defocusT <= 1e-6f) {
        layerPSF.write(v0, gid.xy, gid.z);
    } else {
        half4 v1 = psfBank.read(gid.xy, s1);
        half t = half(params.defocusT);
        half4 blended = mix(v0, v1, t);
        layerPSF.write(blended, gid.xy, gid.z);
    }
}

// Step 1: Signed per-pixel CoC (px) matching LensMath.signedCoCPx + atomic max |c_px|
kernel void bokeh_compute_coc(
    texture2d<float, access::read> depthTex [[texture(0)]],
    texture2d<float, access::write> cocTex [[texture(1)]],
    constant CoCParams& params [[buffer(0)]],
    device atomic_uint* stats [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    float z = depthTex.read(gid).r;
    float coc = 0.0f;
    if (isnan(z) || z <= 0.0f) {
        coc = 0.0f;
    } else if (isinf(z)) {
        coc = params.cInfPx;
    } else if (z == params.focusDistanceMeters) {
        coc = 0.0f;
    } else {
        float zPrime = z + params.kMinus1TimesZf;
        if (zPrime > 1e-9f) {
            coc = params.cInfPx * ((z - params.focusDistanceMeters) / zPrime);
        }
    }

    cocTex.write(float4(coc, 0.0f, 0.0f, 0.0f), gid);

    float absC = abs(coc);
    if (isfinite(absC) && absC > 0.0f) {
        // Positive IEEE-754 floats preserve ordering under unsigned int representation.
        uint bits = as_type<uint>(absC);
        atomic_fetch_max_explicit(&stats[0], bits, memory_order_relaxed);
    }
}

// Step 2: Soft bracketing membership mirroring LayerPlan.membership(for:)
kernel void bokeh_classify_layers(
    texture2d<float, access::read> cocTex [[texture(0)]],
    texture2d<half, access::write> membershipTex [[texture(1)]],
    constant ClassifyParams& params [[buffer(0)]],
    constant float* centersPx [[buffer(1)]],
    device atomic_uint* stats [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    float cocPx = cocTex.read(gid).r;
    uint lowerIdx = params.zeroIndex;
    uint upperIdx = params.zeroIndex;
    float lowerW = 1.0f;
    float upperW = 0.0f;

    uint count = params.layerCount;
    if (!isnan(cocPx) && count > 1u && abs(cocPx) > params.deadZonePx) {
        uint last = count - 1u;
        if (cocPx <= centersPx[0]) {
            lowerIdx = 0u;
            upperIdx = 0u;
            lowerW = 1.0f;
            upperW = 0.0f;
        } else if (cocPx >= centersPx[last]) {
            lowerIdx = last;
            upperIdx = last;
            lowerW = 1.0f;
            upperW = 0.0f;
        } else {
            bool hasSymmetricRings = (params.zeroIndex > 0u) && (params.zeroIndex + 1u < count);
            float firstPos = hasSymmetricRings ? centersPx[params.zeroIndex + 1u] : centersPx[last];
            float firstNeg = hasSymmetricRings ? centersPx[params.zeroIndex - 1u] : centersPx[0];
            if (hasSymmetricRings && cocPx > params.deadZonePx && cocPx < firstPos) {
                float t = (cocPx - params.deadZonePx) / (firstPos - params.deadZonePx);
                lowerIdx = params.zeroIndex;
                lowerW = 1.0f - t;
                upperIdx = params.zeroIndex + 1u;
                upperW = t;
            } else if (hasSymmetricRings && cocPx < -params.deadZonePx && cocPx > firstNeg) {
                float t = (-cocPx - params.deadZonePx) / (-firstNeg - params.deadZonePx);
                lowerIdx = params.zeroIndex - 1u;
                lowerW = t;
                upperIdx = params.zeroIndex;
                upperW = 1.0f - t;
            } else {
                uint lo = 0u;
                uint hi = last;
                while (lo + 1u < hi) {
                    uint mid = (lo + hi) >> 1;
                    if (centersPx[mid] <= cocPx) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                if (cocPx <= centersPx[lo]) {
                    lowerIdx = lo;
                    upperIdx = lo;
                    lowerW = 1.0f;
                    upperW = 0.0f;
                } else if (cocPx >= centersPx[hi]) {
                    lowerIdx = hi;
                    upperIdx = hi;
                    lowerW = 1.0f;
                    upperW = 0.0f;
                } else {
                    float t = (cocPx - centersPx[lo]) / (centersPx[hi] - centersPx[lo]);
                    lowerIdx = lo;
                    lowerW = 1.0f - t;
                    upperIdx = hi;
                    upperW = t;
                }
            }
        }
    }

    membershipTex.write(half4(half(lowerIdx), half(upperIdx), half(lowerW), half(upperW)), gid);

    // Update global minPixelLayer (stats[1]) and 192-bit active layer bitmask (stats[2..7])
    atomic_fetch_min_explicit(&stats[1], upperIdx, memory_order_relaxed);
    if (lowerW > 0.0f && lowerIdx < 192u) {
        atomic_fetch_or_explicit(&stats[2u + (lowerIdx >> 5)], 1u << (lowerIdx & 31u), memory_order_relaxed);
    }
    if (upperW > 0.0f && upperIdx < 192u) {
        atomic_fetch_or_explicit(&stats[2u + (upperIdx >> 5)], 1u << (upperIdx & 31u), memory_order_relaxed);
    }
}

// Step 3a: Initialize level 0 of pull-push inpainting pyramid for layerIndex
kernel void bokeh_layer_init_pull(
    texture2d<float, access::read> srcRGB [[texture(0)]],
    texture2d<half, access::read> membershipTex [[texture(1)]],
    texture2d<half, access::write> dstPullLevel0 [[texture(2)]],
    constant LayerIndexParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    half4 m = membershipTex.read(gid);
    uint lowerIdx = uint(rint(float(m.x)));
    uint upperIdx = uint(rint(float(m.y)));
    float lowerW = float(m.z);
    float upperW = float(m.w);

    float w = 0.0f;
    if (lowerIdx == params.layerIndex) {
        w += lowerW;
    }
    if (upperIdx == params.layerIndex && upperIdx != lowerIdx) {
        w += upperW;
    }

    if (w > 0.0f) {
        float3 p = srcRGB.read(gid).rgb;
        dstPullLevel0.write(half4(half3(p), half(w)), gid);
    } else {
        dstPullLevel0.write(half4(0.0h), gid);
    }
}

// Step 3b: Pull-push downsample (2x2 weight-normalized, handles odd dimensions identically to ReferenceRenderer)
kernel void bokeh_pull_down(
    texture2d<float, access::read> srcFine [[texture(0)]],
    texture2d<half, access::write> dstCoarse [[texture(1)]],
    constant PullPushDownParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
        return;
    }

    uint sx0 = gid.x * 2u;
    uint sx1 = min(sx0 + 1u, params.srcWidth - 1u);
    uint sy0 = gid.y * 2u;
    uint sy1 = min(sy0 + 1u, params.srcHeight - 1u);

    uint xs = (sx0 == sx1) ? 1u : 2u;
    uint ys = (sy0 == sy1) ? 1u : 2u;

    float3 sumRGB = float3(0.0f);
    float sumW = 0.0f;
    float childCount = 0.0f;

    for (uint dy = 0u; dy < ys; ++dy) {
        for (uint dx = 0u; dx < xs; ++dx) {
            float4 c = srcFine.read(uint2(sx0 + dx, sy0 + dy));
            if (c.a > 0.0f) {
                sumRGB += c.rgb * c.a;
                sumW += c.a;
            }
            childCount += 1.0f;
        }
    }

    if (sumW > 1e-12f) {
        float3 avgRGB = sumRGB / sumW;
        float avgW = min(1.0f, sumW / childCount);
        dstCoarse.write(half4(half3(avgRGB), half(avgW)), gid);
    } else {
        dstCoarse.write(half4(0.0h), gid);
    }
}

// Step 3c: Pull-push upsample (fills holes smoothly from coarse to fine)
kernel void bokeh_push_up(
    texture2d<float, access::read> srcFine [[texture(0)]],
    texture2d<float, access::sample> srcCoarse [[texture(1)]],
    texture2d<half, access::write> dstFine [[texture(2)]],
    constant PullPushUpParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
        return;
    }

    float4 cur = srcFine.read(gid);
    if (cur.a >= 1.0f) {
        dstFine.write(half4(half3(cur.rgb), half(1.0h)), gid);
        return;
    }

    constexpr sampler linearClamp(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5f) / float2(float(params.dstWidth), float(params.dstHeight));
    float4 coarse = srcCoarse.sample(linearClamp, uv);

    float w = clamp(cur.a, 0.0f, 1.0f);
    float3 blended = cur.rgb * w + coarse.rgb * (1.0f - w);
    dstFine.write(half4(half3(blended), half(1.0h)), gid);
}

// Step 3d: Assemble premultiplied (w * rgb, w) buffer for layerIndex
kernel void bokeh_layer_assemble(
    texture2d<float, access::read> srcRGB [[texture(0)]],
    texture2d<half, access::read> membershipTex [[texture(1)]],
    texture2d<float, access::read> inpaintedRGB [[texture(2)]],
    texture2d<half, access::write> dstLayer [[texture(3)]],
    constant LayerIndexParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    half4 m = membershipTex.read(gid);
    uint lowerIdx = uint(rint(float(m.x)));
    uint upperIdx = uint(rint(float(m.y)));
    float lowerW = float(m.z);
    uint l = params.layerIndex;

    if (l < lowerIdx) {
        // Strictly farther than this layer -> transparent
        dstLayer.write(half4(0.0h), gid);
    } else if (l == lowerIdx) {
        float3 p = srcRGB.read(gid).rgb;
        if (upperIdx == l) {
            dstLayer.write(half4(half3(p), half(1.0h)), gid);
        } else {
            dstLayer.write(half4(half3(p * lowerW), half(lowerW)), gid);
        }
    } else if (l == upperIdx) {
        float3 p = srcRGB.read(gid).rgb;
        dstLayer.write(half4(half3(p), half(1.0h)), gid);
    } else {
        // Strictly nearer than this layer -> opaque occlusion fill
        float3 fill = (params.useOcclusionFill != 0u) ? inpaintedRGB.read(gid).rgb : srcRGB.read(gid).rgb;
        dstLayer.write(half4(half3(fill), half(1.0h)), gid);
    }
}

// Step 4a: Box downsample premultiplied layer by integer scale (used in cascaded 2x steps)
kernel void bokeh_box_downsample(
    texture2d<float, access::read> srcLayer [[texture(0)]],
    texture2d<half, access::write> dstDown [[texture(1)]],
    constant BoxDownsampleParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
        return;
    }

    uint y0 = gid.y * params.scale;
    uint y1 = min(y0 + params.scale, params.srcHeight);
    uint x0 = gid.x * params.scale;
    uint x1 = min(x0 + params.scale, params.srcWidth);

    float4 sum = float4(0.0f);
    float count = 0.0f;
    for (uint sy = y0; sy < y1; ++sy) {
        for (uint sx = x0; sx < x1; ++sx) {
            sum += srcLayer.read(uint2(sx, sy));
            count += 1.0f;
        }
    }
    dstDown.write(half4(sum / max(count, 1.0f)), gid);
}

// Step 4b: Field-dependent radially rotated PSF gather convolution matching ReferenceRenderer
kernel void bokeh_convolve_layer(
    texture2d<float, access::read> srcLayer [[texture(0)]],
    texture2d_array<half, access::sample> layerPSF [[texture(1)]],
    texture2d<half, access::write> dstConv [[texture(2)]],
    constant ConvolveParams& params [[buffer(0)]],
    constant float* fieldHeights [[buffer(1)]],
    constant float4* fieldEnergies [[buffer(2)]],
    constant float* extentsMM [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.stripHeight) {
        return;
    }
    uint2 pix = uint2(gid.x, gid.y + params.yOffset);
    if (pix.y >= params.height) {
        return;
    }

    float cx = float(params.width) * 0.5f;
    float cy = float(params.height) * 0.5f;
    float halfDiag = max(0.5f * length(float2(float(params.width), float(params.height))), 1e-6f);
    float dx = (float(pix.x) + 0.5f) - cx;
    float dy = (float(pix.y) + 0.5f) - cy;
    float r = length(float2(dx, dy));
    float h = min(1.0f, r / halfDiag);

    // Lookup field height interpolation (fi0, fi1, tf)
    uint fi0 = 0u;
    uint fi1 = 0u;
    float tf = 0.0f;
    uint fc = params.fieldCount;
    if (fc > 1u && h > fieldHeights[0]) {
        uint lastF = fc - 1u;
        if (h >= fieldHeights[lastF]) {
            fi0 = lastF;
            fi1 = lastF;
            tf = 0.0f;
        } else {
            uint lo = 0u;
            uint hi = lastF;
            while (lo + 1u < hi) {
                uint mid = (lo + hi) >> 1;
                if (fieldHeights[mid] <= h) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            fi0 = lo;
            fi1 = hi;
            float span = fieldHeights[hi] - fieldHeights[lo];
            tf = (span > 0.0f) ? ((h - fieldHeights[lo]) / span) : 0.0f;
        }
    }

    bool singleSlice = (fi0 == fi1);
    float3 energyRGB = singleSlice
        ? fieldEnergies[fi0].rgb
        : mix(fieldEnergies[fi0].rgb, fieldEnergies[fi1].rgb, tf);

    float e00 = extentsMM[params.sliceBase0 + fi0];
    float e10 = extentsMM[params.sliceBase1 + fi0];
    float eField0 = mix(e00, e10, params.defocusT);
    float extentMM;
    if (singleSlice) {
        extentMM = eField0;
    } else {
        float e01 = extentsMM[params.sliceBase0 + fi1];
        float e11 = extentsMM[params.sliceBase1 + fi1];
        float eField1 = mix(e01, e11, params.defocusT);
        extentMM = mix(eField0, eField1, tf);
    }
    float extentPx = extentMM * params.extentScale * params.effectivePxPerMM;

    // Sub-pixel extent shortcut (exact vignetting energy without blur)
    if (!isfinite(extentPx) || extentPx < 0.25f) {
        float4 src = srcLayer.read(pix);
        dstConv.write(half4(half3(src.rgb * energyRGB), half(src.a)), pix);
        return;
    }

    float cosT = 1.0f;
    float sinT = 0.0f;
    if (params.rotatesWithFieldAngle != 0u && r > 1e-6f) {
        cosT = dx / r;
        sinT = dy / r;
    }

    float radiusScale = (params.rotatesWithFieldAngle != 0u) ? 1.4142136f : 1.0f;
    float rawRadius = ceil(extentPx * radiusScale);
    int radius = (!isfinite(rawRadius) || rawRadius <= 0.0f)
        ? 0
        : int(min(float(params.maxTapRadius), rawRadius));
    radius = clamp(radius, 0, 24);

    float texelsPerPixel = float(params.psfSize) / max(2.0f * extentPx, 1e-4f);
    float rawLOD = (texelsPerPixel <= 1.0f) ? 0.0f : floor(log2(texelsPerPixel));
    float lod = clamp(rawLOD, 0.0f, params.maxMipLOD);

    constexpr sampler psfSampler(coord::normalized, filter::linear, mip_filter::linear, address::clamp_to_edge);
    float invTwoExtent = 0.5f / extentPx;
    float stepCos = invTwoExtent * cosT;
    float stepSin = invTwoExtent * sinT;

    int maxX = int(params.width) - 1;
    int maxY = int(params.height) - 1;
    int px = int(pix.x);
    int py = int(pix.y);

    float4 acc = float4(0.0f);
    float4 sumW = float4(0.0f);

    for (int sy = -radius; sy <= radius; ++sy) {
        int iy = clamp(py + sy, 0, maxY);
        float fsy = float(sy);
        // Normalized PSF UV at sx = -radius:
        // u = 0.5 + (-sx * cosT - sy * sinT) / (2 * extentPx)
        // v = 0.5 + ( sx * sinT - sy * cosT) / (2 * extentPx)
        float u = 0.5f + float(radius) * stepCos - fsy * stepSin;
        float v = 0.5f - float(radius) * stepSin - fsy * stepCos;

        for (int sx = -radius; sx <= radius; ++sx) {
            if (u > 0.0f && u < 1.0f && v > 0.0f && v < 1.0f) {
                float4 k;
                if (singleSlice) {
                    k = float4(layerPSF.sample(psfSampler, float2(u, v), fi0, level(lod)));
                } else {
                    float4 k0 = float4(layerPSF.sample(psfSampler, float2(u, v), fi0, level(lod)));
                    float4 k1 = float4(layerPSF.sample(psfSampler, float2(u, v), fi1, level(lod)));
                    k = mix(k0, k1, tf);
                }

                if (k.a > 1e-7f || k.r > 1e-7f || k.g > 1e-7f || k.b > 1e-7f) {
                    int ix = clamp(px + sx, 0, maxX);
                    float4 sampleVal = srcLayer.read(uint2(uint(ix), uint(iy)));
                    acc += sampleVal * k;
                    sumW += k;
                }
            }
            u -= stepCos;
            v += stepSin;
        }
    }

    if (sumW.a > 1e-12f) {
        float3 outRGB = float3(
            (sumW.r > 1e-12f) ? ((acc.r / sumW.r) * energyRGB.r) : 0.0f,
            (sumW.g > 1e-12f) ? ((acc.g / sumW.g) * energyRGB.g) : 0.0f,
            (sumW.b > 1e-12f) ? ((acc.b / sumW.b) * energyRGB.b) : 0.0f
        );
        float outA = acc.a / sumW.a;
        dstConv.write(half4(half3(outRGB), half(outA)), pix);
    } else {
        float4 src = srcLayer.read(pix);
        dstConv.write(half4(half3(src.rgb * energyRGB), half(src.a)), pix);
    }
}

// Step 5a: Back-to-front Porter-Duff over composite (with bilinear upsample if downsampled)
kernel void bokeh_composite_layer(
    texture2d<float, access::read> prevAccum [[texture(0)]],
    texture2d<float, access::sample> convLayer [[texture(1)]],
    texture2d<half, access::write> dstAccum [[texture(2)]],
    constant CompositeParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
        return;
    }

    constexpr sampler linearClamp(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5f) / float2(float(params.dstWidth), float(params.dstHeight));
    float4 c = convLayer.sample(linearClamp, uv);
    float3 prev = prevAccum.read(gid).rgb;

    float a = clamp(c.a, 0.0f, 1.0f);
    float3 outRGB = c.rgb + (1.0f - a) * prev;
    dstAccum.write(half4(half3(outRGB), half(1.0h)), gid);
}

// Step 5b: Identity layer 0 back-to-front composite matching ReferenceRenderer lines 181-208
kernel void bokeh_composite_zero_layer(
    texture2d<float, access::read> prevAccum [[texture(0)]],
    texture2d<float, access::read> srcRGB [[texture(1)]],
    texture2d<half, access::read> membershipTex [[texture(2)]],
    texture2d<float, access::read> inpaintedRGB [[texture(3)]],
    texture2d<half, access::write> dstAccum [[texture(4)]],
    constant LayerIndexParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    half4 m = membershipTex.read(gid);
    uint lowerIdx = uint(rint(float(m.x)));
    uint upperIdx = uint(rint(float(m.y)));
    float lowerW = float(m.z);
    uint l = params.layerIndex;

    float3 prev = prevAccum.read(gid).rgb;
    float3 outRGB = prev;

    if (l < lowerIdx) {
        outRGB = prev;
    } else if (l == lowerIdx) {
        float3 p = srcRGB.read(gid).rgb;
        if (upperIdx == l) {
            outRGB = p;
        } else {
            float a = clamp(lowerW, 0.0f, 1.0f);
            outRGB = p * a + (1.0f - a) * prev;
        }
    } else if (l == upperIdx) {
        outRGB = srcRGB.read(gid).rgb;
    } else {
        outRGB = (params.useOcclusionFill != 0u) ? inpaintedRGB.read(gid).rgb : srcRGB.read(gid).rgb;
    }

    dstAccum.write(half4(half3(outRGB), half(1.0h)), gid);
}

// Gentle filmic highlight rolloff for 10-bit Display P3 HEIC / 8-bit sRGB PNG export
kernel void export_tonemap_p3(
    texture2d<float, access::read> srcLinearP3 [[texture(0)]],
    texture2d<half, access::write> dstTex [[texture(1)]],
    constant ExportToneMapParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    float3 c = max(srcLinearP3.read(gid).rgb, float3(0.0f));
    float y = dot(c, float3(0.22897456f, 0.69173852f, 0.07928691f));
    float3 mapped = c;
    if (y > 0.85f) {
        float excess = y - 0.85f;
        float span = 0.15f;
        float yMapped = 0.85f + span * (excess / (excess + span));
        mapped = c * (yMapped / max(y, 1e-6f));
    }
    mapped = clamp(mapped, float3(0.0f), float3(1.0f));

    if (params.applySRGBOETF != 0u) {
        float3 low = mapped * 12.92f;
        float3 high = 1.055f * pow(mapped, float3(1.0f / 2.4f)) - 0.055f;
        mapped = select(high, low, mapped <= float3(0.0031308f));
    }

    dstTex.write(half4(half3(mapped), half(1.0h)), gid);
}

// Turbo colormap polynomial (Anton Mikhailov / Google AI)
static inline float3 turboColormapSRGB(float t) {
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

// Render depth map as sRGB Turbo colormap for GW-depth.png smoke output
kernel void depth_render_turbo(
    texture2d<float, access::read> depthTex [[texture(0)]],
    texture2d<half, access::write> dstRGBA8 [[texture(1)]],
    constant DepthTurboParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    float z = depthTex.read(gid).r;
    float t = 0.0f;
    if (isfinite(z) && z > 0.0f) {
        float refZ = max(params.focusDistanceMeters, 0.25f);
        // Maps z = refZ -> 0.5, near -> 1.0 (warm red/yellow), far/infinity -> 0.0 (indigo)
        t = refZ / (refZ + z);
    }
    float3 rgb = turboColormapSRGB(t);
    dstRGBA8.write(half4(half3(rgb), half(1.0h)), gid);
}
