# Glasswork architecture

Glasswork renders what a real full-frame lens would have made of an iPhone photo: Depth Pro 2 gives
metric depth, a ray-traced PSF bank gives each lens's bokeh, and a layered renderer blurs the
photo in scene-linear light along that depth.

## Pieces

| Path | What | Runs on |
|---|---|---|
| `Resources/Lenses/*.json` | Lens prescriptions (schema below) | data |
| `Tools/optics/` | Python sequential ray tracer → PSF bank in `Resources/PSF/` | Linux / macOS (numpy, scipy) |
| `Packages/GlassworkKit` | `GlassworkCore`: lens math, focal length, PSF bank reader, CPU reference renderer | Linux + macOS + iOS |
| `Tools/oracle/` | macOS Core ML depth runner + CPU reference renderer + image diff oracle | macOS |
| `App/` | SwiftUI app, Core ML depth, guided upsampler, Metal renderer, import/export | iOS 26 |
| `Resources/Models/` | `depthpro2-b_{768x1024,1024x768}_w1.mlpackage` (gitignored; exported separately) | data |

## Conventions (shared by every piece)

- Full-frame sensor: 36 × 24 mm, half-diagonal **21.6333 mm**, diagonal **43.2666 mm**.
- The photo is treated as a full-frame frame: sensor mm → pixels by `pxPerMM = hypot(W, H) / 43.2666`.
- Linear light: images are scene-linear extended Display P3, `Float` (CPU) / `rgba16Float` (GPU), values may exceed 1.
- **Signed CoC** `c` (sensor mm, or px after × pxPerMM): **negative = front defocus** (object nearer than
  focus), **positive = back defocus** (farther), 0 = in focus. Diameter, not radius.
- Field height `h ∈ [0, 1]` = distance from image center / half-diagonal. Field angle `θ = atan2(y − cy, x − cx)`
  with y pointing down in image space.

### Distance mapping (`LensMath`)

f = virtual focal length (mm), N = f-number, z = object depth (m, `∞` allowed), zf = focus depth (m).

- **Real Dist**: `c = (f/N) · (z − zf)/z · f/(zf·1000 − f)` (mm; z, zf in m converted to mm consistently).
  `z = ∞ → c∞ = (f/N) · f/(zf·1000 − f)`.
- **Equiv. Mag** (default): keep the subject's magnification by pulling the virtual camera back.
  `fSrcEq = 43.2666 · fPx / hypot(W, H)` (the photo's 35 mm-equivalent focal length), `k = f / fSrcEq`.
  If `k ≤ 1`, use Real Dist. Else `z' = z + (k−1)·zf`, `zf' = k·zf` and
  `c = (f/N) · (z − zf)/z' · f/(zf'·1000 − f)`; `z = ∞ → (f/N) · f/(zf'·1000 − f)`.
- Depth from the model: `z = fPx_model / (W_model · inverse_depth)`, `inverse_depth ≤ 0 → z = ∞`.
- Focal length from EXIF: `fPx = FocalLenIn35mmFilm · hypot(W, H) / 43.2666` (any orientation). Missing or out of `8…1200 mm` → 24.

### Depth input and guided upsampling (`DepthEstimator`, `GuidedFilterUpsampler`)

- Two single-function Core ML packages on `.cpuAndGPU`: `depthpro2-b_1024x768_w1` for portrait
  (`H ≥ W`) and `depthpro2-b_768x1024_w1` for landscape (`W > H`). Only one is resident at a time.
- **Fit-scaled input**: the preview image is fit-scaled by `scale = min(W_model / W_src, H_model / H_src)`
  and centered inside the model frame so the whole photo lands inside (including non-4:3 aspect ratios
  and panoramas); padded borders repeat edge pixels via clamp-to-edge sampling, and `fPx_model = fPx_src · scale`.
- Linear Display P3 RGB is softly highlight-compressed above 0.9 luma, gamma-encoded to sRGB `[0, 1]`,
  and copied into a `(1, 3, H, W)` float16 `MLMultiArray`.
- Coarse `inverse_depth` is mapped back into image coordinates, scaled to metric inverse depth
  `1/z = (W_model / fPx_model) · inverse_depth` (clamped ≤ 20 m⁻¹), and sharpened with a separable
  Metal guided filter (radius 6 px, ε = 1e-3, guided by compressed luminance `√(y / (1 + y))`).
  Filtering runs on inverse depth, never depth, then converts `1/z → z` (`≤ 1e-6 → ∞`). Export reuses
  the preview `(mean_a, mean_b)` coefficients at export resolution (fast guided filter).

### Lens prescription JSON (`Resources/Lenses/<id>.json`)

`{id, name, source, confidence, patentFocalLength, targetFocalLength, fNumber, apertureBlades,
bladeCurvature, surfaces: [{radius, thickness, nd, vd, semiDiameter, stop?, conic?, aspheric?: [A4, A6, A8, A10],
nF?, nC?, ng?, PgF?}], imageDistance, notes}`. Surfaces object-side first; `radius 0` = flat; `nd 1, vd 0` = air
after the surface; all lengths scale by `targetFocalLength / patentFocalLength`. Sag:
`z = c r²/(1+√(1−(1+k)c²r²)) + A4 r⁴ + A6 r⁶ + A8 r⁸ + A10 r¹⁰`. Glass dispersion uses a 3-term
Cauchy fit `n(λ) = A + B/λ² + C/λ⁴` matching `(nd, vd)` and the Schott normal line (overridable via
`nF`/`nC`/`ng`/`PgF`). Iris blades are active only when stopped down (`N > fNumber`); wide open is circular.

### PSF bank v2 (`Resources/PSF/manifest.json` + `Resources/PSF/<id>.psf`)

manifest:
```json
{ "version": 2, "psfSize": 32, "wavelengthsNM": [..], "lenses": [ {
  "id": "planar-50", "name": "Planar 50mm f/1.4", "focalLengthMM": 50.0, "blades": 6,
  "stops": [1.4, 2.0, 2.8, 4.0, 5.6],
  "defocusMM": [-2.4, …, 0, …, 2.4],
  "fieldHeights": [0, 0.2, 0.38, 0.52, 0.65, 0.76, 0.85, 1.0],
  "extentMM": [[[…per field…] …per defocus…] …per stop…],
  "file": "planar-50.psf" } ] }
```
- `<id>.psf`: little-endian IEEE float16, layout `[stop][defocus][field][y][x][rgba]`, psfSize² texels each,
  A = 0 on disk (GPU fills `A = mean(R, G, B)` on upload).
- One PSF covers sensor square `[−extent, +extent]²` mm with per-field `extent = extentMM[stop][defocus][field]`
  (1.15 × the radius enclosing 99.5% of the PSF energy across all wavelengths about the chief-ray
  intersection, minimum 0.004 mm), centered on the chief-ray intersection, **+x pointing radially outward**
  (the field point lies on +x), +y down.
- RGB is linear Display P3 (CIE XYZ summed across the 7 wavelengths per texel before XYZ → Display P3
  conversion and a single gamut clamp). Each PSF's per-channel sum = relative illumination of that
  `(stop, field)` vs. on-axis at the same stop (on-axis sums are 1 per channel). In-focus bin (`c = 0`)
  is the lens's real (aberrated) focused spot.
- Defocus bins are **image-space**: focus the lens on 2 m, trace a point source at 2 m, then move the
  sensor plane by δ along the axis so the geometric marginal CoC diameter is `|c|`: `c < 0` sensor nearer
  the lens (rays still converging), `c > 0` behind best focus (diverging). This preserves spherical
  aberration's front/back asymmetry (soap-bubble rim vs soft edge) and longitudinal CA's color fringes.
- Default bins (19): `±{0.01, 0.02, 0.04, 0.08, 0.15, 0.3, 0.6, 1.2, 2.4}` and 0. Runtime: linear
  interpolation of both PSF texels and per-field `extentMM` between neighbouring bins in defocus and
  field height `h`; beyond `±2.4` the end PSF is reused with `extentMM` scaled by `|c| / |c_end|`.

## Renderer (CPU reference in GlassworkCore; Metal port in App mirrors it)

Inputs: linear RGB image, depth map (m) at image resolution, `fPx`, lens id, stop, `zf`, mapping mode.

1. Per-pixel signed CoC `c_px`. If `max |c_px| ≤ 0.5` px, return input bit-identically.
2. **Layers** (`LayerPlan`): signed CoC centers `c_l` in px: 0 plus ± a geometric series (×√2 from 1 px)
   up to the image's `max |c|`. Each pixel has soft membership in the two layers bracketing its `c_px`
   (linear weights; `|c_px| ≤ 0.5` px → fully layer 0).
3. **Occlusion fill**: for layer l, pixels that are *nearer* than l (more negative `c_px` than layer l's
   lower bracket) are filled with an inpainted color of layer l (pull-push over a mip pyramid of the layer's
   member pixels) with weight 1. Pixels *farther* than l get weight 0 (transparent). The farthest layer
   is therefore opaque everywhere.
4. **Convolve** each layer's premultiplied `(w·rgb, w)` with its PSF (`c_l`, nearest stop, rotated by the
   output pixel's field angle θ, interpolated in defocus and field height `h` with interpolated per-field
   `extentMM`, scaled by `|c_l| / |c_end|` past the outermost bin). Layer 0 is the identity (no convolution).
5. **Composite** back to front (most positive `c` first, most negative last):
   `out = layer.rgbPremult + (1 − clamp(layer.w, 0, 1)) · out`.
6. Vignetting (PSF energy < 1 off-axis) is applied as the PSF energy; on-axis is exact.

Invariants (tests): flat field at any depth keeps its mean within 1e-3 on-axis; all pixels at `zf` →
output bit-identical to input; an impulse renders a disc whose diameter matches `|c_px|` within 1 px;
on-axis PSFs are N-fold blade-symmetric; sharp foreground in focus over blurred background → no dark
halo (background never darker than its own blur at the boundary); blurred foreground over in-focus
background spills translucently over the sharp background.

### CoC-driven downsampling and export limits

- Both `ReferenceRenderer` and `BokehRenderer` downsample non-zero layers by cascaded 2× box steps
  from `LayerPlan.cocDownsampleSteps` (`|c_l| > 12` px → 2×, `> 32` → 4×, `> 96` → 8×, `> 288` → 16×,
  ×3 threshold per step), then upsample bilinearly; layer 0 and the back-to-front composite stay full res.
- `BokehRenderer` increases the downsample factor further only if the layer's max-over-fields PSF
  footprint radius (`extent × pxPerMM`, ×√2 when rotated) still exceeds `maxTapRadius` (24 taps; ≤ 49
  taps across), and splits large convolutions into horizontal strips (≤ 2 × 10⁹ taps per command buffer).
  Each output pixel convolves with its own interpolated per-field extent.
- Preview resolution is capped at 2048 px on the long edge. Export resolution is capped at 12 MP
  (floored so `w·h ≤ 12_000_000`) and ≤ 16,384 px per axis, written as 10-bit Display P3 HEIC with
  soft filmic highlight rolloff above 0.85 luma and preserved EXIF/GPS (orientation normalized to 1).
