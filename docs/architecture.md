# Glasswork architecture

Glasswork renders what a real full-frame lens would have made of an iPhone photo: Depth Pro 2 gives
metric depth, a ray-traced PSF bank gives each lens's bokeh, and a layered renderer blurs the
photo in scene-linear light along that depth.

## Pieces

| Path | What | Runs on |
|---|---|---|
| `Resources/Lenses/*.json` | Lens prescriptions (schema below) | data |
| `Tools/optics/` | Python sequential ray tracer → PSF bank in `Resources/PSF/` | Linux / macOS (numpy, scipy) |
| `Packages/GlassworkKit` | `GlassworkCore`: lens math, focal length, PSF bank reader, CPU reference renderer, colour profiles, `DraftStore` | Linux + macOS + iOS |
| `Tools/oracle/` | macOS Core ML depth runner + CPU reference renderer + image diff oracle | macOS |
| `App/` | SwiftUI app, in-app ProRAW capture (`App/Capture/`), Core ML depth, guided upsampler, Metal renderer, import/export | iOS 26 |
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

## Colour profiles (camera rendering)

A colour profile is the camera maker's **rendering** (tone curve + hue/chroma shaping), not a sensor
emulation: an iPhone image reduced to three channels cannot recover another sensor's spectral
response (research: Leica-style rendering fitted from Leica's own raw→JPEG pairs; expected ~2–4 ΔE2000
on broadband daylight scenes, worse under narrow-band light). Never call it an official Leica look.

Profiles (ids): `leica-standard` (**default**, "Leica-style Standard", fitted, chip `LEICA`), `leica-mono`
("Leica-style Mono", parametric, not fitted, chip `MONO`), `native` (today's iPhone rendering, identity +
the app's existing display/export transform, chip `NATIVE`). Default lens is `summilux-35` at `f/2.8`
(nearest stop if a lens doesn't offer `2.8`); lens cards order Summilux 35, Planar 50, Biotar 58,
Nikkor 85, and BYPASS last.

Placement: after the bokeh composite, in scene-linear extended Display P3, before display and export.
For ProRAW DNG (`renderedInput = false`), non-native profiles run their tone curve and produce
**display-linear** Display P3 in `[0, 1]` (SDR; highlights roll off inside the tone curve), so display
and export skip their own highlight roll-off and only encode. Inputs already rendered by Apple
(HEIC/JPEG/PNG decoded with `expandToHDR`, `renderedInput = true`) may carry expanded HDR values `> 1`:
they skip the tone curve, get only the chroma map (strength 0.6; mono profiles still apply their grey
mix), and are clamped below at `0` only (no upper clamp), so display and export keep their existing
highlight roll-off (`softRollOffEDR` / `export_tonemap_p3`) whatever the profile.

File `Resources/Color/<id>.json` (version 1):
```json
{ "version": 1, "id": "leica-standard", "name": "Leica-style Standard", "kind": "fitted",
  "exposure": 1.0,
  "tone": { "mode": "perChannel" | "luminance", "log2X": [...], "y": [...] },
  "chroma": { "hueNodes": 12, "lightnessBands": [0.33, 0.66], "gain": [[...12]...3], "hueShiftDeg": [[...12]...3] },
  "mono": null | { "weights": [r, g, b] },
  "fit": { "scenes": [...], "looDeltaE2000": { "median": .., "p95": .. }, "nativeBaselineDeltaE2000": {...} },
  "source": "..." }
```
- Tone: input `x = exposure · c` (scene-linear, as CIRAWFilter decodes with boost 0), evaluated by
  monotone cubic (Fritsch–Carlson) interpolation of `y` over `log2X` (clamped at both ends; `x ≤ 0 → 0`).
  `perChannel` applies it to R, G, B separately; `luminance` scales RGB by `T(Y)/Y` (Y = Display P3 luminance).
- Chroma (after tone, on display-linear RGB): convert to Oklab using Björn Ottosson's published sRGB→LMS
  matrix composed with Display P3→sRGB (`P3_TO_LMS = SRGB_TO_LMS · P3_TO_SRGB`, rows sum to 1 so D65
  neutrals map to `a = b = 0`), hue `h`, chroma `C`, lightness `L`; `C' = C · g(h, L)`, `h' = h + s(h, L)`
  with periodic linear interpolation over `hueNodes` equally spaced hues (`0°, 30°, …`) and linear
  interpolation across lightness band centres (`lightnessBands: [0.33, 0.66]` partitions `[0, 1]` into
  centres `[0.165, 0.495, 0.83]`, clamped at ends), then back to linear P3. For `renderedInput = false`,
  the output is clamped to `[0, 1]`. For `renderedInput = true`, `g_eff = 1 + 0.6·(g − 1)` and
  `s_eff = 0.6·s` are applied to the colour normalised by `scale = max(1, max(r, g, b))`, clamped below
  at `0` only, and rescaled by `scale` so HDR highlight ratios above `1` are preserved. Neutral colours
  (`C ≤ 1e-6`) are unchanged.
- Mono: `Y = max(0, dot(weights, rgb))` replaces RGB before the tone curve (and still runs for
  `renderedInput = true`, clamping below at `0` only without clamping above `1`).
- Native: `native.json` has `kind: "native"` (no tone/chroma/mono/fit fields) and returns `rgb` unchanged.
- `GlassworkCore.ColorProfile` is the reference implementation; the Metal pass must match it.

## In-app capture (`App/Capture/`)

- `CaptureService` is a Swift 6 `actor` backed by a `DispatchSerialQueue` (`unownedExecutor`), bridged to `@MainActor` `CameraPreviewView` (`AVCaptureVideoPreviewLayer`) via `PreviewSource`/`PreviewTarget`.
- Camera selection prefers `.builtInTripleCamera` (fallbacks: `.builtInDualWideCamera`, `.builtInWideAngleCamera`); exposes **1× / 2× / 4× / 8×** (no 0.5×) mapped through `displayVideoZoomFactorMultiplier` and `virtualDeviceSwitchOverVideoZoomFactors`.
- `AVCapturePhotoOutput` targets 12 MP from `activeFormat.supportedMaxPhotoDimensions` with `isAppleProRAWEnabled = true` set before `startRunning()` (HEIC fallback), `isAutoDeferredPhotoDeliveryEnabled = false`, responsive capture + zero shutter lag when supported, `.balanced` prioritization, and iOS 26 deferred start when supported.
- Captures deliver in-memory `Data` + `UTType.dng` (or `.heic`) into `EditorViewModel.loadCapturedPhoto(data:type:)` after `stopRunning()` reclaims camera buffers; nothing is saved to Photos at capture time.
- Viewfinder draws an Equiv. Mag framing guide scaled by `f_native / f_virtual` for `EditorViewModel.defaultSessionLens` (the shared new-session default: `summilux-35`, `f/2.8`, `leica-standard`, Equiv. Mag), accepts hardware shutters via `.onCameraCaptureEvent` (on `.ended`) plus `AVCaptureSystemZoomSlider` when `session.supportsControls`, handles interruptions and `systemPressureState`, and shows `"Camera unavailable on this device"` on Simulator.

## Drafts (`GlassworkCore.DraftStore`)

- Stored in the app sandbox at `Application Support/Drafts/<uuid>/` and excluded from iCloud backup (`isExcludedFromBackup`).
- Each draft folder holds `draft.json` (schema v1: ids, timestamps, source filename/UTType, lens, stop, normalized focus point, focus distance with `.infinity` encoded as `null`, distance mapping, colour profile id), `source.<ext>` (exact original picked/captured bytes), `thumb.jpg` (~512 px long edge sRGB JPEG of the rendered preview at save time), and optional `depth.bin` (little-endian `"GWDC"` v1 header + Float16 coarse inverse depth + `fPxModel` + model dimensions).
- Both creates and updates are all-or-nothing directory swaps: the complete new version is staged in a sibling `.tmp-*` directory (hard-linking or copying `source.<ext>` and preserved `depth.bin` on update; moving/linking a `Caches` spool file on create), then directories swap (`<id>` → `<id>.old`, `.tmp-*` → `<id>`, delete `.old`). Store open (`DraftStore.init`) recovers leftovers (restoring `<id>.old` when `<id>` is missing and removing stray `.tmp-*`/`.old` directories), and listing ignores temp/old dirs.
- Drafts are deleted **only** when the user explicitly chooses Delete (no draft cap and no automatic pruning). `list()` returns valid drafts; `listEntries()` also surfaces folders whose `draft.json` is missing/undecodable (or missing source/thumbnail) as unreadable, computed at list time and never persisted; listing never deletes anything. On the start screen, the `DRAFTS` header shows the count and total size on disk (e.g. `DRAFTS · 12 · 340 MB`), computed off the main thread when the list loads (`DraftStore.totalSizeBytes()`). Opening an unreadable draft is detected each time it is opened and shows `"Can't open this draft"` with **Delete** and **Keep**; nothing is persisted about the failure, so a transient failure never locks a draft out (next tap retries).
- Original bytes are not held in memory across editing/export: new sessions spool the original to `Caches/GlassworkPendingSources/` at load and drop in-memory `Data`, while reopened drafts decode directly from the draft's `source.<ext>` URL. Reopening restores the saved focus distance without re-sampling until the user moves the reticle. Both **Export** and **Done** are gated on `canSave` (the preview for the exact current `previewedSettings` has rendered and displayed without error, with monotonic preview generations + per-session id discarding stale completions, and no export or draft save in flight). **Export** renders the full-resolution image and saves it to Photos directly from `previewedSettings` without touching drafts; while it runs, Cancel, Done, and Export are disabled (Cancel is hidden from accessibility) and session/cancellation checks abort before submitting to Photos. On success, the editor stays open with toast `"Saved to Photos"` and subsequent Export taps save a new asset (never double-triggered while an export runs); on failure, the editor stays open with the error. **Done** does not save to Photos: it renders the preview thumbnail and atomically creates (or updates, for a reopened draft) the draft for `previewedSettings` (disabling Cancel, Done, and Export while running), then returns to `StartView` with toast `"Draft saved"`; if the draft write fails, the editor stays open with the error. **Cancel** discards edits and returns to `StartView`, leaving any reopened draft unchanged.
