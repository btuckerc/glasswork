# Glasswork

Glasswork is an iPhone app that re-renders photos as if shot on real full-frame lenses, combining
Apple's Depth Pro 2 metric depth estimation with ray-traced lens point spread functions (PSFs).

## Can I try Glasswork on my own photos?

You can [compare the simulated lenses in a browser](https://btuckerc.dev/projects/glasswork).
The iPhone build is in private TestFlight. Building it yourself requires
the [optics bank and two Core ML packages](#ios-app). The repository
includes the lens prescriptions and tools, while Apple distributes the
[depth model](#credits-and-license) separately.

Glasswork estimates depth from a single photo. Changing the virtual lens
changes the simulated blur. It cannot recover detail hidden behind the
subject. Export writes a HEIC up to 12 MP and retains location metadata
when present.

## How it works

- Decodes ProRAW DNG, HDR HEIC, JPEG, or PNG photos into scene-linear extended Display P3 (`rgba16Float`) so specular highlights retain HDR energy through blur.
- Runs Apple's Depth Pro 2 (`depthpro2-b`, fit-scaled for portrait or landscape) via Core ML to estimate metric inverse depth, then sharpens depth boundaries with a separable Metal guided filter.
- Computes per-pixel signed Circle of Confusion from EXIF 35 mm-equivalent focal length and virtual lens settings in either Equivalent Magnification (matches subject framing) or Real Distance mode.
- Generates per-lens 32x32 Display P3 PSF banks offline in Python (`Tools/optics`) by sequentially ray-tracing published optical prescriptions across stops, defocus planes, field heights, and 7 wavelengths, capturing spherical aberration front/back asymmetry, longitudinal chromatic aberration, iris blade geometry, and off-axis cat's-eye vignetting.
- Splits the photo into overlapping CoC layers, fills occluded background regions with a pull-push mip pyramid, convolves each layer with the radially rotated, field-interpolated PSF (downsampling large-CoC layers), and composites back-to-front.
- Displays in EDR on-device and exports 10-bit Display P3 HEIC (capped at 12 MP) preserving EXIF and GPS metadata.

## Repository layout

- `App/` -- SwiftUI app, Core ML depth runner, guided filter upsampler, Metal bokeh renderer, import/export.
- `Packages/GlassworkKit/` -- `GlassworkCore` Swift package (lens math, layer plan, PSF bank v2 reader, CPU reference renderer, unit tests).
- `Resources/Lenses/` -- Optical prescriptions for four full-frame lenses: Zeiss Planar 50mm f/1.4, Leica Summilux-M 35mm f/1.4 ASPH, AF Nikkor 85mm f/1.4D IF, and Carl Zeiss Jena Biotar 58mm f/2.
- `Tools/optics/` -- Python sequential ray tracer, PSF bank generator, and gallery/layout diagnostic plotter.
- `Tools/oracle/` -- macOS harness for comparing simulator Metal renders against the CPU `ReferenceRenderer`.
- `docs/architecture.md` -- Math, file format, and renderer contracts.

## Building

### Linux / macOS tests and PSF bank

Run the Swift (`GlassworkCore`) and Python (`Tools/optics`) test suites:

```sh
mise run check
```

Or run them directly:

```sh
swift test --package-path Packages/GlassworkKit
cd Tools/optics && uv run pytest -q
```

Generate the PSF bank into `Resources/PSF/` (gitignored):

```sh
cd Tools/optics && uv run python -m optics.build
```

### iOS app

Building the iOS app requires a Mac with Xcode (iOS 26 SDK), XcodeGen, the generated `Resources/PSF/`
bank, and two single-function Depth Pro 2 Core ML packages exported into `Resources/Models/`
(gitignored):

- `Resources/Models/depthpro2-b_768x1024_w1.mlpackage`
- `Resources/Models/depthpro2-b_1024x768_w1.mlpackage`

Then generate the Xcode project and build:

```sh
xcodegen generate
xcodebuild -project Glasswork.xcodeproj -scheme Glasswork -destination 'generic/platform=iOS Simulator' build
```

## Status

Private TestFlight builds only. On-device performance has not yet been measured.

## Credits and license

- Code in this repository is licensed under the [MIT License](LICENSE) (Copyright 2026 Tucker Craig).
- Depth Pro 2 model weights are distributed by Apple under a research-only license and are not included in this repository: https://github.com/apple-aiml-research/ml-depth-pro-2
- Lens prescriptions in `Resources/Lenses/` are derived from published patents (US 3,874,771; US 5,161,060; US 5,640,277) and surface tables from https://github.com/Amarthgul/ZemaxSims.
