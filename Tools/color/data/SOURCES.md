# Leica fitting pairs

Each scene is a Leica DNG from raw.pixls.us (CC0) decoded scene-linear and the same camera's embedded
JPEG (Leica's in-camera rendering), resized to 600 px wide, then 2x2-averaged to 300 px and stored as little-endian float16
linear Display P3 RGB (`<name>.scene.f16`, `<name>.camera.f16`, shape in `<name>.json`). Generated on
a Mac with `Tools/oracle` (`oracle colorpair <dng> <jpg> <prefix> 600`; CIRAWFilter, boost 0, no local
tone map, DNG matrices and as-shot white balance).

| Scene | Camera | Source DNG (raw.pixls.us/data/Leica/...) | Camera JPEG |
|---|---|---|---|
| CL__L1080510_... | Leica CL | `CL/L1080510_2018_CL-35-135-Chateau_Thy__Chateau_Ham.DNG` | JpgFromRaw 6000x4000 |
| Q_Typ_116__L1070048 | Leica Q (Typ 116) | `Q (Typ 116)/L1070048.DNG` | JpgFromRaw 6000x4000 |
| Q2__L1000750 | Leica Q2 | `Q2/L1000750.DNG` | JpgFromRaw 8368x5584 |
| SL_Typ_601__20160915_Lechtaler_001 | Leica SL (Typ 601) | `SL (Typ 601)/20160915_Lechtaler_001.DNG` | JpgFromRaw 6000x4000 |
| M10__f5381888 | Leica M10 | `M10/f5381888.dng` | PreviewImage 1440x960 |

All five are daylight outdoor scenes. raw.pixls.us has no M11/Q3/SL3 samples.
