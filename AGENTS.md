# Glasswork

Contracts: `docs/architecture.md` (units, CoC math, depth input, PSF bank v2, renderer). Keep code and doc in step.

- **Linux check**: `mise run check` (`GlassworkCore` `swift test` + `Tools/optics` offline `pytest`).
- **PSF bank**: `cd Tools/optics && uv run --offline python -m optics.build` writes `Resources/PSF/` (gitignored) from `Resources/Lenses/*.json`. `scripts/mini/sync-and-build.sh` requires both the gitignored models and a v2 `Resources/PSF/manifest.json` (`"version": 2`) before an iOS build.
- **Depth models (Mini)**: export from `~/scratch/ml-depth-pro-2` (`demo.export stream -m depthpro2-b -w 1 -s HxW`, once each for `768x1024` and `1024x768`) into `Resources/Models/` (gitignored; Apple research-only license). Keep two single-function `.mlpackage`s: the iOS simulator cannot load multi-function models.
- **Simulator depth & oracle**: simulator Core ML returns all zeros for Depth Pro 2, so smoke/oracle runs inject Mac-computed inverse depth (`Tools/oracle depth`). Fixtures live on the Mini at `~/gw-fixtures/` (the simulator cannot read external volumes). Any renderer change must pass `scripts/mini/oracle-compare.sh [lens stop focus_m equiv|real]` (simulator Metal vs CPU `ReferenceRenderer`, mean 8-bit diff ≤ 4).
- **DEBUG launch flags** (`SmokeHookConfig` in `App/Models/GlassworkModels.swift`, plus `DepthEstimator` for `-GWInvDepth`): `-GWFixture`, `-GWInvDepth`, `-GWLens`, `-GWStop`, `-GWFocus`, `-GWFocusMeters`, `-GWMapping`, `-GWExport`, `-GWSaveToPhotos`.
- **iOS builds & TestFlight (Mini only)**: `scripts/mini/sync-and-build.sh` (simulator) or `… testflight`. XcodeGen `project.yml`; never commit `.xcodeproj` or `App/Info.plist`. App "Glasswork: Lens Emulation" (ASC `6843542420`, `dev.btuckerc.glasswork`), internal-only. Run `node scripts/mini/app-store-setup.mjs` on the Mini before the first upload (app/profile/group) and again after the first build processes (Apple rejects invites before an installable build exists). `scripts/mini/asc-ready.mjs` refuses to upload if any external group exists or any tester is not allowlisted.
- **Tester allowlist** (`scripts/mini/testers.mjs`): reads `GLASSWORK_TESTERS` or, if unset, `$SIGNING_DIR/glasswork-testers` (one email per line; `SIGNING_DIR` defaults to `~/.herdwick-signing`). Throws if empty; never hard-code emails in the repo.
- **Public GitHub mirror**: `scripts/publish-github.sh [remote-url] "message"` (default `git@github.com:btuckerc/glasswork.git`) publishes `HEAD` as one commit on top of remote `main` via `commit-tree` (root commit if empty); never pushes private history or force-pushes; refuses dirty trees or personal emails.
- **App invariants**:
  - Done/`canSave` (`EditorViewModel`) requires `completedPreviewGeneration == requestedPreviewGeneration`, `previewedSettings == currentRenderSettings()`, no in-flight focus sample, and `!displayFailed && !previewRenderFailed`.
  - Export is capped at 12 MP (`w * h <= 12_000_000`, ≤ 16,384 px/axis) in `PhotoLoader`.
  - GPU errors must throw (`MetalContext.commitAndWait` / `checkCommandBuffer`, and `MetalImageView` completion errors set `displayFailed`); never swallow failed command buffers.
  - Smoke hooks (`SmokeHookConfig`, `-GWInvDepth`, `writeSmokePNGs`, debug logs) must stay wrapped in `#if DEBUG` and never reach Release.
