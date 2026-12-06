"""Fit Leica-style colour profiles from aligned scene-linear/JPEG pairs (`python -m color.fit`)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .oklab import P3_LUMA, ciede2000, p3_to_cielab, p3_to_oklab
from .profile import (
    ChromaMap,
    ColorProfile,
    DeltaEStats,
    FitMetadata,
    MonoMix,
    ToneCurve,
    apply_chroma_map,
    apply_native_baseline,
    apply_profile,
    apply_tone_curve,
    eval_tone_curve,
    fritsch_carlson_tangents,
    lightness_band_centers,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_OUT_DIR = _REPO_ROOT / "Resources" / "Color"
DEFAULT_SWIFT_FIXTURE = (
    _REPO_ROOT
    / "Packages"
    / "GlassworkKit"
    / "Tests"
    / "GlassworkCoreTests"
    / "Fixtures"
    / "color_profile_samples.json"
)

# 15 nodes in log2(exposure * c): deep shadows (-12 stops) to +5.25 stops
# (> +3 stops above brightest exposure-scaled data ~4.1 -> log2 ~ 2.04)
TONE_LOG2_X: np.ndarray = np.array(
    [-12.0, -9.5, -7.5, -6.0, -4.75, -3.75, -2.75, -1.75, -1.0, -0.25, 0.5, 1.25, 2.25, 3.5, 5.25],
    dtype=np.float64,
)
CHROMA_HUE_NODES: int = 12
CHROMA_LIGHTNESS_BANDS: tuple[float, float] = (0.33, 0.66)

# Masking thresholds
CAMERA_CLIP_THRESHOLD: float = 0.98
MIN_LUMA_FLOOR: float = 0.005
MIN_SCENE_CHANNEL_FLOOR: float = 0.002
NEUTRAL_OKLAB_CHROMA_MAX: float = 0.035

# Regularisation hyperparameters (chosen for strong shrinkage on unsupported hues)
TONE_SMOOTH_REG: float = 1.5e-3
TONE_EXTRAP_REG: float = 5.0e-3
CHROMA_SHRINK_REG: float = 1.0e-4
CHROMA_HUE_SMOOTH_REG: float = 2.0e-4
CHROMA_BAND_SMOOTH_REG: float = 2.0e-4
CHROMA_SUPPORT_SCALE: float = 500.0

# Parametric monochrome formula constants
MONO_WEIGHTS: tuple[float, float, float] = (0.30, 0.59, 0.11)
MONO_GAMMA_SPACE: float = 2.2
MONO_CONTRAST_EXPONENT: float = 1.25


@dataclass(frozen=True)
class ScenePair:
    name: str
    width: int
    height: int
    scene: np.ndarray  # (H, W, 3) float64 linear Display P3
    camera: np.ndarray  # (H, W, 3) float64 linear Display P3
    valid: np.ndarray  # (H, W) bool mask excluding clipped pixels & dark noise floor


def load_scenes(data_dir: Path = DEFAULT_DATA_DIR) -> list[ScenePair]:
    """Load all aligned scene-linear / camera-JPEG float16 pairs from `data_dir`."""
    scenes: list[ScenePair] = []
    for jf in sorted(data_dir.glob("*.json")):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        stem = jf.stem
        w = int(meta["width"])
        h = int(meta["height"])
        scene = np.fromfile(data_dir / f"{stem}.scene.f16", dtype="<f2").reshape(h, w, 3).astype(np.float64)
        camera = np.fromfile(data_dir / f"{stem}.camera.f16", dtype="<f2").reshape(h, w, 3).astype(np.float64)

        sy = scene @ P3_LUMA
        cy = camera @ P3_LUMA
        valid = (
            (camera.max(axis=-1) < CAMERA_CLIP_THRESHOLD)
            & (scene.min(axis=-1) > MIN_SCENE_CHANNEL_FLOOR)
            & (sy > MIN_LUMA_FLOOR)
            & (cy > MIN_LUMA_FLOOR)
        )
        scenes.append(ScenePair(name=stem, width=w, height=h, scene=scene, camera=camera, valid=valid))
    if not scenes:
        raise FileNotFoundError(f"No scene JSON files found in {data_dir}")
    return scenes


def _oklab_inverse_density_weights(
    lab: np.ndarray,
    n_l: int = 8,
    n_a: int = 12,
    n_b: int = 12,
) -> np.ndarray:
    """Softened 3D inverse-density weights in Oklab so skies and grass don't dominate."""
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    iL = np.clip(np.floor(L * n_l).astype(int), 0, n_l - 1)
    ia = np.clip(np.floor((a + 0.35) / 0.70 * n_a).astype(int), 0, n_a - 1)
    ib = np.clip(np.floor((b + 0.35) / 0.70 * n_b).astype(int), 0, n_b - 1)
    cell = (iL * n_a + ia) * n_b + ib
    counts = np.bincount(cell, minlength=n_l * n_a * n_b).astype(np.float64)
    w = 1.0 / (np.power(counts[cell], 0.75) + 5.0)
    return w / w.sum()


def fit_exposure_and_tone(
    train_scenes: Sequence[ScenePair],
    mode: str,
) -> tuple[float, ToneCurve]:
    """Fit global exposure scale and smooth monotone Fritsch-Carlson tone curve on near-neutral pixels."""
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    ws_list: list[np.ndarray] = []
    mid_ratios: list[float] = []

    for sc in train_scenes:
        sv = sc.scene[sc.valid]
        cv = sc.camera[sc.valid]
        lab_c = p3_to_oklab(cv)
        chroma_c = np.hypot(lab_c[:, 1], lab_c[:, 2])
        neut = chroma_c < NEUTRAL_OKLAB_CHROMA_MAX
        if int(neut.sum()) < 50:
            neut = chroma_c < 0.06
        sn = sv[neut]
        cn = cv[neut]
        sy = sn @ P3_LUMA
        cy = cn @ P3_LUMA

        mid = (cy > 0.10) & (cy < 0.40) & (sy > 0.02)
        if int(mid.sum()) > 20:
            mid_ratios.append(float(np.median(cy[mid] / sy[mid])))

        u = np.log2(np.maximum(sy, 1e-6))
        bins = np.linspace(-8.0, 1.5, 48)
        b_idx = np.clip(np.digitize(u, bins) - 1, 0, len(bins) - 2)
        counts = np.bincount(b_idx, minlength=len(bins) - 1).astype(np.float64)
        w = 1.0 / (counts[b_idx] + 25.0)
        w /= w.sum()
        xs_list.append(sy)
        ys_list.append(cy)
        ws_list.append(w)

    exposure = float(np.median(mid_ratios)) if mid_ratios else 1.8
    sy_all = np.concatenate(xs_list) * exposure
    cy_all = np.concatenate(ys_list)
    w_all = np.concatenate(ws_list)
    w_all /= w_all.sum()

    # Bin into 200 fine log2-x bins for deterministic, fast curve optimisation
    u_all = np.log2(np.maximum(sy_all, 1e-8))
    L_tgt = np.cbrt(cy_all)
    edges = np.linspace(-8.0, 2.5, 201)
    b = np.clip(np.digitize(u_all, edges) - 1, 0, 199)
    bw = np.bincount(b, weights=w_all, minlength=200)
    nz = bw > 0
    bx = np.bincount(b, weights=w_all * sy_all, minlength=200)[nz] / bw[nz]
    bL = np.bincount(b, weights=w_all * L_tgt, minlength=200)[nz] / bw[nz]
    bw = bw[nz]
    bw /= bw.sum()

    # Smooth 2-parameter filmic prior y = x^p / (x^p + k) to regularise toe & shoulder beyond data
    def prior_loss(pk: np.ndarray) -> float:
        p, k = float(pk[0]), float(pk[1])
        yp = np.power(bx, p) / (np.power(bx, p) + k)
        return float(np.sum(bw * (np.cbrt(yp) - bL) ** 2))

    pr = minimize(prior_loss, np.array([1.2, 0.7]), bounds=[(0.8, 1.8), (0.1, 3.0)])
    p_hat, k_hat = float(pr.x[0]), float(pr.x[1])

    x_nodes = np.power(2.0, TONE_LOG2_X)
    y_prior = np.power(x_nodes, p_hat) / (np.power(x_nodes, p_hat) + k_hat)
    y_prior[0] = 0.0
    y_prior[-1] = 1.0
    L_prior = np.cbrt(y_prior)
    theta0 = np.log(np.maximum(np.diff(y_prior), 1e-5))

    max_obs_u = float(np.quantile(u_all, 0.995))
    min_obs_u = float(np.quantile(u_all, 0.005))
    extrap = np.clip(np.maximum(min_obs_u - TONE_LOG2_X, TONE_LOG2_X - max_obs_u), 0.0, 10.0)
    h = np.diff(TONE_LOG2_X)

    def unpack(theta: np.ndarray) -> np.ndarray:
        dy = np.exp(np.clip(theta, -16.0, 6.0))
        y = np.concatenate([[0.0], np.cumsum(dy)])
        y /= y[-1]
        y[0] = 0.0
        y[-1] = 1.0
        return y

    def loss(theta: np.ndarray) -> float:
        y = unpack(theta)
        pred = eval_tone_curve(bx, TONE_LOG2_X, y)
        diff = np.cbrt(np.maximum(pred, 0.0)) - bL
        data_loss = float(np.sum(bw * diff * diff))

        L_nodes = np.cbrt(y)
        slope = np.diff(L_nodes) / h
        d2 = np.diff(slope) / (0.5 * (h[:-1] + h[1:]))
        smooth_loss = TONE_SMOOTH_REG * float(np.sum(d2 * d2))
        extrap_loss = TONE_EXTRAP_REG * float(np.sum(extrap * (L_nodes - L_prior) ** 2))
        return data_loss + smooth_loss + extrap_loss

    res = minimize(loss, theta0, method="L-BFGS-B", options={"maxiter": 600})
    y_fit = unpack(res.x)
    tone = ToneCurve(
        mode=mode,
        log2_x=tuple(float(v) for v in TONE_LOG2_X),
        y=tuple(float(v) for v in y_fit),
    )
    return exposure, tone


def fit_chroma_map(
    train_scenes: Sequence[ScenePair],
    exposure: float,
    tone: ToneCurve,
) -> tuple[ChromaMap, np.ndarray]:
    """Fit regularised 12-hue x 3-lightness-band Oklab chroma gain & hue shift after the tone curve."""
    toned_labs: list[np.ndarray] = []
    tgt_labs: list[np.ndarray] = []
    ws: list[np.ndarray] = []

    for sc in train_scenes:
        sv = sc.scene[sc.valid]
        cv = sc.camera[sc.valid]
        toned = apply_tone_curve(sv, exposure, tone)
        lt = p3_to_oklab(toned)
        lc = p3_to_oklab(cv)
        mask = (np.hypot(lt[:, 1], lt[:, 2]) >= 0.025) & (np.hypot(lc[:, 1], lc[:, 2]) >= 0.015)
        lt_m = lt[mask]
        lc_m = lc[mask]
        toned_labs.append(lt_m)
        tgt_labs.append(lc_m)
        ws.append(_oklab_inverse_density_weights(lc_m))

    lt_all = np.vstack(toned_labs)
    lc_all = np.vstack(tgt_labs)
    w_all = np.concatenate(ws)
    w_all /= w_all.sum()

    L, a, b = lt_all[:, 0], lt_all[:, 1], lt_all[:, 2]
    C = np.hypot(a, b)
    h = np.arctan2(b, a)
    n_h = CHROMA_HUE_NODES
    u = (np.degrees(h) % 360.0) * (n_h / 360.0)
    j0 = np.floor(u).astype(int) % n_h
    j1 = (j0 + 1) % n_h
    fh = u - np.floor(u)

    centers = lightness_band_centers(CHROMA_LIGHTNESS_BANDS)
    t01 = np.clip((L - centers[0]) / (centers[1] - centers[0]), 0.0, 1.0)
    t12 = np.clip((L - centers[1]) / (centers[2] - centers[1]), 0.0, 1.0)
    wb0 = np.where(L <= centers[1], 1.0 - t01, 0.0)
    wb2 = np.where(L >= centers[1], t12, 0.0)
    wb1 = 1.0 - wb0 - wb2
    wbs = (wb0, wb1, wb2)

    # Pixel support per (band, hue) node via bilinear membership
    support = np.zeros((3, n_h), dtype=np.float64)
    for bi, wb in enumerate(wbs):
        np.add.at(support[bi], j0, wb * (1.0 - fh))
        np.add.at(support[bi], j1, wb * fh)

    # Shrinkage weight rises sharply toward identity where support is sparse
    shrink_w = 0.15 + 3.0 / (1.0 + support / CHROMA_SUPPORT_SCALE)
    tgt_a, tgt_b = lc_all[:, 1], lc_all[:, 2]
    deg2rad = np.pi / 180.0

    n_nodes = 3 * n_h
    x0 = np.concatenate([np.ones(n_nodes), np.zeros(n_nodes)])
    bounds = [(0.70, 1.35)] * n_nodes + [(-18.0 * deg2rad, 18.0 * deg2rad)] * n_nodes

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        gain = params[:n_nodes].reshape(3, n_h)
        srad = params[n_nodes:].reshape(3, n_h)

        g_band = (1.0 - fh)[None, :] * gain[:, j0] + fh[None, :] * gain[:, j1]
        s_band = (1.0 - fh)[None, :] * srad[:, j0] + fh[None, :] * srad[:, j1]
        g = wb0 * g_band[0] + wb1 * g_band[1] + wb2 * g_band[2]
        sr = wb0 * s_band[0] + wb1 * s_band[1] + wb2 * s_band[2]

        hp = h + sr
        chp = np.cos(hp)
        shp = np.sin(hp)
        Cp = C * g
        da = Cp * chp - tgt_a
        db = Cp * shp - tgt_b
        data_loss = float(np.sum(w_all * (da * da + db * db)))

        dl_dg = 2.0 * w_all * C * (da * chp + db * shp)
        dl_ds = 2.0 * w_all * Cp * (-da * shp + db * chp)

        grad_g = np.zeros((3, n_h), dtype=np.float64)
        grad_s = np.zeros((3, n_h), dtype=np.float64)
        for bi, wb in enumerate(wbs):
            w0j = wb * (1.0 - fh)
            w1j = wb * fh
            np.add.at(grad_g[bi], j0, dl_dg * w0j)
            np.add.at(grad_g[bi], j1, dl_dg * w1j)
            np.add.at(grad_s[bi], j0, dl_ds * w0j)
            np.add.at(grad_s[bi], j1, dl_ds * w1j)

        shrink_loss = CHROMA_SHRINK_REG * float(np.sum(shrink_w * ((gain - 1.0) ** 2 + srad**2)))
        grad_g += 2.0 * CHROMA_SHRINK_REG * shrink_w * (gain - 1.0)
        grad_s += 2.0 * CHROMA_SHRINK_REG * shrink_w * srad

        dg_h = gain - np.roll(gain, -1, axis=1)
        ds_h = srad - np.roll(srad, -1, axis=1)
        hue_smooth = CHROMA_HUE_SMOOTH_REG * float(np.sum(dg_h**2 + ds_h**2))
        grad_g += 2.0 * CHROMA_HUE_SMOOTH_REG * (2.0 * gain - np.roll(gain, -1, axis=1) - np.roll(gain, 1, axis=1))
        grad_s += 2.0 * CHROMA_HUE_SMOOTH_REG * (2.0 * srad - np.roll(srad, -1, axis=1) - np.roll(srad, 1, axis=1))

        dg_b = np.diff(gain, axis=0)
        ds_b = np.diff(srad, axis=0)
        band_smooth = CHROMA_BAND_SMOOTH_REG * float(np.sum(dg_b**2 + ds_b**2))
        grad_g[0] += -2.0 * CHROMA_BAND_SMOOTH_REG * dg_b[0]
        grad_g[1] += 2.0 * CHROMA_BAND_SMOOTH_REG * (dg_b[0] - dg_b[1])
        grad_g[2] += 2.0 * CHROMA_BAND_SMOOTH_REG * dg_b[1]
        grad_s[0] += -2.0 * CHROMA_BAND_SMOOTH_REG * ds_b[0]
        grad_s[1] += 2.0 * CHROMA_BAND_SMOOTH_REG * (ds_b[0] - ds_b[1])
        grad_s[2] += 2.0 * CHROMA_BAND_SMOOTH_REG * ds_b[1]

        total = data_loss + shrink_loss + hue_smooth + band_smooth
        return total, np.concatenate([grad_g.ravel(), grad_s.ravel()])

    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    gain_fit = res.x[:n_nodes].reshape(3, n_h)
    shift_deg = np.degrees(res.x[n_nodes:].reshape(3, n_h))
    chroma = ChromaMap(
        hue_nodes=n_h,
        lightness_bands=CHROMA_LIGHTNESS_BANDS,
        gain=tuple(tuple(float(v) for v in row) for row in gain_fit),
        hue_shift_deg=tuple(tuple(float(v) for v in row) for row in shift_deg),
    )
    return chroma, support


@dataclass(frozen=True)
class LOOResult:
    mode: str
    full_stats: DeltaEStats
    tone_only_stats: DeltaEStats
    native_baseline_stats: DeltaEStats
    native_unexposed_stats: DeltaEStats
    per_scene_full_median: dict[str, float]
    per_scene_baseline_median: dict[str, float]


def evaluate_loo(scenes: Sequence[ScenePair], mode: str) -> LOOResult:
    """Run leave-one-scene-out cross-validation for `mode` and the native baseline."""
    de_full_all: list[np.ndarray] = []
    de_tone_all: list[np.ndarray] = []
    de_base_all: list[np.ndarray] = []
    de_unexp_all: list[np.ndarray] = []
    per_scene_full: dict[str, float] = {}
    per_scene_base: dict[str, float] = {}

    for i, held in enumerate(scenes):
        train = [sc for j, sc in enumerate(scenes) if j != i]
        exposure, tone = fit_exposure_and_tone(train, mode=mode)
        chroma, _ = fit_chroma_map(train, exposure, tone)

        sv = held.scene[held.valid]
        cv = held.camera[held.valid]
        lab_tgt = p3_to_cielab(cv)

        pred_tone = apply_tone_curve(sv, exposure, tone)
        pred_full = apply_chroma_map(pred_tone, chroma, strength=1.0)
        pred_base = apply_native_baseline(sv, exposure=exposure)
        pred_unexp = apply_native_baseline(sv, exposure=1.0)

        de_t = ciede2000(p3_to_cielab(pred_tone), lab_tgt)
        de_f = ciede2000(p3_to_cielab(pred_full), lab_tgt)
        de_b = ciede2000(p3_to_cielab(pred_base), lab_tgt)
        de_u = ciede2000(p3_to_cielab(pred_unexp), lab_tgt)

        de_tone_all.append(de_t)
        de_full_all.append(de_f)
        de_base_all.append(de_b)
        de_unexp_all.append(de_u)
        per_scene_full[held.name] = float(np.median(de_f))
        per_scene_base[held.name] = float(np.median(de_b))

    def _stats(parts: list[np.ndarray]) -> DeltaEStats:
        cat = np.concatenate(parts)
        return DeltaEStats(median=float(np.median(cat)), p95=float(np.quantile(cat, 0.95)))

    return LOOResult(
        mode=mode,
        full_stats=_stats(de_full_all),
        tone_only_stats=_stats(de_tone_all),
        native_baseline_stats=_stats(de_base_all),
        native_unexposed_stats=_stats(de_unexp_all),
        per_scene_full_median=per_scene_full,
        per_scene_baseline_median=per_scene_base,
    )


def make_mono_tone(std_tone: ToneCurve) -> ToneCurve:
    """Steeper parametric tone curve for `leica-mono` from `leica-standard`.

    Formula (perceptual S-curve contrast around display mid-grey v = 0.5):
        v  = y_std^(1 / 2.2)
        v' = 0.5 * (2 * v)^1.25                 if v <= 0.5
           = 1 - 0.5 * (2 * (1 - v))^1.25       if v > 0.5
        y_mono = (v')^2.2
    Preserves endpoints (0 -> 0, 1 -> 1), C1 continuity at mid-grey, and strict
    monotonicity while deepening shadows and boosting midtone contrast by 1.25x.
    """
    y_std = np.clip(np.asarray(std_tone.y, dtype=np.float64), 0.0, 1.0)
    v = np.power(y_std, 1.0 / MONO_GAMMA_SPACE)
    c = MONO_CONTRAST_EXPONENT
    v_steep = np.where(
        v <= 0.5,
        0.5 * np.power(2.0 * v, c),
        1.0 - 0.5 * np.power(2.0 * (1.0 - v), c),
    )
    y_mono = np.power(np.clip(v_steep, 0.0, 1.0), MONO_GAMMA_SPACE)
    y_mono[0] = 0.0
    y_mono[-1] = 1.0
    return ToneCurve(
        mode="perChannel",
        log2_x=std_tone.log2_x,
        y=tuple(float(val) for val in y_mono),
    )


def build_profiles(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[dict[str, ColorProfile], dict[str, LOOResult], np.ndarray]:
    """Fit `leica-standard` (selecting better LOO tone mode) and build `leica-mono` & `native`."""
    scenes = load_scenes(data_dir)
    loo_by_mode = {
        mode: evaluate_loo(scenes, mode=mode)
        for mode in ("perChannel", "luminance")
    }
    chosen_mode = min(
        loo_by_mode,
        key=lambda m: (loo_by_mode[m].full_stats.median, loo_by_mode[m].full_stats.p95),
    )
    chosen_loo = loo_by_mode[chosen_mode]

    # Fit final `leica-standard` on all 5 scenes using the LOO-selected tone mode
    exposure, tone = fit_exposure_and_tone(scenes, mode=chosen_mode)
    chroma, support = fit_chroma_map(scenes, exposure, tone)

    scene_names = tuple(sc.name for sc in scenes)
    leica_standard = ColorProfile(
        version=1,
        id="leica-standard",
        name="Leica-style Standard",
        kind="fitted",
        exposure=exposure,
        tone=tone,
        chroma=chroma,
        mono=None,
        fit=FitMetadata(
            scenes=scene_names,
            loo_delta_e2000=chosen_loo.full_stats,
            native_baseline_delta_e2000=chosen_loo.native_baseline_stats,
        ),
        source=(
            "Fitted from 5 CC0 daylight Leica DNG+JPEG pairs (raw.pixls.us: CL, M10, Q Typ 116, "
            "Q2, SL Typ 601). Native baseline: Glasswork SDR softRollOff(knee=0.85, luma) with "
            "LOO-matched scalar exposure and no chroma map."
        ),
    )

    w_sum = sum(MONO_WEIGHTS)
    mono_weights = tuple(w / w_sum for w in MONO_WEIGHTS)
    leica_mono = ColorProfile(
        version=1,
        id="leica-mono",
        name="Leica-style Mono",
        kind="parametric",
        exposure=exposure,
        tone=make_mono_tone(tone),
        chroma=None,
        mono=MonoMix(weights=(mono_weights[0], mono_weights[1], mono_weights[2])),
        fit=None,
        source=(
            "Parametric monochrome: RGB weights (0.30, 0.59, 0.11) + leica-standard tone curve "
            "steepened via perceptual S-curve v=y^(1/2.2), S_1.25(v), y_mono=S_1.25(v)^2.2."
        ),
    )

    native = ColorProfile(
        version=1,
        id="native",
        name="Native",
        kind="native",
    )

    profiles = {
        "leica-standard": leica_standard,
        "leica-mono": leica_mono,
        "native": native,
    }
    return profiles, loo_by_mode, support


def write_swift_parity_fixture(
    profiles: dict[str, ColorProfile],
    out_path: Path = DEFAULT_SWIFT_FIXTURE,
) -> Path:
    """Write a deterministic JSON sample fixture so Swift `GlassworkCore` tests match Python."""
    # Fixed diverse linear Display P3 sample colours: neutrals, shadows, midtones, saturated hues, HDR, negative
    samples: list[list[float]] = [
        [0.0, 0.0, 0.0],
        [-0.05, 0.0, 0.02],
        [0.01, 0.01, 0.01],
        [0.18, 0.18, 0.18],
        [0.50, 0.50, 0.50],
        [1.00, 1.00, 1.00],
        [1.15, 1.15, 1.15],
        [1.60, 1.60, 1.60],
        [2.50, 2.50, 2.50],
        [12.0, 12.0, 12.0],
        [0.45, 0.12, 0.08],  # warm red
        [0.35, 0.22, 0.14],  # skin-like warm midtone
        [0.14, 0.28, 0.07],  # foliage green
        [0.06, 0.22, 0.30],  # cyan-teal
        [0.09, 0.18, 0.42],  # sky blue
        [0.32, 0.10, 0.36],  # magenta-purple
        [0.85, 0.65, 0.10],  # bright yellow highlight
        [1.80, 0.90, 0.30],  # HDR warm highlight
        [0.20, 0.70, 2.40],  # HDR blue highlight
    ]
    sample_arr = np.asarray(samples, dtype=np.float64)

    # Reload from serialized dicts so fixture reflects exact rounded JSON values on disk
    reloaded = {pid: ColorProfile.from_dict(prof.to_dict()) for pid, prof in profiles.items()}
    # Also include a luminance-mode variant of leica-standard so Swift tests both tone modes
    std = reloaded["leica-standard"]
    assert std.tone is not None
    lum_variant = ColorProfile(
        version=1,
        id="leica-standard-luminance-test",
        name="Luminance Tone Mode Test",
        kind="fitted",
        exposure=std.exposure,
        tone=ToneCurve(mode="luminance", log2_x=std.tone.log2_x, y=std.tone.y),
        chroma=std.chroma,
        mono=None,
        fit=None,
    )

    cases: list[dict[str, object]] = []
    for pid, prof in [
        ("leica-standard", reloaded["leica-standard"]),
        ("leica-mono", reloaded["leica-mono"]),
        ("native", reloaded["native"]),
        ("luminance-variant", lum_variant),
    ]:
        for rendered in (False, True):
            out = apply_profile(sample_arr, prof, rendered_input=rendered)
            cases.append(
                {
                    "profileId": pid,
                    "renderedInput": rendered,
                    "outputs": [[round(float(c), 6) for c in row] for row in out],
                }
            )

    payload = {
        "samples": samples,
        "luminanceVariantProfile": lum_variant.to_dict(),
        "cases": cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m color.fit",
        description="Fit Leica-style colour profiles and write Resources/Color/*.json.",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="Scene pair directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output Resources/Color directory")
    parser.add_argument(
        "--write-swift-fixture",
        action="store_true",
        help=f"Also regenerate Swift parity fixture at {DEFAULT_SWIFT_FIXTURE}",
    )
    args = parser.parse_args(argv)

    profiles, loo_by_mode, support = build_profiles(args.data)
    for pid, prof in profiles.items():
        path = prof.save(args.out / f"{pid}.json")
        print(f"[color.fit] wrote {path}")

    if args.write_swift_fixture:
        fx = write_swift_parity_fixture(profiles)
        print(f"[color.fit] wrote Swift parity fixture {fx}")

    std = profiles["leica-standard"]
    assert std.tone is not None and std.fit is not None
    chosen = std.tone.mode

    print("\n=== Leave-One-Scene-Out Cross-Validation (CIEDE2000) ===")
    for mode, res in loo_by_mode.items():
        tag = " <-- CHOSEN" if mode == chosen else ""
        print(
            f"  mode={mode:10s}: full med={res.full_stats.median:.3f} p95={res.full_stats.p95:.3f} "
            f"| tone-only med={res.tone_only_stats.median:.3f} p95={res.tone_only_stats.p95:.3f}{tag}"
        )
    chosen_res = loo_by_mode[chosen]
    print(
        f"  native baseline (softRollOff 0.85, LOO exposure): "
        f"med={chosen_res.native_baseline_stats.median:.3f} p95={chosen_res.native_baseline_stats.p95:.3f}"
    )
    print(
        f"  native unexposed (softRollOff 0.85, exp=1.0):     "
        f"med={chosen_res.native_unexposed_stats.median:.3f} p95={chosen_res.native_unexposed_stats.p95:.3f}"
    )
    beats = chosen_res.full_stats.median < chosen_res.native_baseline_stats.median
    print(f"  Beats native baseline on held-out scenes: {beats}")
    print("\n  Per-scene held-out median dE2000 (profile vs native baseline):")
    for sname, med_f in chosen_res.per_scene_full_median.items():
        med_b = chosen_res.per_scene_baseline_median[sname]
        print(f"    {sname:52s}: {med_f:.2f} vs {med_b:.2f}")

    print(f"\n=== Final leica-standard (mode={chosen}, exposure={std.exposure:.4f}) ===")
    print("  Tone curve (log2X -> y):")
    for u, y in zip(std.tone.log2_x, std.tone.y):
        print(f"    {u:+6.2f} -> {y:.6f}")
    print("\n  Chroma node pixel support (3 lightness bands x 12 hues 0..330 deg):")
    band_labels = ("shadows [0.00-0.33]", "midtones [0.33-0.66]", "highlights [0.66-1.00]")
    for bi, label in enumerate(band_labels):
        vals = [int(round(v)) for v in support[bi]]
        print(f"    {label:24s}: {vals}")

    # Report weakly supported hues (< 500 pixels across all 3 bands)
    hue_totals = support.sum(axis=0)
    weak_hues = [f"{j * 30}deg ({int(round(hue_totals[j]))} px)" for j in range(12) if hue_totals[j] < 500]
    if weak_hues:
        print(f"  Weakly supported hues (<500 px total, shrunk toward identity): {', '.join(weak_hues)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
