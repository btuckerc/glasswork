"""PSF synthesis: focusing, chief-ray aiming, stratified pupil sampling, CIE->P3 splatting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .lens import HALF_DIAGONAL_MM, LAMBDA_D, Lens
from .trace import (
    ParaxialSummary,
    TraceResult,
    compute_stop_radius,
    find_chief_ray,
    paraxial_analysis,
    trace_marginal_ray,
    trace_rays,
)

PSF_SIZE: int = 32
WAVELENGTHS_NM: tuple[float, ...] = (420.0, 463.3, 506.7, 550.0, 593.3, 636.7, 680.0)
DEFAULT_DEFOCUS_MM: tuple[float, ...] = (
    -2.4,
    -1.2,
    -0.6,
    -0.3,
    -0.15,
    -0.08,
    -0.04,
    -0.02,
    -0.01,
    0.0,
    0.01,
    0.02,
    0.04,
    0.08,
    0.15,
    0.3,
    0.6,
    1.2,
    2.4,
)
DEFAULT_FIELD_HEIGHTS: tuple[float, ...] = (0.0, 0.2, 0.38, 0.52, 0.65, 0.76, 0.85, 1.0)
FOCUS_DISTANCE_MM: float = 2000.0
MIN_EXTENT_MM: float = 0.004
EXTENT_MARGIN: float = 1.15
EXTENT_ENERGY_QUANTILE: float = 0.995
DEFAULT_RAYS: int = 24000
DEFAULT_SEED: int = 20260401

# CIE Standard Illuminant D65 relative SPD (400..700 nm, 10 nm steps)
_D65_WL = np.arange(400.0, 701.0, 10.0)
_D65_SPD = np.array(
    [
        82.7549, 91.4860, 93.4318, 86.6823, 104.8650,
        117.0080, 117.8120, 114.8610, 115.9230, 108.8110,
        109.3540, 107.8020, 104.7900, 107.6890, 104.4050,
        104.0460, 100.0000, 96.3342, 95.7880, 88.6856,
        90.0062, 89.5991, 87.6987, 83.2886, 83.6992,
        80.0268, 80.2146, 82.2778, 78.2842, 69.7213,
        71.6091,
    ],
    dtype=np.float64,
)


def _display_p3_matrix() -> np.ndarray:
    """Exact CIE XYZ -> linear Display P3 (D65) 3x3 matrix from SMPTE RP 431-2 primaries."""
    xr, yr = 0.680, 0.320
    xg, yg = 0.265, 0.690
    xb, yb = 0.150, 0.060
    xw, yw = 0.3127, 0.3290
    m_prim = np.array(
        [
            [xr / yr, xg / yg, xb / yb],
            [1.0, 1.0, 1.0],
            [(1.0 - xr - yr) / yr, (1.0 - xg - yg) / yg, (1.0 - xb - yb) / yb],
        ],
        dtype=np.float64,
    )
    xyz_w = np.array([xw / yw, 1.0, (1.0 - xw - yw) / yw], dtype=np.float64)
    scale = np.linalg.solve(m_prim, xyz_w)
    m_p3_to_xyz = m_prim * scale[None, :]
    return np.linalg.inv(m_p3_to_xyz)


XYZ_TO_LINEAR_P3: np.ndarray = _display_p3_matrix()


def cie1931_xyz(wavelengths_nm: Sequence[float] | np.ndarray) -> np.ndarray:
    """CIE 1931 2-deg color matching functions via Wyman, Sloan & Shirley (2013) fit."""
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    t1 = (lam - 442.0) * np.where(lam < 442.0, 0.0624, 0.0374)
    t2 = (lam - 599.8) * np.where(lam < 599.8, 0.0264, 0.0323)
    t3 = (lam - 501.1) * np.where(lam < 501.1, 0.0490, 0.0382)
    x = (
        0.362 * np.exp(-0.5 * t1 * t1)
        + 1.056 * np.exp(-0.5 * t2 * t2)
        - 0.065 * np.exp(-0.5 * t3 * t3)
    )

    u1 = (lam - 568.8) * np.where(lam < 568.8, 0.0213, 0.0247)
    u2 = (lam - 530.9) * np.where(lam < 530.9, 0.0613, 0.0322)
    y = 0.821 * np.exp(-0.5 * u1 * u1) + 0.286 * np.exp(-0.5 * u2 * u2)

    v1 = (lam - 437.0) * np.where(lam < 437.0, 0.0845, 0.0278)
    v2 = (lam - 459.0) * np.where(lam < 459.0, 0.0385, 0.0725)
    z = 1.217 * np.exp(-0.5 * v1 * v1) + 0.681 * np.exp(-0.5 * v2 * v2)
    return np.stack([x, y, z], axis=-1)


def spectral_xyz_weights(wavelengths_nm: Sequence[float] = WAVELENGTHS_NM) -> np.ndarray:
    """Return (K, 3) D65-weighted CIE 1931 XYZ integration weights for wavelengths_nm."""
    wl = np.asarray(wavelengths_nm, dtype=np.float64)
    k = len(wl)
    if k == 1:
        dw = np.array([1.0], dtype=np.float64)
    else:
        dw = np.empty(k, dtype=np.float64)
        dw[0] = 0.5 * (wl[1] - wl[0])
        dw[-1] = 0.5 * (wl[-1] - wl[-2])
        if k > 2:
            dw[1:-1] = 0.5 * (wl[2:] - wl[:-2])

    spd = np.interp(wl, _D65_WL, _D65_SPD)
    return cie1931_xyz(wl) * (spd * dw)[:, None]


def xyz_to_white_balanced_p3_matrix(
    wavelengths_nm: Sequence[float] = WAVELENGTHS_NM,
) -> np.ndarray:
    """Return (3, 3) XYZ -> linear Display P3 matrix white-balanced for wavelengths_nm.

    Scales each Display P3 channel so a flat (achromatic) spectrum summed across
    `wavelengths_nm` maps to exact (1, 1, 1) before any gamut clamp.
    """
    w_xyz = spectral_xyz_weights(wavelengths_nm)
    rgb_white = w_xyz.sum(axis=0) @ XYZ_TO_LINEAR_P3.T
    if np.any(rgb_white <= 0.0):
        raise ValueError("Wavelength grid does not cover all Display P3 channels")
    return XYZ_TO_LINEAR_P3 / rgb_white[:, None]


def spectral_p3_weights(wavelengths_nm: Sequence[float] = WAVELENGTHS_NM) -> np.ndarray:
    """Return (K, 3) non-negative linear Display P3 weights normalized to sum to (1, 1, 1)."""
    xyz = spectral_xyz_weights(wavelengths_nm)
    rgb = xyz @ XYZ_TO_LINEAR_P3.T
    # Clamp negative out-of-gamut monochromatic lobes so PSF taps stay non-negative
    rgb = np.maximum(rgb, 0.0)
    col_sums = rgb.sum(axis=0, keepdims=True)
    if np.any(col_sums <= 0.0):
        raise ValueError("Wavelength grid does not cover all Display P3 channels")
    return rgb / col_sums


def sample_pupil_disk(
    radius: float,
    n_rays: int,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic area-stratified golden-angle Fibonacci disk samples (blue-noise isotropic)."""
    n = max(int(n_rays), 16)
    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=np.float64)
    # One sample per equal-area radial annulus with deterministic intra-stratum jitter
    r = radius * np.sqrt((idx + 0.25 + 0.5 * rng.random(n)) / n)
    phi0 = float(rng.random()) * (2.0 * math.pi)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = phi0 + idx * golden_angle
    return r * np.cos(theta), r * np.sin(theta)


def _splat_tent(
    xr: np.ndarray,
    yr: np.ndarray,
    extent: float,
    ray_weights: np.ndarray,
    size: int = PSF_SIZE,
) -> np.ndarray:
    """Splat hits (xr, yr) into a (size, size) grid over [-extent, +extent]^2 with a 1-texel tent."""
    grid = np.zeros((size, size), dtype=np.float64)
    if xr.size == 0:
        return grid

    inv_ext = 1.0 / extent
    fx = (xr * inv_ext + 1.0) * (0.5 * size) - 0.5
    fy = (yr * inv_ext + 1.0) * (0.5 * size) - 0.5

    ix0 = np.floor(fx).astype(np.int64)
    iy0 = np.floor(fy).astype(np.int64)
    tx = fx - ix0
    ty = fy - iy0

    wx0 = 1.0 - tx
    wx1 = tx
    wy0 = 1.0 - ty
    wy1 = ty

    n_pix = size * size
    flat = np.zeros(n_pix, dtype=np.float64)

    for ox, wx in ((0, wx0), (1, wx1)):
        ix = ix0 + ox
        x_ok = (ix >= 0) & (ix < size)
        for oy, wy in ((0, wy0), (1, wy1)):
            iy = iy0 + oy
            ok = x_ok & (iy >= 0) & (iy < size)
            if np.any(ok):
                idx = iy[ok] * size + ix[ok]
                w = (wx[ok] * wy[ok]) * ray_weights[ok]
                flat += np.bincount(idx, weights=w, minlength=n_pix)

    return flat.reshape(size, size)


@dataclass(frozen=True)
class StopFocus:
    """Focus and marginal-ray calibration for one stop at object plane z_obj."""

    f_number: float
    stop_radius: float
    z_obj: float
    z_focus: float
    marginal_slope: float  # |dx_m / dz_m| at λd for the real on-axis marginal ray
    r_ep_marginal: float   # entrance-pupil radius of the real marginal ray from z_obj


def focus_at_distance(
    lens: Lens,
    f_number: float,
    focus_distance_mm: float = FOCUS_DISTANCE_MM,
    paraxial: ParaxialSummary | None = None,
) -> StopFocus:
    """Focus the lens on an on-axis point at z_obj = -focus_distance_mm (minimum RMS spot at λd)."""
    parax = paraxial if paraxial is not None else paraxial_analysis(lens, LAMBDA_D)
    z_obj = -float(focus_distance_mm)
    stop_radius = compute_stop_radius(lens, f_number, LAMBDA_D, paraxial=parax)

    # Real marginal ray from z_obj grazing the stop edge
    marg = trace_marginal_ray(lens, z_obj, stop_radius, LAMBDA_D, paraxial=parax)
    if not marg.valid[0] or abs(marg.dz[0]) < 1e-12:
        raise RuntimeError(
            f"Lens {lens.id!r} failed marginal ray trace at f/{f_number} (z_obj={z_obj})"
        )
    marginal_slope = float(abs(marg.dx[0] / marg.dz[0]))
    if marginal_slope < 1e-9:
        raise RuntimeError(f"Lens {lens.id!r} has degenerate marginal ray slope at f/{f_number}")

    # Find entrance-pupil radius for the 2 m conjugate
    r_ep_est = stop_radius / max(parax.pupil_magnification, 1e-6)
    z_ep = parax.z_entrance_pupil
    dz_ep = z_ep - z_obj

    # Sample an on-axis bundle at λd and find exact closed-form minimum-RMS focus plane
    xp, yp = sample_pupil_disk(r_ep_est * 1.15, n_rays=2048, seed=DEFAULT_SEED)
    ox = np.zeros_like(xp)
    oy = np.zeros_like(yp)
    oz = np.full_like(xp, z_obj)
    res = trace_rays(
        lens,
        ox=ox,
        oy=oy,
        oz=oz,
        dx=xp,
        dy=yp,
        dz=np.full_like(xp, dz_ep),
        wavelength_nm=LAMBDA_D,
        stop_radius=stop_radius,
        clip_apertures=True,
        apply_blades=lens.blades_active_at(f_number),
    )
    if int(np.count_nonzero(res.valid)) < 32:
        raise RuntimeError(
            f"Lens {lens.id!r} transmitted too few on-axis focus rays at f/{f_number}"
        )

    z_ref = parax.z_focal
    x0, y0 = res.intersect_z(z_ref)
    v = res.valid
    x0 = x0[v]
    y0 = y0[v]
    u = res.dx[v] / res.dz[v]
    w = res.dy[v] / res.dz[v]

    denom = float(np.sum(u * u + w * w))
    if denom < 1e-18:
        raise RuntimeError(f"Lens {lens.id!r} has zero ray convergence at f/{f_number}")
    dz_best = -float(np.sum(x0 * u + y0 * w)) / denom
    z_focus = z_ref + dz_best

    # Track true entrance-pupil max radius of valid on-axis rays
    r_ep_actual = float(np.max(np.hypot(xp[v], yp[v])))
    r_ep_marginal = max(r_ep_actual, r_ep_est)

    return StopFocus(
        f_number=float(f_number),
        stop_radius=stop_radius,
        z_obj=z_obj,
        z_focus=z_focus,
        marginal_slope=marginal_slope,
        r_ep_marginal=r_ep_marginal,
    )


def find_field_object(
    lens: Lens,
    z_obj: float,
    z_focus: float,
    field_height: float,
    paraxial: ParaxialSummary | None = None,
) -> tuple[float, float, TraceResult]:
    """Solve for (x_obj, x_ep_chief, chief_trace) so the λd chief ray lands at +h * 21.6333 mm."""
    parax = paraxial if paraxial is not None else paraxial_analysis(lens, LAMBDA_D)
    x_target = float(field_height) * HALF_DIAGONAL_MM

    if abs(x_target) < 1e-12:
        x_ep, chief = find_chief_ray(lens, z_obj, 0.0, LAMBDA_D, paraxial=parax)
        return 0.0, x_ep, chief

    # Paraxial initial guess (negative magnification => x_obj < 0 for x_target > 0)
    s_obj = abs(z_obj - parax.z_entrance_pupil)
    m_parax = -parax.efl / max(s_obj - parax.efl, 1.0)
    x0 = x_target / m_parax
    x1 = x0 * 0.98

    def eval_chief(x_o: float) -> tuple[float, TraceResult, float] | None:
        x_ep, res = find_chief_ray(lens, z_obj, x_o, LAMBDA_D, paraxial=parax)
        if not res.valid[0] or abs(res.dz[0]) < 1e-12:
            return None
        xi, _ = res.intersect_z(z_focus)
        return x_ep, res, float(xi[0] - x_target)

    out0 = eval_chief(x0)
    if out0 is None:
        raise RuntimeError(
            f"Lens {lens.id!r} failed chief ray at field height {field_height}"
        )
    out1 = eval_chief(x1)
    if out1 is None:
        x1 = x0 * 0.995
        out1 = eval_chief(x1)
    if out1 is None:
        raise RuntimeError(
            f"Lens {lens.id!r} failed chief ray bracket at field height {field_height}"
        )

    best_x = x0
    best_out = out0
    e0 = out0[2]
    e1 = out1[2]

    for _ in range(14):
        if abs(e0) < 1e-7:
            best_x = x0
            best_out = out0
            break
        denom = e0 - e1
        if abs(denom) < 1e-15:
            break
        x_next = x0 - e0 * (x0 - x1) / denom
        out_next = eval_chief(x_next)
        if out_next is None:
            x_next = 0.5 * (x0 + x_next)
            out_next = eval_chief(x_next)
            if out_next is None:
                break
        x1, out1, e1 = x0, out0, e0
        x0, out0, e0 = x_next, out_next, out_next[2]
        best_x = x0
        best_out = out0

    if abs(best_out[2]) > 0.05:
        raise RuntimeError(
            f"Lens {lens.id!r} chief ray did not converge at h={field_height} (err={best_out[2]:.4f} mm)"
        )
    return best_x, best_out[0], best_out[1]


@dataclass
class _FieldWaveBundle:
    """Valid rays exiting the lens at z_focus for one (field, wavelength)."""

    x_f: np.ndarray
    y_f: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    weights: np.ndarray  # per-ray relative solid-angle weight (dA * cos^3 theta_inc)
    total_weight: float


@dataclass
class StopPSFBank:
    """PSF cube and per-field extents for a single f-stop."""

    f_number: float
    psfs: np.ndarray              # float32, shape (D, H, psf_size, psf_size, 4), alpha=0
    extents_mm: list[list[float]] # shape (D, H)
    focus: StopFocus


def _energy_quantile_radius(
    wave_bundles: Sequence[_FieldWaveBundle],
    x_c: float,
    delta: float,
    on_axis_weights: np.ndarray,
    wave_energy: np.ndarray,
    quantile: float = EXTENT_ENERGY_QUANTILE,
) -> float:
    """Return the radius about (x_c, 0) enclosing `quantile` of total weighted ray energy."""
    r_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    for ki, b in enumerate(wave_bundles):
        if b.x_f.size == 0:
            continue
        xr = b.x_f + delta * b.ux - x_c
        yr = b.y_f + delta * b.uy
        r_parts.append(np.hypot(xr, yr))
        w_parts.append((b.weights / on_axis_weights[ki]) * wave_energy[ki])
    if not r_parts:
        return 0.0
    rs = np.concatenate(r_parts)
    ws = np.concatenate(w_parts)
    total = float(ws.sum())
    if total <= 0.0:
        return 0.0
    order = np.argsort(rs, kind="mergesort")
    rs_sorted = rs[order]
    cdf = np.cumsum(ws[order])
    idx = int(np.searchsorted(cdf, quantile * total, side="left"))
    idx = min(idx, rs_sorted.size - 1)
    return float(rs_sorted[idx])


def _trace_field_wavelength(
    lens: Lens,
    focus: StopFocus,
    parax: ParaxialSummary,
    x_obj: float,
    x_ep_chief: float,
    wavelength_nm: float,
    base_xp: np.ndarray,
    base_yp: np.ndarray,
    r_sample_base: float,
) -> _FieldWaveBundle:
    """Trace stratified pupil bundle for one (field, wavelength), auto-expanding if pupil shifts."""
    z_obj = focus.z_obj
    z_ep = parax.z_entrance_pupil
    dz_ep = z_ep - z_obj

    scale_factor = 1.0
    for attempt in range(3):
        xp = x_ep_chief + base_xp * scale_factor
        yp = base_yp * scale_factor
        n = xp.size
        ox = np.full(n, x_obj, dtype=np.float64)
        oy = np.zeros(n, dtype=np.float64)
        oz = np.full(n, z_obj, dtype=np.float64)

        vx = xp - x_obj
        vy = yp
        vz = np.full(n, dz_ep, dtype=np.float64)
        res = trace_rays(
            lens,
            ox=ox,
            oy=oy,
            oz=oz,
            dx=vx,
            dy=vy,
            dz=vz,
            wavelength_nm=wavelength_nm,
            stop_radius=focus.stop_radius,
            clip_apertures=True,
            apply_blades=lens.blades_active_at(focus.f_number),
        )
        v = res.valid
        n_valid = int(np.count_nonzero(v))
        if n_valid == 0:
            return _FieldWaveBundle(
                x_f=np.empty(0, dtype=np.float64),
                y_f=np.empty(0, dtype=np.float64),
                ux=np.empty(0, dtype=np.float64),
                uy=np.empty(0, dtype=np.float64),
                weights=np.empty(0, dtype=np.float64),
                total_weight=0.0,
            )

        # Verify no passing ray was clipped by the sampling disk boundary
        r_valid_max = float(np.max(np.hypot(base_xp[v] * scale_factor, base_yp[v] * scale_factor)))
        r_limit = r_sample_base * scale_factor
        if attempt < 2 and r_valid_max > 0.985 * r_limit:
            scale_factor *= 1.35
            continue

        x_f, y_f = res.intersect_z(focus.z_focus)
        dz_v = res.dz[v]
        area_weight = scale_factor * scale_factor
        # Solid-angle Jacobian dOmega / dA_pupil = cos^3(theta_inc) / dz_ep^2
        r_inc = np.sqrt(vx[v] * vx[v] + vy[v] * vy[v] + vz[v] * vz[v])
        cos_inc = vz[v] / r_inc
        ray_w = area_weight * (cos_inc * cos_inc * cos_inc)
        return _FieldWaveBundle(
            x_f=x_f[v],
            y_f=y_f[v],
            ux=res.dx[v] / dz_v,
            uy=res.dy[v] / dz_v,
            weights=ray_w,
            total_weight=float(np.sum(ray_w)),
        )

    raise RuntimeError("Unreachable pupil expansion loop exit")


def compute_stop_bank(
    lens: Lens,
    f_number: float,
    defocus_mm: Sequence[float] = DEFAULT_DEFOCUS_MM,
    field_heights: Sequence[float] = DEFAULT_FIELD_HEIGHTS,
    wavelengths_nm: Sequence[float] = WAVELENGTHS_NM,
    n_rays: int = DEFAULT_RAYS,
    psf_size: int = PSF_SIZE,
    focus_distance_mm: float = FOCUS_DISTANCE_MM,
    seed: int = DEFAULT_SEED,
    paraxial: ParaxialSummary | None = None,
) -> StopPSFBank:
    """Compute the full (defocus, field) PSF bank for a single f-number."""
    parax = paraxial if paraxial is not None else paraxial_analysis(lens, LAMBDA_D)
    focus = focus_at_distance(lens, f_number, focus_distance_mm, paraxial=parax)

    weights_xyz = spectral_xyz_weights(wavelengths_nm)  # (K, 3)
    m_xyz_to_p3 = xyz_to_white_balanced_p3_matrix(wavelengths_nm)  # (3, 3)
    wave_energy = spectral_p3_weights(wavelengths_nm).mean(axis=1)  # (K,)
    n_defocus = len(defocus_mm)
    n_fields = len(field_heights)
    n_waves = len(wavelengths_nm)

    # Sample the entrance pupil once per (stop, field) across all wavelengths so
    # an achromatic lens has zero inter-channel sampling noise.
    r_sample_base = focus.r_ep_marginal * 1.18
    # Oversample slightly so at least ~n_rays land inside the active pupil
    n_sample = int(math.ceil(n_rays * 1.35))

    bundles: list[list[_FieldWaveBundle]] = []
    chief_x0 = np.empty(n_fields, dtype=np.float64)
    chief_ux = np.empty(n_fields, dtype=np.float64)

    for fi, h in enumerate(field_heights):
        x_obj, x_ep_chief, chief_res = find_field_object(
            lens, focus.z_obj, focus.z_focus, h, paraxial=parax
        )
        cx, _ = chief_res.intersect_z(focus.z_focus)
        chief_x0[fi] = float(cx[0])
        chief_ux[fi] = float(chief_res.dx[0] / chief_res.dz[0])

        # Deterministic per-(stop, field) pupil stratification
        field_seed = seed + int(round(f_number * 100)) * 997 + fi * 31
        base_xp, base_yp = sample_pupil_disk(r_sample_base, n_sample, seed=field_seed)

        wave_bundles: list[_FieldWaveBundle] = []
        for wl in wavelengths_nm:
            b = _trace_field_wavelength(
                lens=lens,
                focus=focus,
                parax=parax,
                x_obj=x_obj,
                x_ep_chief=x_ep_chief,
                wavelength_nm=float(wl),
                base_xp=base_xp,
                base_yp=base_yp,
                r_sample_base=r_sample_base,
            )
            wave_bundles.append(b)
        bundles.append(wave_bundles)

    # On-axis reference transmission weight per wavelength (require field 0 to be h=0, else trace h=0)
    has_on_axis_field0 = abs(field_heights[0]) < 1e-12
    if has_on_axis_field0:
        on_axis_bundles = bundles[0]
    else:
        base_xp0, base_yp0 = sample_pupil_disk(
            r_sample_base, n_sample, seed=seed + int(round(f_number * 100)) * 997
        )
        on_axis_bundles = [
            _trace_field_wavelength(
                lens, focus, parax, 0.0, 0.0, float(wl), base_xp0, base_yp0, r_sample_base
            )
            for wl in wavelengths_nm
        ]
    on_axis_weights = np.array([b.total_weight for b in on_axis_bundles], dtype=np.float64)

    if np.any(on_axis_weights <= 0.0):
        raise RuntimeError(
            f"Lens {lens.id!r} has zero on-axis transmission at f/{f_number} for some wavelengths"
        )

    psfs = np.zeros((n_defocus, n_fields, psf_size, psf_size, 4), dtype=np.float32)
    extents_mm: list[list[float]] = []

    def _splat_bundle_to_p3(
        wave_bundles: list[_FieldWaveBundle], x_c: float, delta: float, extent: float
    ) -> np.ndarray:
        """Sum CIE XYZ across wavelengths per texel, convert to Display P3, and clamp once."""
        xyz_acc = np.zeros((psf_size, psf_size, 3), dtype=np.float64)
        for ki in range(n_waves):
            b = wave_bundles[ki]
            if b.x_f.size == 0:
                continue
            xr = b.x_f + delta * b.ux - x_c
            yr = b.y_f + delta * b.uy
            ray_w = b.weights / on_axis_weights[ki]
            grid_k = _splat_tent(xr, yr, extent, ray_w, size=psf_size)
            w_xyz = weights_xyz[ki]
            xyz_acc[:, :, 0] += w_xyz[0] * grid_k
            xyz_acc[:, :, 1] += w_xyz[1] * grid_k
            xyz_acc[:, :, 2] += w_xyz[2] * grid_k
        rgb = xyz_acc @ m_xyz_to_p3.T
        return np.maximum(rgb, 0.0)

    for di, c_mm in enumerate(defocus_mm):
        delta = float(c_mm) / (2.0 * focus.marginal_slope)

        # Pass 1: per-field extent = max(1.15 * 99.5%-energy radius about chief ray, 0.004 mm)
        defocus_extents: list[float] = []
        for fi in range(n_fields):
            x_c = chief_x0[fi] + delta * chief_ux[fi]
            r_q = _energy_quantile_radius(
                bundles[fi], x_c, delta, on_axis_weights, wave_energy
            )
            defocus_extents.append(max(EXTENT_MARGIN * r_q, MIN_EXTENT_MM))
        extents_mm.append(defocus_extents)

        # Pass 2: splat each field on its own extent, sum XYZ over wavelengths per texel,
        # convert to P3, clamp once, and divide all fields in this defocus bin by the on-axis
        # post-clamp per-channel sum so on-axis white balance stays exact (1, 1, 1) while
        # preserving off-axis vignetting.
        rgb_fields = [
            _splat_bundle_to_p3(
                bundles[fi], chief_x0[fi] + delta * chief_ux[fi], delta, defocus_extents[fi]
            )
            for fi in range(n_fields)
        ]
        if has_on_axis_field0:
            on_axis_rgb_sum = rgb_fields[0].sum(axis=(0, 1))
        else:
            r_q0 = _energy_quantile_radius(
                on_axis_bundles, 0.0, delta, on_axis_weights, wave_energy
            )
            ext0 = max(EXTENT_MARGIN * r_q0, MIN_EXTENT_MM)
            on_axis_rgb_sum = _splat_bundle_to_p3(
                on_axis_bundles, 0.0, delta, ext0
            ).sum(axis=(0, 1))
        norm_scale = np.where(on_axis_rgb_sum > 0.0, 1.0 / on_axis_rgb_sum, 1.0)

        for fi in range(n_fields):
            psfs[di, fi, :, :, :3] = (rgb_fields[fi] * norm_scale[None, None, :]).astype(
                np.float32
            )
            # Alpha channel stays 0.0 per architecture contract

    return StopPSFBank(
        f_number=float(f_number),
        psfs=psfs,
        extents_mm=extents_mm,
        focus=focus,
    )


def compute_lens_bank(
    lens: Lens,
    stops: Sequence[float] | None = None,
    defocus_mm: Sequence[float] = DEFAULT_DEFOCUS_MM,
    field_heights: Sequence[float] = DEFAULT_FIELD_HEIGHTS,
    wavelengths_nm: Sequence[float] = WAVELENGTHS_NM,
    n_rays: int = DEFAULT_RAYS,
    psf_size: int = PSF_SIZE,
    focus_distance_mm: float = FOCUS_DISTANCE_MM,
    seed: int = DEFAULT_SEED,
) -> tuple[list[float], np.ndarray, list[list[list[float]]]]:
    """Compute the complete PSF bank for a lens: (stops, float16_array, extentMM[stop][defocus][field])."""
    parax = paraxial_analysis(lens, LAMBDA_D)
    stop_list = list(stops) if stops is not None else lens.stops_for_bank()
    n_stops = len(stop_list)
    n_defocus = len(defocus_mm)
    n_fields = len(field_heights)

    cube = np.empty((n_stops, n_defocus, n_fields, psf_size, psf_size, 4), dtype="<f2")
    extents: list[list[list[float]]] = []

    for si, fnum in enumerate(stop_list):
        sb = compute_stop_bank(
            lens=lens,
            f_number=fnum,
            defocus_mm=defocus_mm,
            field_heights=field_heights,
            wavelengths_nm=wavelengths_nm,
            n_rays=n_rays,
            psf_size=psf_size,
            focus_distance_mm=focus_distance_mm,
            seed=seed,
            paraxial=parax,
        )
        cube[si] = sb.psfs.astype("<f2")
        extents.append(sb.extents_mm)

    return stop_list, cube, extents
