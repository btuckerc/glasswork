"""Vectorised real-ray sequential ray tracer and paraxial helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .lens import LAMBDA_D, Lens, Surface


@dataclass(frozen=True)
class ParaxialSummary:
    """Paraxial first-order properties of a lens at a reference wavelength."""

    efl: float
    bfl: float
    z_focal: float
    z_entrance_pupil: float
    pupil_magnification: float  # |y_stop / y_ep|


@dataclass
class TraceResult:
    """Output ray bundle after sequential tracing through a lens."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    dz: np.ndarray
    valid: np.ndarray
    history: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None

    def intersect_z(self, z_plane: float) -> tuple[np.ndarray, np.ndarray]:
        """Extrapolate rays linearly to the plane z = z_plane."""
        dz_safe = np.where(np.abs(self.dz) > 1e-12, self.dz, 1.0)
        t = (z_plane - self.z) / dz_safe
        return self.x + t * self.dx, self.y + t * self.dy


def paraxial_analysis(lens: Lens, wavelength_nm: float = LAMBDA_D) -> ParaxialSummary:
    """Compute exact paraxial EFL, BFL, entrance pupil z, and pupil magnification."""
    indices = lens.indices_at(wavelength_nm)

    # Basis ray 1: (y0=1, u0=0); Basis ray 2: (y0=0, u0=1)
    # Tracks 2x2 transfer matrix M = [[A, B], [C, D]] from z=0 (air) to current surface
    a, b = 1.0, 0.0
    c, d = 0.0, 1.0

    a_stop, b_stop = 1.0, 0.0

    for i, surf in enumerate(lens.surfaces):
        if i == lens.stop_index:
            a_stop, b_stop = a, b

        n1 = float(indices[i])
        n2 = float(indices[i + 1])
        curv = surf.curvature
        power = (n2 - n1) * curv

        # Refraction: n2 * u' = n1 * u - (n2 - n1) * curv * y
        c_new = (n1 * c - power * a) / n2
        d_new = (n1 * d - power * b) / n2
        c, d = c_new, d_new

        # Transfer to next surface (skip after last surface)
        if i + 1 < len(lens.surfaces):
            t = surf.thickness
            a = a + t * c
            b = b + t * d

    if abs(c) < 1e-12:
        raise ValueError(f"Lens {lens.id!r} is afocal (zero paraxial optical power)")

    efl = -1.0 / c
    bfl = -a / c
    z_focal = lens.last_vertex_z + bfl

    if abs(a_stop) < 1e-12:
        z_ep = 0.0
        pupil_mag = 1.0
    else:
        z_ep = b_stop / a_stop
        pupil_mag = abs(a_stop)

    return ParaxialSummary(
        efl=efl,
        bfl=bfl,
        z_focal=z_focal,
        z_entrance_pupil=z_ep,
        pupil_magnification=pupil_mag,
    )


def aperture_mask(
    x: np.ndarray,
    y: np.ndarray,
    radius: float,
    blades: int,
    blade_curvature: float,
    rotation: float = 0.0,
) -> np.ndarray:
    """Boolean mask for points (x, y) inside an iris stop of circumradius `radius`.

    The opening is the intersection of `blades` circular arcs smoothly interpolating
    between a regular polygon (blade_curvature=0) and a circle (blade_curvature=1),
    with polygon vertices lying on the circle of radius `radius`.
    """
    r2 = x * x + y * y
    if blades < 3 or blade_curvature >= 1.0 - 1e-9:
        return r2 <= radius * radius

    kappa = float(np.clip(blade_curvature, 0.0, 1.0))
    cos_half = math.cos(math.pi / blades)
    b = (1.0 - kappa) * cos_half
    r_a = radius * (b + math.sqrt(b * b + kappa * (2.0 - kappa))) / (2.0 - kappa)

    rhs = (r_a * r_a) * (2.0 - kappa)
    c_lin = 2.0 * r_a * (1.0 - kappa)

    inside = r2 <= radius * radius * (1.0 + 1e-9)
    for k in range(blades):
        phi = (2.0 * math.pi * k) / blades + rotation
        proj = x * math.cos(phi) + y * math.sin(phi)
        inside &= (kappa * r2 + c_lin * proj) <= rhs + 1e-12
    return inside


def _asphere_sag_and_du(
    u: np.ndarray, surface: Surface
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (sag, dsag/du, domain_ok) for u = r^2."""
    c = surface.curvature
    if c == 0.0:
        sag = np.zeros_like(u)
        dsag_du = np.zeros_like(u)
        domain_ok = np.ones(u.shape, dtype=bool)
    else:
        q = 1.0 + surface.conic
        rad = 1.0 - q * c * c * u
        domain_ok = rad > 1e-12
        s = np.sqrt(np.maximum(rad, 1e-12))
        sag = (c * u) / (1.0 + s)
        dsag_du = c / (2.0 * s)

    if surface.has_aspheric:
        u_pow = u  # will multiply to u^2, u^3, ...
        for j, coeff in enumerate(surface.aspheric):
            if coeff != 0.0:
                deg_u = j + 2  # r^(2*(j+2)) = u^(j+2)
                dsag_du = dsag_du + (deg_u * coeff) * u_pow
                sag = sag + coeff * (u_pow * u)
            u_pow = u_pow * u
    return sag, dsag_du, domain_ok


def _intersect_surface(
    ox: np.ndarray,
    oy: np.ndarray,
    oz: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    surface: Surface,
    valid: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Intersect rays with a flat, spherical, or conic+even-asphere surface."""
    z_v = surface.z_vertex
    z_rel0 = oz - z_v

    if surface.is_flat:
        ok = valid & (np.abs(dz) > 1e-12)
        dz_safe = np.where(ok, dz, 1.0)
        t = np.where(ok, -z_rel0 / dz_safe, 0.0)
        hx = ox + t * dx
        hy = oy + t * dy
        hz = np.full_like(oz, z_v)
        nx = np.zeros_like(ox)
        ny = np.zeros_like(oy)
        nz = np.where(dz >= 0.0, -1.0, 1.0)
        return hx, hy, hz, nx, ny, nz, ok

    c = surface.curvature

    if not surface.is_asphere:
        # Exact cancellation-free Spencer-Murty sphere intersection:
        # c * t^2 - 2 * G * t + F = 0
        f_val = c * (ox * ox + oy * oy + z_rel0 * z_rel0) - 2.0 * z_rel0
        g_val = dz - c * (ox * dx + oy * dy + z_rel0 * dz)
        disc = g_val * g_val - c * f_val
        ok = valid & (disc > 0.0)
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))

        # Avoid catastrophic cancellation regardless of sign(G)
        denom_pos = g_val + sqrt_disc
        denom_pos_safe = np.where(np.abs(denom_pos) > 1e-15, denom_pos, 1.0)
        t_pos = f_val / denom_pos_safe
        t_neg = (g_val - sqrt_disc) / c
        t = np.where(g_val >= 0.0, t_pos, t_neg)
        t = np.where(ok, t, 0.0)

        hx = ox + t * dx
        hy = oy + t * dy
        z_rel = z_rel0 + t * dz
        hz = z_v + z_rel

        # Ensure hit is on the vertex hemisphere (1 - c * z_rel > 0)
        hemi = 1.0 - c * z_rel
        ok = ok & (hemi > 1e-12)

        # Outward-toward-(-z) normal: (c*hx, c*hy, c*z_rel - 1), unit length on sphere
        nx = c * hx
        ny = c * hy
        nz = -hemi
        inv_len = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-30))
        nx = nx * inv_len
        ny = ny * inv_len
        nz = nz * inv_len

        # Orient normal to oppose incident ray (dot(d, n) <= 0)
        flip = (dx * nx + dy * ny + dz * nz) > 0.0
        nx = np.where(flip, -nx, nx)
        ny = np.where(flip, -ny, ny)
        nz = np.where(flip, -nz, nz)
        return hx, hy, hz, nx, ny, nz, ok

    # Conic / even asphere: initialize from base sphere (if available) or plane, then Newton-Raphson
    dz_safe = np.where(np.abs(dz) > 1e-12, dz, 1.0)
    t = -z_rel0 / dz_safe
    if c != 0.0:
        f_val = c * (ox * ox + oy * oy + z_rel0 * z_rel0) - 2.0 * z_rel0
        g_val = dz - c * (ox * dx + oy * dy + z_rel0 * dz)
        disc = g_val * g_val - c * f_val
        sphere_ok = disc > 0.0
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        denom_pos = g_val + sqrt_disc
        t_sph = np.where(
            g_val >= 0.0,
            f_val / np.where(np.abs(denom_pos) > 1e-15, denom_pos, 1.0),
            (g_val - sqrt_disc) / c,
        )
        t = np.where(sphere_ok, t_sph, t)
    t = np.where(valid, t, 0.0)

    ok = valid.copy()
    for _ in range(16):
        hx = ox + t * dx
        hy = oy + t * dy
        z_rel = z_rel0 + t * dz
        u = hx * hx + hy * hy
        sag, dsag_du, dom_ok = _asphere_sag_and_du(u, surface)
        g = z_rel - sag
        dg_dt = dz - 2.0 * (hx * dx + hy * dy) * dsag_du
        dg_ok = np.abs(dg_dt) > 1e-12
        dt = np.where(ok & dom_ok & dg_ok, g / np.where(dg_ok, dg_dt, 1.0), 0.0)
        t = t - dt
        if np.max(np.abs(dt)) < 1e-12:
            break

    hx = ox + t * dx
    hy = oy + t * dy
    z_rel = z_rel0 + t * dz
    hz = z_v + z_rel
    u = hx * hx + hy * hy
    sag, dsag_du, dom_ok = _asphere_sag_and_du(u, surface)
    ok = ok & dom_ok & (np.abs(z_rel - sag) < 1e-7)

    nx = 2.0 * hx * dsag_du
    ny = 2.0 * hy * dsag_du
    nz = -np.ones_like(ox)
    inv_len = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-30))
    nx = nx * inv_len
    ny = ny * inv_len
    nz = nz * inv_len

    flip = (dx * nx + dy * ny + dz * nz) > 0.0
    nx = np.where(flip, -nx, nx)
    ny = np.where(flip, -ny, ny)
    nz = np.where(flip, -nz, nz)
    return hx, hy, hz, nx, ny, nz, ok


def _refract_snell(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    n1: float,
    n2: float,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised Snell's law refraction; marks TIR rays invalid."""
    if abs(n1 - n2) < 1e-15:
        return dx, dy, dz, valid

    eta = n1 / n2
    cos_i = -(dx * nx + dy * ny + dz * nz)
    cos_i = np.clip(cos_i, 0.0, 1.0)
    sin2_t = (eta * eta) * (1.0 - cos_i * cos_i)
    ok = valid & (sin2_t < 1.0 - 1e-15)
    cos_t = np.sqrt(np.maximum(1.0 - sin2_t, 0.0))

    factor = eta * cos_i - cos_t
    dx2 = eta * dx + factor * nx
    dy2 = eta * dy + factor * ny
    dz2 = eta * dz + factor * nz
    inv_len = 1.0 / np.sqrt(np.maximum(dx2 * dx2 + dy2 * dy2 + dz2 * dz2, 1e-30))
    dx2 = np.where(ok, dx2 * inv_len, dx)
    dy2 = np.where(ok, dy2 * inv_len, dy)
    dz2 = np.where(ok, dz2 * inv_len, dz)
    return dx2, dy2, dz2, ok


def trace_rays(
    lens: Lens,
    ox: np.ndarray,
    oy: np.ndarray,
    oz: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    wavelength_nm: float = LAMBDA_D,
    stop_radius: float | None = None,
    clip_apertures: bool = True,
    apply_blades: bool = True,
    start_surface: int = 0,
    end_surface: int | None = None,
    record_history: bool = False,
) -> TraceResult:
    """Sequentially trace a ray bundle through lens.surfaces[start_surface:end_surface]."""
    x = np.asarray(ox, dtype=np.float64).copy()
    y = np.asarray(oy, dtype=np.float64).copy()
    z = np.asarray(oz, dtype=np.float64).copy()
    vx = np.asarray(dx, dtype=np.float64).copy()
    vy = np.asarray(dy, dtype=np.float64).copy()
    vz = np.asarray(dz, dtype=np.float64).copy()

    inv_norm = 1.0 / np.sqrt(np.maximum(vx * vx + vy * vy + vz * vz, 1e-30))
    vx *= inv_norm
    vy *= inv_norm
    vz *= inv_norm

    valid = np.ones(x.shape, dtype=bool)
    indices = lens.indices_at(wavelength_nm)
    stop_idx = lens.stop_index
    end = len(lens.surfaces) if end_surface is None else end_surface

    history: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = (
        [(x.copy(), y.copy(), z.copy())] if record_history else None
    )

    for i in range(start_surface, end):
        surf = lens.surfaces[i]
        hx, hy, hz, nx, ny, nz, valid = _intersect_surface(x, y, z, vx, vy, vz, surf, valid)

        if clip_apertures:
            if i == stop_idx:
                r_stop = surf.semi_diameter if stop_radius is None else float(stop_radius)
                if apply_blades:
                    valid &= aperture_mask(
                        hx, hy, r_stop, lens.aperture_blades, lens.blade_curvature
                    )
                else:
                    valid &= (hx * hx + hy * hy) <= (r_stop * r_stop)
            else:
                r_lim = surf.semi_diameter
                valid &= (hx * hx + hy * hy) <= (r_lim * r_lim)

        vx, vy, vz, valid = _refract_snell(
            vx, vy, vz, nx, ny, nz, float(indices[i]), float(indices[i + 1]), valid
        )
        x, y, z = hx, hy, hz
        if history is not None:
            history.append((x.copy(), y.copy(), z.copy()))

    return TraceResult(x=x, y=y, z=z, dx=vx, dy=vy, dz=vz, valid=valid, history=history)


def compute_stop_radius(
    lens: Lens,
    f_number: float,
    wavelength_nm: float = LAMBDA_D,
    paraxial: ParaxialSummary | None = None,
) -> float:
    """Size the stop radius so the on-axis marginal ray from infinity matches EFL/(2*N)."""
    parax = paraxial if paraxial is not None else paraxial_analysis(lens, wavelength_nm)
    r_ep_target = abs(parax.efl) / (2.0 * f_number)

    if lens.stop_index == 0:
        return r_ep_target

    # Launch a parallel on-axis marginal ray at height r_ep_target up to the stop surface
    z_start = -max(1.0, abs(parax.efl) * 0.1)
    res = trace_rays(
        lens,
        ox=np.array([r_ep_target]),
        oy=np.array([0.0]),
        oz=np.array([z_start]),
        dx=np.array([0.0]),
        dy=np.array([0.0]),
        dz=np.array([1.0]),
        wavelength_nm=wavelength_nm,
        clip_apertures=False,
        end_surface=lens.stop_index + 1,
    )
    if res.valid[0] and abs(res.x[0]) > 1e-9:
        return float(abs(res.x[0]))

    # Fallback to paraxial scaling if an extreme front surface misses at full r_ep_target
    return float(r_ep_target * parax.pupil_magnification)


def trace_marginal_ray(
    lens: Lens,
    z_obj: float,
    stop_radius: float,
    wavelength_nm: float = LAMBDA_D,
    paraxial: ParaxialSummary | None = None,
) -> TraceResult:
    """Find and trace the on-axis real marginal ray from (0, 0, z_obj) hitting x=stop_radius at stop."""
    parax = paraxial if paraxial is not None else paraxial_analysis(lens, wavelength_nm)
    r_ep_guess = stop_radius / max(parax.pupil_magnification, 1e-6)
    dz_ep = parax.z_entrance_pupil - z_obj
    if dz_ep <= 1e-6:
        dz_ep = -z_obj

    def stop_err(r_aim: float) -> float | None:
        vx = r_aim
        vz = dz_ep
        res = trace_rays(
            lens,
            ox=np.array([0.0]),
            oy=np.array([0.0]),
            oz=np.array([z_obj]),
            dx=np.array([vx]),
            dy=np.array([0.0]),
            dz=np.array([vz]),
            wavelength_nm=wavelength_nm,
            clip_apertures=False,
            end_surface=lens.stop_index + 1,
        )
        if not res.valid[0]:
            return None
        return float(res.x[0] - stop_radius)

    # Secant method to hit x_stop == stop_radius
    r0 = r_ep_guess
    r1 = r_ep_guess * 0.99
    e0 = stop_err(r0)
    e1 = stop_err(r1)
    best_r = r0
    if e0 is not None and e1 is not None:
        for _ in range(12):
            if abs(e0) < 1e-10:
                best_r = r0
                break
            denom = e0 - e1
            if abs(denom) < 1e-15:
                break
            r_next = r0 - e0 * (r0 - r1) / denom
            e_next = stop_err(r_next)
            if e_next is None:
                break
            r1, e1 = r0, e0
            r0, e0 = r_next, e_next
            best_r = r0

    return trace_rays(
        lens,
        ox=np.array([0.0]),
        oy=np.array([0.0]),
        oz=np.array([z_obj]),
        dx=np.array([best_r]),
        dy=np.array([0.0]),
        dz=np.array([dz_ep]),
        wavelength_nm=wavelength_nm,
        clip_apertures=False,
    )


def find_chief_ray(
    lens: Lens,
    z_obj: float,
    x_obj: float,
    wavelength_nm: float = LAMBDA_D,
    paraxial: ParaxialSummary | None = None,
) -> tuple[float, TraceResult]:
    """Find the entrance-pupil aim x_ep so the ray from (x_obj, 0, z_obj) passes through (0, 0) at stop.

    Returns (x_ep_aim, full_trace_result).
    """
    parax = paraxial if paraxial is not None else paraxial_analysis(lens, wavelength_nm)
    z_ep = parax.z_entrance_pupil
    dz_ep = z_ep - z_obj

    def stop_x(x_aim: float) -> float | None:
        res = trace_rays(
            lens,
            ox=np.array([x_obj]),
            oy=np.array([0.0]),
            oz=np.array([z_obj]),
            dx=np.array([x_aim - x_obj]),
            dy=np.array([0.0]),
            dz=np.array([dz_ep]),
            wavelength_nm=wavelength_nm,
            clip_apertures=False,
            end_surface=lens.stop_index + 1,
        )
        if not res.valid[0]:
            return None
        return float(res.x[0])

    if abs(x_obj) < 1e-12:
        res = trace_rays(
            lens,
            ox=np.array([0.0]),
            oy=np.array([0.0]),
            oz=np.array([z_obj]),
            dx=np.array([0.0]),
            dy=np.array([0.0]),
            dz=np.array([1.0]),
            wavelength_nm=wavelength_nm,
            clip_apertures=False,
        )
        return 0.0, res

    a0 = 0.0
    a1 = 0.05 * max(1.0, abs(parax.efl) * 0.05)
    e0 = stop_x(a0)
    e1 = stop_x(a1)
    best_a = a0
    if e0 is not None and e1 is not None:
        for _ in range(12):
            if abs(e0) < 1e-10:
                best_a = a0
                break
            denom = e0 - e1
            if abs(denom) < 1e-15:
                break
            a_next = a0 - e0 * (a0 - a1) / denom
            e_next = stop_x(a_next)
            if e_next is None:
                # Damped step fallback
                a_next = 0.5 * (a0 + a_next)
                e_next = stop_x(a_next)
                if e_next is None:
                    break
            a1, e1 = a0, e0
            a0, e0 = a_next, e_next
            best_a = a0

    full = trace_rays(
        lens,
        ox=np.array([x_obj]),
        oy=np.array([0.0]),
        oz=np.array([z_obj]),
        dx=np.array([best_a - x_obj]),
        dy=np.array([0.0]),
        dz=np.array([dz_ep]),
        wavelength_nm=wavelength_nm,
        clip_apertures=False,
    )
    return best_a, full
