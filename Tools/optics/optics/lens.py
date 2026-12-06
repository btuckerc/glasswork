"""Lens prescription loader, scaling, surface sag, and Cauchy glass dispersion."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Fraunhofer spectral lines (nm)
LAMBDA_D: float = 587.56
LAMBDA_F: float = 486.13
LAMBDA_C: float = 656.27
LAMBDA_G: float = 435.83

# Full-frame 36 x 24 mm sensor half-diagonal (mm)
HALF_DIAGONAL_MM: float = 21.6333

# Standard f-stop ladder for PSF banks
STANDARD_STOPS: tuple[float, ...] = (1.4, 2.0, 2.8, 4.0, 5.6)

_U_C: float = 1.0 / (LAMBDA_C * LAMBDA_C)
_U_D: float = 1.0 / (LAMBDA_D * LAMBDA_D)
_U_F: float = 1.0 / (LAMBDA_F * LAMBDA_F)
_U_G: float = 1.0 / (LAMBDA_G * LAMBDA_G)
_INV_F2_MINUS_C2: float = _U_F - _U_C

# Design matrix for 4-point least-squares 3-term Cauchy fit at (C, d, F, g)
_CAUCHY3_VANDER_4 = np.array(
    [
        [1.0, _U_C, _U_C * _U_C],
        [1.0, _U_D, _U_D * _U_D],
        [1.0, _U_F, _U_F * _U_F],
        [1.0, _U_G, _U_G * _U_G],
    ],
    dtype=np.float64,
)


def schott_normal_pgf(vd: float) -> float:
    """Schott 'normal line' estimate of relative partial dispersion P_{g,F} = (n_g - n_F)/(n_F - n_C)."""
    return 0.6438 - 0.001682 * float(vd)


def cauchy_coefficients(nd: float, vd: float) -> tuple[float, float]:
    """Return two-term Cauchy (A, B) for n(λ) = A + B/λ² (λ in nm).

    Passes through nd at λd = 587.56 nm with n(λF) - n(λC) = (nd - 1) / vd.
    Air or non-dispersive media (vd <= 0 or nd == 1) return (nd, 0.0).
    """
    if vd <= 0.0 or abs(nd - 1.0) < 1e-12:
        return (float(nd), 0.0)
    b = ((nd - 1.0) / vd) / _INV_F2_MINUS_C2
    a = nd - b * _U_D
    return (float(a), float(b))


def cauchy3_coefficients(
    nd: float,
    vd: float,
    *,
    n_f: float | None = None,
    n_c: float | None = None,
    n_g: float | None = None,
    p_gf: float | None = None,
) -> tuple[float, float, float]:
    """Return three-term Cauchy (A, B, C) for n(λ) = A + B/λ² + C/λ⁴ (λ in nm).

    Fitting strategy:
    - Air / non-dispersive media (no explicit line overrides and vd <= 0 or nd == 1)
      return (nd, 0.0, 0.0).
    - Default (nd, vd, optional PgF): exact 3-equation solution matching
      n(λd) = nd, n(λF) - n(λC) = (nd - 1) / vd, and
      (n(λg) - n(λF)) / (n(λF) - n(λC)) = PgF, where PgF defaults to the Schott
      normal line 0.6438 - 0.001682 * vd. This preserves exact paraxial power at
      λd and exact Abbe number while reproducing realistic secondary spectrum.
    - Explicit n_g only (with nd, vd): exact 3-equation solution matching
      n(λd) = nd, n(λF) - n(λC) = (nd - 1) / vd, and n(λg) = n_g.
    - Explicit n_f and/or n_c overrides (with optional n_g or PgF): missing F or C
      is filled from (nd - 1)/vd when vd > 0, missing g is filled from PgF (override
      or Schott normal line), and (A, B, C) are solved by least squares across the
      four Fraunhofer lines (C, d, F, g).
    """
    nd_f = float(nd)
    vd_f = float(vd)

    if n_f is None and n_c is None and n_g is None:
        if vd_f <= 0.0 or abs(nd_f - 1.0) < 1e-12:
            return (nd_f, 0.0, 0.0)
        d_fc = (nd_f - 1.0) / vd_f
        pgf = float(p_gf) if p_gf is not None else schott_normal_pgf(vd_f)
        c = (d_fc / (_U_G - _U_C)) * (pgf / (_U_G - _U_F) - 1.0 / (_U_F - _U_C))
        b = d_fc / (_U_F - _U_C) - c * (_U_F + _U_C)
        a = nd_f - b * _U_D - c * (_U_D * _U_D)
        return (float(a), float(b), float(c))

    if n_f is None and n_c is None and n_g is not None:
        ng_f = float(n_g)
        if vd_f <= 0.0:
            b = (ng_f - nd_f) / (_U_G - _U_D)
            a = nd_f - b * _U_D
            return (float(a), float(b), 0.0)
        d_fc = (nd_f - 1.0) / vd_f
        m = np.array(
            [
                [_U_F - _U_C, _U_F * _U_F - _U_C * _U_C],
                [_U_G - _U_D, _U_G * _U_G - _U_D * _U_D],
            ],
            dtype=np.float64,
        )
        b_val, c_val = np.linalg.solve(m, np.array([d_fc, ng_f - nd_f], dtype=np.float64))
        a_val = nd_f - b_val * _U_D - c_val * (_U_D * _U_D)
        return (float(a_val), float(b_val), float(c_val))

    # At least one of n_f or n_c is explicitly provided
    if n_f is not None and n_c is not None:
        nf_val = float(n_f)
        nc_val = float(n_c)
    elif n_f is not None:
        nf_val = float(n_f)
        if vd_f > 0.0:
            nc_val = nf_val - (nd_f - 1.0) / vd_f
        elif n_g is not None:
            pts_u = np.array([_U_D, _U_F, _U_G], dtype=np.float64)
            vander = np.column_stack([np.ones(3), pts_u, pts_u * pts_u])
            a_val, b_val, c_val = np.linalg.solve(
                vander, np.array([nd_f, nf_val, float(n_g)], dtype=np.float64)
            )
            return (float(a_val), float(b_val), float(c_val))
        else:
            b = (nf_val - nd_f) / (_U_F - _U_D)
            return (float(nd_f - b * _U_D), float(b), 0.0)
    else:
        assert n_c is not None
        nc_val = float(n_c)
        if vd_f > 0.0:
            nf_val = nc_val + (nd_f - 1.0) / vd_f
        elif n_g is not None:
            pts_u = np.array([_U_C, _U_D, _U_G], dtype=np.float64)
            vander = np.column_stack([np.ones(3), pts_u, pts_u * pts_u])
            a_val, b_val, c_val = np.linalg.solve(
                vander, np.array([nc_val, nd_f, float(n_g)], dtype=np.float64)
            )
            return (float(a_val), float(b_val), float(c_val))
        else:
            b = (nd_f - nc_val) / (_U_D - _U_C)
            return (float(nd_f - b * _U_D), float(b), 0.0)

    d_fc = nf_val - nc_val
    if n_g is not None:
        ng_val = float(n_g)
    else:
        if abs(d_fc) < 1e-12:
            return (nd_f, 0.0, 0.0)
        vd_eff = vd_f if vd_f > 0.0 else (nd_f - 1.0) / d_fc
        pgf = float(p_gf) if p_gf is not None else schott_normal_pgf(vd_eff)
        ng_val = nf_val + pgf * d_fc

    y = np.array([nc_val, nd_f, nf_val, ng_val], dtype=np.float64)
    a_val, b_val, c_val = np.linalg.lstsq(_CAUCHY3_VANDER_4, y, rcond=None)[0]
    return (float(a_val), float(b_val), float(c_val))


@dataclass(frozen=True)
class Surface:
    """One optical surface along the +z axis (all dimensions already scaled in mm)."""

    radius: float
    curvature: float
    thickness: float
    nd: float
    vd: float
    semi_diameter: float
    is_stop: bool
    conic: float
    aspheric: tuple[float, ...]
    z_vertex: float
    cauchy_a: float
    cauchy_b: float
    cauchy_c: float = 0.0

    @property
    def is_flat(self) -> bool:
        return self.curvature == 0.0 and not self.has_aspheric

    @property
    def has_aspheric(self) -> bool:
        return any(a != 0.0 for a in self.aspheric)

    @property
    def is_asphere(self) -> bool:
        return self.conic != 0.0 or self.has_aspheric

    def refractive_index(self, wavelength_nm: float) -> float:
        """Refractive index after this surface at wavelength_nm."""
        if self.cauchy_b == 0.0 and self.cauchy_c == 0.0:
            return self.cauchy_a
        inv_l2 = 1.0 / (wavelength_nm * wavelength_nm)
        return self.cauchy_a + inv_l2 * (self.cauchy_b + inv_l2 * self.cauchy_c)

    def sag(self, r: np.ndarray | float) -> np.ndarray:
        """Evaluate surface sag z_local(r) for radial coordinate r (mm)."""
        r_arr = np.asarray(r, dtype=np.float64)
        u = r_arr * r_arr
        c = self.curvature
        if c == 0.0:
            z = np.zeros_like(u)
        else:
            q = 1.0 + self.conic
            rad = 1.0 - q * c * c * u
            z = np.where(rad >= 0.0, (c * u) / (1.0 + np.sqrt(np.maximum(rad, 0.0))), np.nan)
        if self.has_aspheric:
            u_pow = u * u  # r^4
            for coeff in self.aspheric:
                if coeff != 0.0:
                    z = z + coeff * u_pow
                u_pow = u_pow * u
        return z


@dataclass(frozen=True)
class Lens:
    """Scaled optical lens prescription ready for ray tracing."""

    id: str
    name: str
    source: str
    confidence: str
    patent_focal_length: float
    target_focal_length: float
    f_number: float
    aperture_blades: int
    blade_curvature: float
    surfaces: tuple[Surface, ...]
    stop_index: int
    image_distance: float
    notes: str = ""

    @property
    def scale(self) -> float:
        return self.target_focal_length / self.patent_focal_length

    @property
    def last_vertex_z(self) -> float:
        return self.surfaces[-1].z_vertex

    def indices_at(self, wavelength_nm: float) -> np.ndarray:
        """Return array of refractive indices [n_0=1.0, n_1, ..., n_M] at wavelength_nm."""
        n = np.empty(len(self.surfaces) + 1, dtype=np.float64)
        n[0] = 1.0
        for i, s in enumerate(self.surfaces):
            n[i + 1] = s.refractive_index(wavelength_nm)
        return n

    def stops_for_bank(self, standard_stops: Sequence[float] = STANDARD_STOPS) -> list[float]:
        """Standard stops >= f_number, prepending f_number if not already present."""
        stops = [float(s) for s in standard_stops if s >= self.f_number - 1e-6]
        if not any(abs(s - self.f_number) < 1e-6 for s in stops):
            stops.insert(0, float(self.f_number))
        return stops

    def blades_active_at(self, f_number: float) -> bool:
        """True when iris blades shape the stop; False wide open (f_number <= lens.f_number)."""
        return self.aperture_blades >= 3 and float(f_number) > self.f_number + 1e-6

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Lens:
        patent_fl = float(data["patentFocalLength"])
        target_fl = float(data["targetFocalLength"])
        if patent_fl <= 0.0 or target_fl <= 0.0:
            raise ValueError(
                f"Focal lengths must be positive (got patent={patent_fl}, target={target_fl})"
            )
        scale = target_fl / patent_fl

        raw_surfaces = data.get("surfaces")
        if not raw_surfaces:
            raise ValueError(f"Lens {data.get('id', '?')!r} has no surfaces")

        surfaces: list[Surface] = []
        stop_index: int | None = None
        z_cursor = 0.0

        for idx, rs in enumerate(raw_surfaces):
            raw_r = rs.get("radius", 0.0)
            if raw_r is None or raw_r == 0.0 or (isinstance(raw_r, float) and not math.isfinite(raw_r)):
                radius = 0.0
                curvature = 0.0
            else:
                radius = float(raw_r) * scale
                curvature = 1.0 / radius if radius != 0.0 else 0.0

            thickness = float(rs.get("thickness", 0.0)) * scale
            nd = float(rs.get("nd", 1.0))
            if nd <= 0.0:
                nd = 1.0
            vd = float(rs.get("vd", 0.0))
            semi_d = float(rs["semiDiameter"]) * scale
            is_stop = bool(rs.get("stop", False))
            if is_stop:
                if stop_index is not None:
                    raise ValueError(f"Lens {data.get('id', '?')!r} marks multiple stop surfaces")
                stop_index = idx

            conic = float(rs.get("conic", 0.0))
            raw_asph = rs.get("aspheric") or []
            # A_{2j+4} has units L^{1 - (2j+4)} = L^{-(3 + 2j)}
            scaled_asph = tuple(
                float(coeff) * (scale ** (-(3 + 2 * j)))
                for j, coeff in enumerate(raw_asph)
            )

            opt_nf = float(rs["nF"]) if rs.get("nF") is not None else None
            opt_nc = float(rs["nC"]) if rs.get("nC") is not None else None
            opt_ng = float(rs["ng"]) if rs.get("ng") is not None else None
            opt_pgf = float(rs["PgF"]) if rs.get("PgF") is not None else None
            a_coeff, b_coeff, c_coeff = cauchy3_coefficients(
                nd, vd, n_f=opt_nf, n_c=opt_nc, n_g=opt_ng, p_gf=opt_pgf
            )
            surfaces.append(
                Surface(
                    radius=radius,
                    curvature=curvature,
                    thickness=thickness,
                    nd=nd,
                    vd=vd,
                    semi_diameter=semi_d,
                    is_stop=is_stop,
                    conic=conic,
                    aspheric=scaled_asph,
                    z_vertex=z_cursor,
                    cauchy_a=a_coeff,
                    cauchy_b=b_coeff,
                    cauchy_c=c_coeff,
                )
            )
            z_cursor += thickness

        if stop_index is None:
            raise ValueError(f"Lens {data.get('id', '?')!r} has no surface marked stop=true")

        raw_img_dist = data.get("imageDistance")
        if raw_img_dist is not None and float(raw_img_dist) > 0.0:
            image_distance = float(raw_img_dist) * scale
        else:
            image_distance = surfaces[-1].thickness

        return cls(
            id=str(data["id"]),
            name=str(data.get("name", data["id"])),
            source=str(data.get("source", "")),
            confidence=str(data.get("confidence", "")),
            patent_focal_length=patent_fl,
            target_focal_length=target_fl,
            f_number=float(data["fNumber"]),
            aperture_blades=int(data.get("apertureBlades", 0)),
            blade_curvature=float(np.clip(float(data.get("bladeCurvature", 1.0)), 0.0, 1.0)),
            surfaces=tuple(surfaces),
            stop_index=stop_index,
            image_distance=image_distance,
            notes=str(data.get("notes", "")),
        )

    @classmethod
    def load(cls, path: str | Path) -> Lens:
        with Path(path).open("r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
