"""ColorProfile v1 schema, Fritsch-Carlson monotone cubic tone curve, and reference evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .oklab import P3_LUMA, oklab_to_p3, p3_to_oklab

RENDERED_INPUT_CHROMA_STRENGTH: float = 0.6
NEUTRAL_CHROMA_EPS: float = 1e-6
NATIVE_BASELINE_KNEE: float = 0.85


@dataclass(frozen=True)
class ToneCurve:
    mode: str  # "perChannel" | "luminance"
    log2_x: tuple[float, ...]
    y: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "log2X": [round(float(v), 6) for v in self.log2_x],
            "y": [round(float(v), 6) for v in self.y],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToneCurve:
        return cls(
            mode=str(data["mode"]),
            log2_x=tuple(float(v) for v in data["log2X"]),
            y=tuple(float(v) for v in data["y"]),
        )


@dataclass(frozen=True)
class ChromaMap:
    hue_nodes: int
    lightness_bands: tuple[float, ...]
    gain: tuple[tuple[float, ...], ...]
    hue_shift_deg: tuple[tuple[float, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hueNodes": int(self.hue_nodes),
            "lightnessBands": [round(float(v), 6) for v in self.lightness_bands],
            "gain": [[round(float(v), 5) for v in row] for row in self.gain],
            "hueShiftDeg": [[round(float(v), 4) for v in row] for row in self.hue_shift_deg],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChromaMap:
        return cls(
            hue_nodes=int(data["hueNodes"]),
            lightness_bands=tuple(float(v) for v in data["lightnessBands"]),
            gain=tuple(tuple(float(v) for v in row) for row in data["gain"]),
            hue_shift_deg=tuple(tuple(float(v) for v in row) for row in data["hueShiftDeg"]),
        )


@dataclass(frozen=True)
class MonoMix:
    weights: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {"weights": [round(float(v), 6) for v in self.weights]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MonoMix:
        w = data["weights"]
        if len(w) != 3:
            raise ValueError(f"Expected 3 mono weights, got {len(w)}")
        return cls(weights=(float(w[0]), float(w[1]), float(w[2])))


@dataclass(frozen=True)
class DeltaEStats:
    median: float
    p95: float

    def to_dict(self) -> dict[str, float]:
        return {
            "median": round(float(self.median), 3),
            "p95": round(float(self.p95), 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeltaEStats:
        return cls(median=float(data["median"]), p95=float(data["p95"]))


@dataclass(frozen=True)
class FitMetadata:
    scenes: tuple[str, ...]
    loo_delta_e2000: DeltaEStats
    native_baseline_delta_e2000: DeltaEStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenes": list(self.scenes),
            "looDeltaE2000": self.loo_delta_e2000.to_dict(),
            "nativeBaselineDeltaE2000": self.native_baseline_delta_e2000.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FitMetadata:
        return cls(
            scenes=tuple(str(s) for s in data["scenes"]),
            loo_delta_e2000=DeltaEStats.from_dict(data["looDeltaE2000"]),
            native_baseline_delta_e2000=DeltaEStats.from_dict(data["nativeBaselineDeltaE2000"]),
        )


@dataclass(frozen=True)
class ColorProfile:
    version: int
    id: str
    name: str
    kind: str  # "fitted" | "parametric" | "native"
    exposure: float = 1.0
    tone: ToneCurve | None = None
    chroma: ChromaMap | None = None
    mono: MonoMix | None = None
    fit: FitMetadata | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "native":
            return {
                "version": int(self.version),
                "id": self.id,
                "name": self.name,
                "kind": "native",
            }
        out: dict[str, Any] = {
            "version": int(self.version),
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "exposure": round(float(self.exposure), 6),
            "tone": self.tone.to_dict() if self.tone is not None else None,
            "chroma": self.chroma.to_dict() if self.chroma is not None else None,
            "mono": self.mono.to_dict() if self.mono is not None else None,
            "fit": self.fit.to_dict() if self.fit is not None else None,
        }
        if self.source is not None:
            out["source"] = self.source
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColorProfile:
        version = int(data.get("version", 1))
        if version != 1:
            raise ValueError(f"Unsupported ColorProfile version {version}; expected 1")
        kind = str(data["kind"])
        if kind not in ("fitted", "parametric", "native"):
            raise ValueError(f"Unsupported ColorProfile kind {kind!r}")
        return cls(
            version=version,
            id=str(data.get("id", kind)),
            name=str(data.get("name", kind.capitalize())),
            kind=kind,
            exposure=float(data.get("exposure", 1.0)),
            tone=ToneCurve.from_dict(data["tone"]) if data.get("tone") is not None else None,
            chroma=ChromaMap.from_dict(data["chroma"]) if data.get("chroma") is not None else None,
            mono=MonoMix.from_dict(data["mono"]) if data.get("mono") is not None else None,
            fit=FitMetadata.from_dict(data["fit"]) if data.get("fit") is not None else None,
            source=str(data["source"]) if data.get("source") is not None else None,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> ColorProfile:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fritsch_carlson_tangents(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Fritsch-Carlson (1980) monotone cubic Hermite tangents."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 2 or len(y) != n:
        raise ValueError("Need at least 2 matching (x, y) knots for Fritsch-Carlson spline")
    h = np.diff(x)
    if np.any(h <= 0.0):
        raise ValueError("Spline x knots must be strictly increasing")
    d = np.diff(y) / h
    m = np.zeros(n, dtype=np.float64)
    m[0] = d[0]
    m[-1] = d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0.0:
            m[i] = 0.5 * (d[i - 1] + d[i])
        else:
            m[i] = 0.0
    for i in range(n - 1):
        if d[i] == 0.0:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            alpha = m[i] / d[i]
            beta = m[i + 1] / d[i]
            s = alpha * alpha + beta * beta
            if s > 9.0:
                tau = 3.0 / np.sqrt(s)
                m[i] = tau * alpha * d[i]
                m[i + 1] = tau * beta * d[i]
    return m


def eval_tone_curve(
    x_linear: np.ndarray | float,
    log2_x: np.ndarray,
    y: np.ndarray,
    tangents: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate monotone cubic tone curve over log2(x); x <= 0 -> 0, clamped at ends."""
    log2_x = np.asarray(log2_x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = fritsch_carlson_tangents(log2_x, y) if tangents is None else np.asarray(tangents, dtype=np.float64)

    arr = np.asarray(x_linear, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    pos = arr > 0.0
    if not np.any(pos):
        return out

    u = np.log2(arr[pos])
    res = np.empty_like(u)
    lo = u <= log2_x[0]
    hi = u >= log2_x[-1]
    mid = (~lo) & (~hi)
    res[lo] = y[0]
    res[hi] = y[-1]
    if np.any(mid):
        um = u[mid]
        idx = np.clip(np.searchsorted(log2_x, um, side="right") - 1, 0, len(log2_x) - 2)
        h = log2_x[idx + 1] - log2_x[idx]
        t = (um - log2_x[idx]) / h
        t2 = t * t
        t3 = t2 * t
        res[mid] = (
            (2.0 * t3 - 3.0 * t2 + 1.0) * y[idx]
            + (t3 - 2.0 * t2 + t) * h * m[idx]
            + (-2.0 * t3 + 3.0 * t2) * y[idx + 1]
            + (t3 - t2) * h * m[idx + 1]
        )
    out[pos] = res
    return out


def apply_tone_curve(
    rgb: np.ndarray,
    exposure: float,
    tone: ToneCurve,
) -> np.ndarray:
    """Apply exposure + monotone tone curve perChannel or by Display P3 luminance."""
    log2_x = np.asarray(tone.log2_x, dtype=np.float64)
    y = np.asarray(tone.y, dtype=np.float64)
    tangents = fritsch_carlson_tangents(log2_x, y)
    x = np.maximum(np.asarray(rgb, dtype=np.float64) * float(exposure), 0.0)
    if tone.mode == "perChannel":
        return np.clip(eval_tone_curve(x, log2_x, y, tangents), 0.0, 1.0)
    if tone.mode == "luminance":
        lum = x @ P3_LUMA
        t_lum = eval_tone_curve(lum, log2_x, y, tangents)
        scale = np.where(lum > 1e-8, t_lum / np.maximum(lum, 1e-8), 0.0)
        return np.clip(x * scale[..., None], 0.0, 1.0)
    raise ValueError(f"Unsupported tone mode {tone.mode!r}")


def lightness_band_centers(lightness_bands: tuple[float, ...] | list[float]) -> np.ndarray:
    """Compute band centres partitioning [0, 1] at `lightness_bands`."""
    edges = np.array([0.0, *[float(b) for b in lightness_bands], 1.0], dtype=np.float64)
    return 0.5 * (edges[:-1] + edges[1:])


def apply_chroma_map(
    rgb: np.ndarray,
    chroma: ChromaMap,
    strength: float = 1.0,
    clamp_upper: bool = True,
) -> np.ndarray:
    """Apply Oklab hue/chroma map to linear Display P3 RGB.

    When `clamp_upper=True` (after a tone curve), clamps output to `[0, 1]`.
    When `clamp_upper=False` (`rendered_input=True`, HDR inputs), clamps below at `0` only:
    normalises colours with max component > 1 by `max(1, maxComponent)` for the Oklab chroma map
    and rescales so HDR highlight ratios above 1 are preserved.
    """
    arr = np.maximum(np.asarray(rgb, dtype=np.float64), 0.0)
    orig_shape = arr.shape
    flat = arr.reshape(-1, 3)

    if clamp_upper:
        scale = np.ones((flat.shape[0], 1), dtype=np.float64)
        norm = flat
        out = np.clip(flat, 0.0, 1.0)
    else:
        scale = np.maximum(1.0, np.max(flat, axis=-1, keepdims=True))
        norm = np.where(scale > 1.0, flat / scale, flat)
        out = flat.copy()

    lab = p3_to_oklab(norm)
    L = lab[:, 0]
    a = lab[:, 1]
    b = lab[:, 2]
    C = np.hypot(a, b)

    active = C > NEUTRAL_CHROMA_EPS
    if not np.any(active):
        return out.reshape(orig_shape)

    La = L[active]
    aa = a[active]
    ba = b[active]
    Ca = C[active]
    ha = np.arctan2(ba, aa)
    h_deg = np.degrees(ha) % 360.0

    gain_tbl = np.asarray(chroma.gain, dtype=np.float64)
    shift_tbl = np.asarray(chroma.hue_shift_deg, dtype=np.float64)
    n_bands, n_h = gain_tbl.shape

    u = h_deg * (n_h / 360.0)
    j0 = np.floor(u).astype(int) % n_h
    j1 = (j0 + 1) % n_h
    fh = u - np.floor(u)

    g_per_band = (1.0 - fh)[None, :] * gain_tbl[:, j0] + fh[None, :] * gain_tbl[:, j1]
    s_per_band = (1.0 - fh)[None, :] * shift_tbl[:, j0] + fh[None, :] * shift_tbl[:, j1]

    centers = lightness_band_centers(chroma.lightness_bands)
    if n_bands == 1:
        g = g_per_band[0]
        s = s_per_band[0]
    else:
        # Piecewise linear interpolation across band centres, clamped at ends
        idx = np.clip(np.searchsorted(centers, La, side="right") - 1, 0, n_bands - 2)
        c0 = centers[idx]
        c1 = centers[idx + 1]
        t = np.clip((La - c0) / (c1 - c0), 0.0, 1.0)
        arange = np.arange(len(La))
        g = (1.0 - t) * g_per_band[idx, arange] + t * g_per_band[idx + 1, arange]
        s = (1.0 - t) * s_per_band[idx, arange] + t * s_per_band[idx + 1, arange]

    g_eff = 1.0 + float(strength) * (g - 1.0)
    s_eff = np.radians(float(strength) * s)
    Cp = np.maximum(0.0, Ca * g_eff)
    hp = ha + s_eff

    lab_out = np.stack([La, Cp * np.cos(hp), Cp * np.sin(hp)], axis=-1)
    rgb_out = oklab_to_p3(lab_out)
    if clamp_upper:
        out[active] = np.clip(rgb_out, 0.0, 1.0)
    else:
        out[active] = np.maximum(rgb_out, 0.0) * scale[active]
    return out.reshape(orig_shape)


def apply_profile(
    rgb: np.ndarray,
    profile: ColorProfile,
    rendered_input: bool = False,
) -> np.ndarray:
    """Reference implementation matching GlassworkCore.ColorProfile.apply."""
    arr = np.asarray(rgb, dtype=np.float64)
    if profile.kind == "native":
        return arr.copy()

    cur = arr.copy()
    if profile.mono is not None:
        w = np.asarray(profile.mono.weights, dtype=np.float64)
        y_mono = np.maximum(cur @ w, 0.0)
        cur = np.repeat(y_mono[..., None], 3, axis=-1)

    if not rendered_input:
        if profile.tone is not None:
            cur = apply_tone_curve(cur, profile.exposure, profile.tone)
        else:
            cur = np.clip(cur * float(profile.exposure), 0.0, 1.0)
        if profile.chroma is not None:
            cur = apply_chroma_map(cur, profile.chroma, strength=1.0)
        return np.clip(cur, 0.0, 1.0)

    # Already-rendered inputs (HEIC/JPEG): skip tone curve, apply damped chroma (0.6) without upper clamp
    if profile.chroma is not None:
        cur = apply_chroma_map(cur, profile.chroma, strength=RENDERED_INPUT_CHROMA_STRENGTH, clamp_upper=False)
    return np.maximum(cur, 0.0)


def apply_native_baseline(
    rgb: np.ndarray,
    exposure: float = 1.0,
    knee: float = NATIVE_BASELINE_KNEE,
) -> np.ndarray:
    """Plain filmic baseline: Glasswork's SDR soft highlight rolloff above 0.85 luma, no chroma map.

    Matches `DisplayShaders.metal`'s `softRollOffEDR(rgb, headroom: 1.0)`:
    linear below `knee = 0.85` in Display P3 luminance, rational shoulder
    `knee + span * excess / (excess + span)` (`span = 1 - knee = 0.15`) above,
    preserving chromaticity ratios, with optional scalar exposure and no chroma shaping.
    """
    c = np.maximum(np.asarray(rgb, dtype=np.float64) * float(exposure), 0.0)
    lum = c @ P3_LUMA
    span = 1.0 - float(knee)
    excess = np.maximum(lum - knee, 0.0)
    lum_mapped = np.where(lum > knee, knee + span * (excess / (excess + span)), lum)
    scale = np.where(lum > 1e-6, lum_mapped / np.maximum(lum, 1e-6), 0.0)
    return np.clip(c * scale[..., None], 0.0, 1.0)
