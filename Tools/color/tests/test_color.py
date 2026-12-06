"""Tests for Tools/color: Oklab P3 math, CIEDE2000, ColorProfile, fitted JSONs, and report PNGs."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import pytest

from color.fit import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, load_scenes
from color.oklab import (
    LMS_TO_P3,
    P3_LUMA,
    P3_TO_LMS,
    ciede2000,
    oklab_to_p3,
    p3_to_oklab,
)
from color.profile import (
    ColorProfile,
    ToneCurve,
    apply_profile,
    eval_tone_curve,
    fritsch_carlson_tangents,
)
from color.report import render_scene_contact_sheet

RESOURCES_COLOR = DEFAULT_OUT_DIR


def test_ciede2000_sharma_2005_reference_pairs() -> None:
    """Verify CIEDE2000 against Sharma, Wu & Dalal (2005) Table 1 pairs."""
    pairs = [
        ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
        ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
        ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
        ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
        ((50.0, -1.1848, -84.8006), (50.0, 0.0, -82.7485), 1.0000),
        ((50.0, -0.9009, -85.5211), (50.0, 0.0, -82.7485), 1.0000),
        ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
        ((50.0, -1.0, 2.0), (50.0, 0.0, 0.0), 2.3669),
        ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0009), 7.1792),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ]
    for lab1, lab2, expected in pairs:
        got = float(ciede2000(np.array(lab1), np.array(lab2)))
        assert abs(got - expected) < 5e-4, f"Expected {expected}, got {got} for {lab1} vs {lab2}"


def test_oklab_p3_matrix_properties_and_roundtrip() -> None:
    np.testing.assert_allclose(P3_TO_LMS.sum(axis=1), np.ones(3), atol=1e-10)
    np.testing.assert_allclose(LMS_TO_P3.sum(axis=1), np.ones(3), atol=1e-10)
    np.testing.assert_allclose(P3_TO_LMS @ LMS_TO_P3, np.eye(3), atol=1e-12)
    assert np.all(P3_TO_LMS > 0.0)
    np.testing.assert_allclose(P3_LUMA.sum(), 1.0, atol=1e-12)

    rng = np.random.default_rng(42)
    rgb = rng.uniform(0.0, 1.0, size=(500, 3))
    lab = p3_to_oklab(rgb)
    rgb_rt = oklab_to_p3(lab)
    np.testing.assert_allclose(rgb_rt, rgb, atol=1e-6)

    # Neutrals stay neutral in Oklab
    greys = np.repeat(np.linspace(0.0, 1.0, 50)[:, None], 3, axis=1)
    grey_lab = p3_to_oklab(greys)
    assert np.max(np.hypot(grey_lab[:, 1], grey_lab[:, 2])) < 1e-7


def test_fritsch_carlson_monotonicity_and_clamping() -> None:
    log2_x = np.array([-8.0, -4.0, -1.0, 0.0, 2.0, 4.0])
    y = np.array([0.0, 0.05, 0.35, 0.65, 0.92, 1.0])
    m = fritsch_carlson_tangents(log2_x, y)

    # Exact interpolation at knots
    np.testing.assert_allclose(eval_tone_curve(2.0**log2_x, log2_x, y, m), y, atol=1e-12)
    # x <= 0 -> 0
    np.testing.assert_allclose(eval_tone_curve(np.array([-5.0, -1e-6, 0.0]), log2_x, y, m), 0.0)
    # End clamping
    assert eval_tone_curve(2.0**-20.0, log2_x, y, m) == pytest.approx(y[0])
    assert eval_tone_curve(2.0**12.0, log2_x, y, m) == pytest.approx(y[-1])
    # Strictly non-decreasing on dense sweep
    xs = np.concatenate([[0.0], np.geomspace(2.0**-14.0, 2.0**8.0, 2000)])
    ys = eval_tone_curve(xs, log2_x, y, m)
    assert np.all(np.diff(ys) >= -1e-12)


def test_generated_profiles_exist_and_satisfy_contract() -> None:
    std = ColorProfile.load(RESOURCES_COLOR / "leica-standard.json")
    mono = ColorProfile.load(RESOURCES_COLOR / "leica-mono.json")
    native = ColorProfile.load(RESOURCES_COLOR / "native.json")

    assert std.version == 1 and std.id == "leica-standard" and std.kind == "fitted"
    assert std.tone is not None and std.chroma is not None and std.fit is not None
    assert std.tone.mode in ("perChannel", "luminance")
    assert 12 <= len(std.tone.log2_x) <= 16
    assert std.chroma.hue_nodes == 12
    assert len(std.chroma.gain) == 3 and all(len(row) == 12 for row in std.chroma.gain)
    assert len(std.chroma.hue_shift_deg) == 3 and all(len(row) == 12 for row in std.chroma.hue_shift_deg)
    # Must beat native baseline on held-out scenes
    assert std.fit.loo_delta_e2000.median < std.fit.native_baseline_delta_e2000.median

    assert mono.version == 1 and mono.id == "leica-mono" and mono.kind == "parametric"
    assert mono.mono is not None and mono.tone is not None and mono.chroma is None
    assert sum(mono.mono.weights) == pytest.approx(1.0, abs=1e-6)

    native_raw = json.loads((RESOURCES_COLOR / "native.json").read_text(encoding="utf-8"))
    assert native.kind == "native"
    assert set(native_raw.keys()) <= {"version", "id", "name", "kind"}

    # Neutrals stay neutral across [0, 10]
    vals = np.concatenate([[0.0], np.geomspace(1e-4, 10.0, 200)])
    greys = np.repeat(vals[:, None], 3, axis=1)
    for prof in (std, mono, native):
        for rendered in (False, True):
            out = apply_profile(greys, prof, rendered_input=rendered)
            max_spread = np.max(np.max(out, axis=-1) - np.min(out, axis=-1))
            assert max_spread < 1e-6, f"{prof.id} (rendered={rendered}) drifted neutrals by {max_spread}"

    # Monotonic tone on neutrals
    for prof in (std, mono):
        out = apply_profile(greys, prof, rendered_input=False)
        assert np.all(np.diff(out[:, 0]) >= -1e-9)

    # Output in [0, 1] for non-native profiles with rendered_input=False;
    # non-negative finite (unclamped above 1) for rendered_input=True.
    rng = np.random.default_rng(7)
    wild = np.vstack([
        rng.uniform(-0.2, 5.0, size=(300, 3)),
        np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]]),
    ])
    for prof in (std, mono):
        out_raw = apply_profile(wild, prof, rendered_input=False)
        assert np.all(np.isfinite(out_raw))
        assert np.min(out_raw) >= 0.0 and np.max(out_raw) <= 1.0

        out_rend = apply_profile(wild, prof, rendered_input=True)
        assert np.all(np.isfinite(out_rend))
        assert np.min(out_rend) >= 0.0
        assert np.max(out_rend) > 1.0

    # Identity for native (preserving HDR and negatives)
    for rendered in (False, True):
        np.testing.assert_array_equal(apply_profile(wild, native, rendered_input=rendered), wild)

    # Mono output is always grey
    for rendered in (False, True):
        out_m = apply_profile(wild, mono, rendered_input=rendered)
        np.testing.assert_allclose(out_m[:, 0], out_m[:, 1], atol=1e-7)
        np.testing.assert_allclose(out_m[:, 1], out_m[:, 2], atol=1e-7)

    # renderedInput=True skips tone curve on neutrals (including HDR > 1) and preserves ratios above 1
    hdr_greys = np.repeat(np.array([0.0, 0.18, 0.5, 1.0, 1.15, 1.6, 4.0])[:, None], 3, axis=1)
    for prof in (std, mono, native):
        np.testing.assert_allclose(apply_profile(hdr_greys, prof, rendered_input=True), hdr_greys, atol=1e-6)
    base_hdr = np.array([[1.2, 0.7, 0.3], [0.2, 1.5, 0.9]])
    np.testing.assert_allclose(
        apply_profile(2.0 * base_hdr, std, rendered_input=True),
        2.0 * apply_profile(base_hdr, std, rendered_input=True),
        atol=1e-6,
    )


def test_luminance_tone_mode_preserves_neutrals_and_bounds() -> None:
    std = ColorProfile.load(RESOURCES_COLOR / "leica-standard.json")
    assert std.tone is not None
    lum_prof = ColorProfile(
        version=1,
        id="lum-test",
        name="Lum Test",
        kind="fitted",
        exposure=std.exposure,
        tone=ToneCurve(mode="luminance", log2_x=std.tone.log2_x, y=std.tone.y),
        chroma=std.chroma,
    )
    greys = np.repeat(np.linspace(0.0, 5.0, 50)[:, None], 3, axis=1)
    out_g = apply_profile(greys, lum_prof, rendered_input=False)
    assert np.max(np.max(out_g, axis=-1) - np.min(out_g, axis=-1)) < 1e-6
    assert np.all(np.diff(out_g[:, 0]) >= -1e-9)

    colors = np.array([[0.8, 0.1, 0.05], [0.05, 0.2, 3.0], [-0.1, 0.5, 0.2]])
    out_c = apply_profile(colors, lum_prof, rendered_input=False)
    assert np.min(out_c) >= 0.0 and np.max(out_c) <= 1.0


def test_report_writes_valid_png(tmp_path: Path) -> None:
    scenes = load_scenes(DEFAULT_DATA_DIR)
    profile = ColorProfile.load(RESOURCES_COLOR / "leica-standard.json")
    out_png = render_scene_contact_sheet(scenes[0], profile, tmp_path / "sheet.png")
    data = out_png.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    width, height = struct.unpack(">II", data[16:24])
    assert width == 3 * scenes[0].width + 4 * 8
    assert height == scenes[0].height + 44 + 8
