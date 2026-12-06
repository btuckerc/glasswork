"""Unit and acceptance tests for the Glasswork optics ray tracer and PSF bank."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import rotate

from optics.build import build_bank, read_psf_bank
from optics.gallery import render_contact_sheet, render_ray_layout
from optics.lens import (
    LAMBDA_C,
    LAMBDA_D,
    LAMBDA_F,
    LAMBDA_G,
    Lens,
    cauchy3_coefficients,
    cauchy_coefficients,
    schott_normal_pgf,
)
from optics.psf import (
    DEFAULT_DEFOCUS_MM,
    DEFAULT_FIELD_HEIGHTS,
    PSF_SIZE,
    WAVELENGTHS_NM,
    compute_stop_bank,
    spectral_p3_weights,
    spectral_xyz_weights,
    xyz_to_white_balanced_p3_matrix,
)
from optics.trace import (
    aperture_mask,
    compute_stop_radius,
    paraxial_analysis,
    trace_rays,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SINGLET_PATH = FIXTURES_DIR / "singlet.json"
TRIPLET_PATH = FIXTURES_DIR / "cooke-triplet.json"
ACHROMAT_PATH = FIXTURES_DIR / "achromat.json"


@pytest.fixture(scope="module")
def singlet() -> Lens:
    return Lens.load(SINGLET_PATH)


@pytest.fixture(scope="module")
def triplet() -> Lens:
    return Lens.load(TRIPLET_PATH)


@pytest.fixture(scope="module")
def achromat() -> Lens:
    return Lens.load(ACHROMAT_PATH)


@pytest.fixture(scope="module")
def triplet_full_bank(triplet: Lens):
    return compute_stop_bank(triplet, triplet.f_number, n_rays=24000)


@pytest.fixture(scope="module")
def triplet_stopped_bank(triplet: Lens):
    stops = triplet.stops_for_bank()
    assert len(stops) >= 2
    return compute_stop_bank(
        triplet,
        stops[1],
        defocus_mm=(-2.4, 0.0, 2.4),
        field_heights=DEFAULT_FIELD_HEIGHTS,
        n_rays=24000,
    )


@pytest.fixture(scope="module")
def singlet_on_axis_bank(singlet: Lens):
    return compute_stop_bank(
        singlet,
        singlet.f_number,
        defocus_mm=(-2.4, 0.0, 2.4),
        field_heights=(0.0,),
        n_rays=24000,
    )


def test_cauchy_dispersion_exact() -> None:
    nd, vd = 1.5168, 64.17
    a, b = cauchy_coefficients(nd, vd)
    n_d = a + b / (LAMBDA_D * LAMBDA_D)
    n_f = a + b / (LAMBDA_F * LAMBDA_F)
    n_c = a + b / (LAMBDA_C * LAMBDA_C)
    assert math.isclose(n_d, nd, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(n_f - n_c, (nd - 1.0) / vd, rel_tol=0.0, abs_tol=1e-12)
    assert cauchy_coefficients(1.0, 0.0) == (1.0, 0.0)


def test_singlet_paraxial_efl_matches_thick_lens_formula(singlet: Lens) -> None:
    parax = paraxial_analysis(singlet, LAMBDA_D)
    s0, s1 = singlet.surfaces[0], singlet.surfaces[1]
    n = s0.nd
    r1 = s0.radius
    r2 = s1.radius
    d = s0.thickness
    f_exact = 1.0 / ((n - 1.0) * (1.0 / r1 - 1.0 / r2 + (n - 1.0) * d / (n * r1 * r2)))

    rel_err = abs(parax.efl - f_exact) / f_exact
    assert rel_err < 1e-3  # within 0.1% (analytically exact to ~1e-12)


def test_asphere_intersection_snell_and_scaling() -> None:
    base_dict = {
        "id": "asph-test",
        "name": "Aspheric Singlet",
        "patentFocalLength": 50.0,
        "targetFocalLength": 50.0,
        "fNumber": 2.8,
        "apertureBlades": 0,
        "bladeCurvature": 1.0,
        "surfaces": [
            {
                "radius": 45.0,
                "thickness": 6.0,
                "nd": 1.62041,
                "vd": 60.32,
                "semiDiameter": 14.0,
                "conic": -0.6,
                "aspheric": [1.2e-6, -3.5e-9, 1.5e-12, -2.0e-15],
            },
            {
                "radius": -65.0,
                "thickness": 0.5,
                "nd": 1.0,
                "vd": 0.0,
                "semiDiameter": 14.0,
            },
            {
                "radius": 0.0,
                "thickness": 0.0,
                "nd": 1.0,
                "vd": 0.0,
                "semiDiameter": 10.0,
                "stop": True,
            },
        ],
        "imageDistance": 40.0,
    }
    lens_1x = Lens.from_dict(base_dict)
    scaled_dict = dict(base_dict, targetFocalLength=100.0)
    lens_2x = Lens.from_dict(scaled_dict)

    p1 = paraxial_analysis(lens_1x)
    p2 = paraxial_analysis(lens_2x)
    assert math.isclose(p2.efl, 2.0 * p1.efl, rel_tol=1e-10)
    assert math.isclose(p2.bfl, 2.0 * p1.bfl, rel_tol=1e-10)

    # Trace real rays and verify surface equation + exact 2x geometric scaling
    xs = np.linspace(-8.0, 8.0, 9)
    res1 = trace_rays(
        lens_1x,
        ox=xs,
        oy=np.zeros_like(xs),
        oz=np.full_like(xs, -10.0),
        dx=np.zeros_like(xs),
        dy=np.zeros_like(xs),
        dz=np.ones_like(xs),
        record_history=True,
    )
    res2 = trace_rays(
        lens_2x,
        ox=2.0 * xs,
        oy=np.zeros_like(xs),
        oz=np.full_like(xs, -20.0),
        dx=np.zeros_like(xs),
        dy=np.zeros_like(xs),
        dz=np.ones_like(xs),
        record_history=True,
    )
    assert np.all(res1.valid) and np.all(res2.valid)
    assert res1.history is not None
    hx0, hy0, hz0 = res1.history[1]
    sag0 = lens_1x.surfaces[0].sag(np.hypot(hx0, hy0))
    assert np.max(np.abs((hz0 - lens_1x.surfaces[0].z_vertex) - sag0)) < 1e-10

    assert np.allclose(res2.x, 2.0 * res1.x, atol=1e-9)
    assert np.allclose(res2.z, 2.0 * res1.z, atol=1e-9)
    assert np.allclose(res2.dx, res1.dx, atol=1e-9)
    assert np.allclose(res2.dz, res1.dz, atol=1e-9)


def test_aperture_blades_and_stop_sizing(triplet: Lens) -> None:
    # Blade curvature 0 = regular hexagon (inradius = r*cos(pi/6)), 1 = circle
    r = 10.0
    inradius = r * math.cos(math.pi / 6.0)
    # Point just outside a flat edge midpoint (at angle 0) should be outside hex, inside circle
    px = np.array([inradius + 0.2, r * 0.99])
    py = np.array([0.0, 0.0])
    # Vertex lies at angle pi/6
    vx = np.array([r * 0.99 * math.cos(math.pi / 6.0)])
    vy = np.array([r * 0.99 * math.sin(math.pi / 6.0)])

    assert not aperture_mask(px[:1], py[:1], r, blades=6, blade_curvature=0.0)[0]
    assert aperture_mask(vx, vy, r, blades=6, blade_curvature=0.0)[0]
    assert aperture_mask(px, py, r, blades=6, blade_curvature=1.0).all()

    # Stop sizing: parallel marginal ray from EFL/(2N) must hit stop at r_stop
    parax = paraxial_analysis(triplet)
    r_prev = float("inf")
    for fnum in (4.5, 5.6, 8.0):
        r_stop = compute_stop_radius(triplet, fnum, paraxial=parax)
        assert r_stop < r_prev
        r_prev = r_stop
        r_ep = parax.efl / (2.0 * fnum)
        res = trace_rays(
            triplet,
            ox=np.array([r_ep]),
            oy=np.array([0.0]),
            oz=np.array([-5.0]),
            dx=np.array([0.0]),
            dy=np.array([0.0]),
            dz=np.array([1.0]),
            clip_apertures=False,
            end_surface=triplet.stop_index + 1,
        )
        assert res.valid[0]
        assert math.isclose(abs(res.x[0]), r_stop, abs_tol=1e-8)


def test_spectral_weights_sum_to_white() -> None:
    w = spectral_p3_weights(WAVELENGTHS_NM)
    assert w.shape == (7, 3)
    assert np.all(w >= 0.0)
    assert np.allclose(w.sum(axis=0), 1.0, atol=1e-12)


def test_on_axis_energy_and_triplet_vignetting_and_cats_eye(triplet_full_bank) -> None:
    di_0 = DEFAULT_DEFOCUS_MM.index(0.0)
    di_pos = DEFAULT_DEFOCUS_MM.index(2.4)

    # On-axis in-focus energy = 1 per channel (+/- 1e-3)
    on_axis_rgb = triplet_full_bank.psfs[di_0, 0, :, :, :3].sum(axis=(0, 1))
    assert np.allclose(on_axis_rgb, 1.0, atol=1e-3)
    assert np.all(triplet_full_bank.psfs[..., 3] == 0.0)

    # Off-axis energy <= on-axis and monotonically decreases with field height h
    energies = [
        float(triplet_full_bank.psfs[di_pos, fi, :, :, :3].sum() / 3.0)
        for fi in range(len(DEFAULT_FIELD_HEIGHTS))
    ]
    assert math.isclose(energies[0], 1.0, abs_tol=1e-3)
    for e_prev, e_cur in zip(energies[:-1], energies[1:]):
        assert e_cur <= energies[0] + 1e-6
        assert e_cur < e_prev
    assert energies[-1] < 0.75  # unmistakable mechanical + geometric corner falloff

    # Cat's-eye vignetting at h=1, strong defocus: radial (+x/-x) width < tangential (y) width
    ext = triplet_full_bank.extents_mm[di_pos][-1]
    coords = ((np.arange(PSF_SIZE) + 0.5) / PSF_SIZE * 2.0 - 1.0) * ext
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    im_h1 = triplet_full_bank.psfs[di_pos, -1, :, :, :3].mean(axis=-1)
    mask = im_h1 > im_h1.max() * 0.05
    x_extent = float(xx[mask].max() - xx[mask].min())
    y_extent = float(yy[mask].max() - yy[mask].min())
    assert x_extent < y_extent * 0.9


def test_six_blade_symmetry_and_support_diameter(triplet_stopped_bank) -> None:
    for di, c_target in ((0, -2.4), (2, 2.4)):
        im = triplet_stopped_bank.psfs[di, 0, :, :, :3].mean(axis=-1)
        rot60 = rotate(im, 60.0, reshape=False, order=3, mode="constant", cval=0.0)
        l2_diff = float(np.linalg.norm(im - rot60) / np.linalg.norm(im))
        assert l2_diff < 0.03, f"6-fold symmetry error {l2_diff:.4f} >= 0.03 at c={c_target}"

        ext = triplet_stopped_bank.extents_mm[di][0]
        texel_mm = (2.0 * ext) / PSF_SIZE
        coords = ((np.arange(PSF_SIZE) + 0.5) / PSF_SIZE * 2.0 - 1.0) * ext
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        rr = np.hypot(xx, yy)
        supp_diam = 2.0 * float(rr[im > im.max() * 0.05].max())
        assert abs(supp_diam - abs(c_target)) <= texel_mm, (
            f"Support diameter {supp_diam:.4f} mm vs |c|={abs(c_target):.4f} mm "
            f"(texel={texel_mm:.4f} mm)"
        )


def test_front_vs_back_asymmetry_and_singlet_chromatic_aberration(
    singlet_on_axis_bank, triplet_full_bank
) -> None:
    # Spherical aberration asymmetry: front vs back defocus PSFs differ clearly
    s_neg = singlet_on_axis_bank.psfs[0, 0, :, :, :3].mean(axis=-1)
    s_pos = singlet_on_axis_bank.psfs[2, 0, :, :, :3].mean(axis=-1)
    s_diff = float(np.linalg.norm(s_pos - s_neg) / np.linalg.norm(s_pos))
    assert s_diff > 0.25

    di_neg = DEFAULT_DEFOCUS_MM.index(-2.4)
    di_pos = DEFAULT_DEFOCUS_MM.index(2.4)
    t_neg = triplet_full_bank.psfs[di_neg, 0, :, :, :3].mean(axis=-1)
    t_pos = triplet_full_bank.psfs[di_pos, 0, :, :, :3].mean(axis=-1)
    t_diff = float(np.linalg.norm(t_pos - t_neg) / np.linalg.norm(t_pos))
    assert t_diff > 0.03

    di_neg_mid = DEFAULT_DEFOCUS_MM.index(-0.6)
    di_pos_mid = DEFAULT_DEFOCUS_MM.index(0.6)
    t_neg_mid = triplet_full_bank.psfs[di_neg_mid, 0, :, :, :3].mean(axis=-1)
    t_pos_mid = triplet_full_bank.psfs[di_pos_mid, 0, :, :, :3].mean(axis=-1)
    t_diff_mid = float(np.linalg.norm(t_pos_mid - t_neg_mid) / np.linalg.norm(t_pos_mid))
    assert t_diff_mid > 0.10

    # Singlet on-axis in-focus energy = 1 per channel
    s_in_focus_rgb = singlet_on_axis_bank.psfs[1, 0, :, :, :3].sum(axis=(0, 1))
    assert np.allclose(s_in_focus_rgb, 1.0, atol=1e-3)

    # Chromatic aberration: R and B radial centroids differ at strong defocus (and swap sign front vs back)
    ext_pos = singlet_on_axis_bank.extents_mm[2][0]
    coords_pos = ((np.arange(PSF_SIZE) + 0.5) / PSF_SIZE * 2.0 - 1.0) * ext_pos
    yy_p, xx_p = np.meshgrid(coords_pos, coords_pos, indexing="ij")
    rr_p = np.hypot(xx_p, yy_p)
    r_pos = singlet_on_axis_bank.psfs[2, 0, :, :, 0]
    b_pos = singlet_on_axis_bank.psfs[2, 0, :, :, 2]
    r_cent_pos = float((rr_p * r_pos).sum() / r_pos.sum())
    b_cent_pos = float((rr_p * b_pos).sum() / b_pos.sum())
    assert b_cent_pos - r_cent_pos > 0.03  # behind focus: shorter-focus blue has larger disc

    ext_neg = singlet_on_axis_bank.extents_mm[0][0]
    coords_neg = ((np.arange(PSF_SIZE) + 0.5) / PSF_SIZE * 2.0 - 1.0) * ext_neg
    yy_n, xx_n = np.meshgrid(coords_neg, coords_neg, indexing="ij")
    rr_n = np.hypot(xx_n, yy_n)
    r_neg = singlet_on_axis_bank.psfs[0, 0, :, :, 0]
    b_neg = singlet_on_axis_bank.psfs[0, 0, :, :, 2]
    r_cent_neg = float((rr_n * r_neg).sum() / r_neg.sum())
    b_cent_neg = float((rr_n * b_neg).sum() / b_neg.sum())
    assert r_cent_neg - b_cent_neg > 0.03  # in front of focus: red has larger disc


def test_build_round_trip_skips_broken_and_gallery(tmp_path: Path, capsys) -> None:
    lenses_dir = tmp_path / "lenses"
    psf_dir = tmp_path / "psf"
    gal_dir = tmp_path / "gallery"
    lenses_dir.mkdir()

    # Copy both valid fixtures plus one broken lens JSON to test skip behavior
    (lenses_dir / "singlet.json").write_text(SINGLET_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    (lenses_dir / "cooke-triplet.json").write_text(
        TRIPLET_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (lenses_dir / "broken.json").write_text(
        json.dumps({"id": "broken", "patentFocalLength": 50, "targetFocalLength": 50, "fNumber": 2.0, "surfaces": []}),
        encoding="utf-8",
    )

    manifest = build_bank(lenses_dir=lenses_dir, out_dir=psf_dir, n_rays=20000)
    captured = capsys.readouterr()
    assert "SKIP broken.json" in captured.err

    assert manifest["version"] == 2
    assert manifest["psfSize"] == PSF_SIZE
    assert len(manifest["wavelengthsNM"]) == 7
    assert {e["id"] for e in manifest["lenses"]} == {"singlet-50", "cooke-triplet-50"}

    # Round-trip through reader and verify exact byte sizes, stops, and float16 energy
    manifest_rt, banks = read_psf_bank(psf_dir)
    assert manifest_rt == manifest

    assert banks["singlet-50"].stops == [2.8, 4.0, 5.6]
    assert banks["cooke-triplet-50"].stops == [4.5, 5.6]

    for entry in manifest_rt["lenses"]:
        bank = banks[entry["id"]]
        expected_bytes = (
            len(entry["stops"])
            * len(entry["defocusMM"])
            * len(entry["fieldHeights"])
            * PSF_SIZE
            * PSF_SIZE
            * 4
            * 2
        )
        assert (psf_dir / entry["file"]).stat().st_size == expected_bytes
        assert bank.psfs.dtype == np.dtype("<f2")
        assert bank.psfs.shape == (
            len(entry["stops"]),
            len(entry["defocusMM"]),
            len(entry["fieldHeights"]),
            PSF_SIZE,
            PSF_SIZE,
            4,
        )
        assert np.all(bank.psfs[..., 3] == 0.0)
        assert np.all(bank.psfs[..., :3] >= 0.0)

        # Float16 round-tripped on-axis energy stays within +/- 1e-3, and extentMM is [stop][defocus][field]
        di_0 = entry["defocusMM"].index(0.0)
        assert len(entry["extentMM"]) == len(entry["stops"])
        for si in range(len(entry["stops"])):
            rgb_sum = bank.psfs[si, di_0, 0, :, :, :3].astype(np.float64).sum(axis=(0, 1))
            assert np.allclose(rgb_sum, 1.0, atol=1e-3)
            assert len(entry["extentMM"][si]) == len(entry["defocusMM"])
            for di_ext in entry["extentMM"][si]:
                assert len(di_ext) == len(entry["fieldHeights"])
                assert all(e >= 0.004 for e in di_ext)

    # Verify gallery PNG contact sheet and 2D ray layout output valid PNGs
    gal_png = render_contact_sheet(banks["cooke-triplet-50"], gal_dir / "cooke_gallery.png")
    lay_png = render_ray_layout(Lens.load(TRIPLET_PATH), gal_dir / "cooke_layout.png")
    for p in (gal_png, lay_png):
        raw = p.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw) > 512


def test_cauchy3_schott_normal_line_and_overrides() -> None:
    nd, vd = 1.5168, 64.17
    a, b, c = cauchy3_coefficients(nd, vd)
    eval_n = lambda wl: a + (b + c / (wl * wl)) / (wl * wl)
    n_c, n_d, n_f, n_g = eval_n(LAMBDA_C), eval_n(LAMBDA_D), eval_n(LAMBDA_F), eval_n(LAMBDA_G)
    assert math.isclose(n_d, nd, abs_tol=1e-12)
    assert math.isclose(n_f - n_c, (nd - 1.0) / vd, abs_tol=1e-12)
    assert math.isclose((n_g - n_f) / (n_f - n_c), schott_normal_pgf(vd), abs_tol=1e-12)
    assert cauchy3_coefficients(1.0, 0.0) == (1.0, 0.0, 0.0)

    # Surface-level optional overrides ("PgF", "ng", and explicit "nF"/"nC"/"ng")
    def _make_lens(surf_extra: dict) -> Lens:
        surf = {
            "radius": 50.0,
            "thickness": 5.0,
            "nd": 1.62004,
            "vd": 36.37,
            "semiDiameter": 12.0,
            **surf_extra,
        }
        return Lens.from_dict(
            {
                "id": "override-test",
                "patentFocalLength": 50.0,
                "targetFocalLength": 50.0,
                "fNumber": 4.0,
                "surfaces": [
                    surf,
                    {"radius": 0.0, "thickness": 0.0, "nd": 1.0, "vd": 0.0, "semiDiameter": 10.0, "stop": True},
                ],
                "imageDistance": 45.0,
            }
        )

    s_default = _make_lens({}).surfaces[0]
    s_pgf = _make_lens({"PgF": 0.615}).surfaces[0]
    pgf_actual = (
        s_pgf.refractive_index(LAMBDA_G) - s_pgf.refractive_index(LAMBDA_F)
    ) / (s_pgf.refractive_index(LAMBDA_F) - s_pgf.refractive_index(LAMBDA_C))
    assert math.isclose(pgf_actual, 0.615, abs_tol=1e-12)
    assert abs(s_pgf.refractive_index(LAMBDA_G) - s_default.refractive_index(LAMBDA_G)) > 3e-4

    # Real Schott F2 catalog values override the Schott normal line
    s_ng = _make_lens({"ng": 1.64210}).surfaces[0]
    assert math.isclose(s_ng.refractive_index(LAMBDA_G), 1.64210, abs_tol=1e-12)
    assert math.isclose(s_ng.refractive_index(LAMBDA_D), 1.62004, abs_tol=1e-12)

    s_full = _make_lens({"nC": 1.61503, "nF": 1.63208, "ng": 1.64210}).surfaces[0]
    assert math.isclose(s_full.refractive_index(LAMBDA_C), 1.61503, abs_tol=1e-4)
    assert math.isclose(s_full.refractive_index(LAMBDA_D), 1.62004, abs_tol=1e-4)
    assert math.isclose(s_full.refractive_index(LAMBDA_F), 1.63208, abs_tol=1e-4)
    assert math.isclose(s_full.refractive_index(LAMBDA_G), 1.64210, abs_tol=1e-4)


def test_achromat_secondary_spectrum(achromat: Lens) -> None:
    z_c = paraxial_analysis(achromat, LAMBDA_C).z_focal
    z_d = paraxial_analysis(achromat, LAMBDA_D).z_focal
    z_550 = paraxial_analysis(achromat, 550.0).z_focal
    z_f = paraxial_analysis(achromat, LAMBDA_F).z_focal
    z_g = paraxial_analysis(achromat, LAMBDA_G).z_focal

    # F and C foci coincide by design
    assert abs(z_f - z_c) < 1e-4
    z_fc = 0.5 * (z_f + z_c)

    # Secondary spectrum: mid-green focuses shorter than BOTH red (C) and blue/violet (F, g),
    # while g-line focuses longer than F/C.
    assert z_550 - z_fc < -0.03
    assert z_g - z_fc > 0.10
    assert z_550 < z_c and z_550 < z_f and z_550 < z_g
    assert z_d < z_fc

    # Synthesize on-axis PSFs and verify green radial centroid differs from BOTH red and blue
    # with the physical sign (purple/magenta front rim, green back rim).
    bank = compute_stop_bank(
        achromat,
        achromat.f_number,
        defocus_mm=(-2.4, 0.0, 2.4),
        field_heights=(0.0,),
        n_rays=24000,
    )
    in_focus_rgb = bank.psfs[1, 0, :, :, :3].sum(axis=(0, 1))
    assert np.allclose(in_focus_rgb, 1.0, atol=1e-5)

    def _channel_centroids(di: int) -> tuple[float, float, float]:
        ext = bank.extents_mm[di][0]
        coords = ((np.arange(PSF_SIZE) + 0.5) / PSF_SIZE * 2.0 - 1.0) * ext
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        rr = np.hypot(xx, yy)
        psf_rgb = bank.psfs[di, 0, :, :, :3]
        return tuple(
            float((rr * psf_rgb[:, :, ch]).sum() / psf_rgb[:, :, ch].sum()) for ch in range(3)
        )

    r_front, g_front, b_front = _channel_centroids(0)
    r_back, g_back, b_back = _channel_centroids(2)
    # Front defocus (c < 0): shorter-focus green has smaller disc than both red and blue
    assert g_front < r_front and g_front < b_front
    # Back defocus (c > 0): shorter-focus green has larger disc than both red and blue
    assert g_back > r_back and g_back > b_back


def test_wide_open_round_and_stopped_down_n_fold(
    triplet: Lens, triplet_full_bank, triplet_stopped_bank
) -> None:
    stops = triplet.stops_for_bank()
    assert math.isclose(stops[0], triplet.f_number, abs_tol=1e-6)
    assert len(stops) >= 2
    assert math.isclose(triplet_stopped_bank.f_number, stops[1], abs_tol=1e-6)

    # Wide open (f/4.5): iris blades retracted -> round PSF (invariant under 30°, 45°, 60°)
    for c_target in (-2.4, 2.4):
        di_wo = DEFAULT_DEFOCUS_MM.index(c_target)
        im_wo = triplet_full_bank.psfs[di_wo, 0, :, :, :3].mean(axis=-1)
        for angle in (30.0, 45.0, 60.0):
            rot = rotate(im_wo, angle, reshape=False, order=3, mode="constant", cval=0.0)
            l2_diff = float(np.linalg.norm(im_wo - rot) / np.linalg.norm(im_wo))
            assert l2_diff < 0.03, (
                f"Wide-open PSF not round at angle={angle}° (diff={l2_diff:.4f}, c={c_target})"
            )

    # Next stop (f/5.6): 6 straight blades active -> 6-fold (60° symmetric) and NOT round (30° asymmetric)
    for di_sd, c_target in ((0, -2.4), (2, 2.4)):
        im_sd = triplet_stopped_bank.psfs[di_sd, 0, :, :, :3].mean(axis=-1)
        rot60 = rotate(im_sd, 60.0, reshape=False, order=3, mode="constant", cval=0.0)
        diff60 = float(np.linalg.norm(im_sd - rot60) / np.linalg.norm(im_sd))
        assert diff60 < 0.03, f"Stopped-down PSF lost 6-fold symmetry (diff60={diff60:.4f}, c={c_target})"

        rot30 = rotate(im_sd, 30.0, reshape=False, order=3, mode="constant", cval=0.0)
        diff30 = float(np.linalg.norm(im_sd - rot30) / np.linalg.norm(im_sd))
        assert diff30 > 0.08, f"Stopped-down PSF stayed too round (diff30={diff30:.4f}, c={c_target})"


def test_spectral_xyz_to_p3_preserves_white_and_avoids_early_clip() -> None:
    w_xyz = spectral_xyz_weights(WAVELENGTHS_NM)
    m_p3 = xyz_to_white_balanced_p3_matrix(WAVELENGTHS_NM)
    # Full flat spectrum maps to exact Display P3 white (1, 1, 1)
    assert np.allclose(w_xyz.sum(axis=0) @ m_p3.T, 1.0, atol=1e-12)

    # Summing XYZ for the green wavelengths (506.7 + 550.0 nm) before P3 conversion lets
    # 506.7 nm's negative P3-red lobe cancel 550 nm's positive P3-red tail -> clean green (R == 0).
    green_xyz = w_xyz[2] + w_xyz[3]
    green_p3 = np.maximum(green_xyz @ m_p3.T, 0.0)
    assert green_p3[1] > 0.8
    assert green_p3[0] == 0.0


def test_planar_50_per_field_in_focus_extents() -> None:
    planar_path = Path(__file__).resolve().parents[3] / "Resources" / "Lenses" / "planar-50.json"
    planar = Lens.load(planar_path)
    bank = compute_stop_bank(
        planar,
        1.4,
        defocus_mm=(0.0,),
        field_heights=(0.0, 1.0),
        n_rays=24000,
    )
    assert len(bank.extents_mm) == 1
    assert len(bank.extents_mm[0]) == 2
    ext_on_axis, ext_corner = bank.extents_mm[0]
    assert ext_on_axis < 0.05, f"Planar 50 f/1.4 on-axis in-focus extent {ext_on_axis:.4f} mm >= 0.05 mm"
    assert ext_corner > ext_on_axis, (
        f"Planar 50 f/1.4 h=1 extent ({ext_corner:.4f} mm) should exceed on-axis ({ext_on_axis:.4f} mm)"
    )
    # On-axis in-focus energy remains normalized to 1 per channel
    on_axis_rgb = bank.psfs[0, 0, :, :, :3].sum(axis=(0, 1))
    assert np.allclose(on_axis_rgb, 1.0, atol=1e-3)
