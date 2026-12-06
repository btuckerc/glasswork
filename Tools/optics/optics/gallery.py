"""Minimal PNG writer, PSF contact sheet gallery, and 2D meridional ray layout plot."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
from typing import Sequence
import zlib

import numpy as np

from .build import DEFAULT_LENSES_DIR, DEFAULT_OUT_DIR, LoadedLensBank, read_psf_bank
from .lens import LAMBDA_D, Lens
from .psf import find_field_object, focus_at_distance
from .trace import paraxial_analysis, trace_rays

_TOOLS_OPTICS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_GALLERY_OUT_DIR = _TOOLS_OPTICS_DIR / "out"

# Minimal 3x5 bitmap glyphs (3 bits wide x 5 rows) for compact labels
_FONT_3X5: dict[str, tuple[int, ...]] = {
    "0": (0b111, 0b101, 0b101, 0b101, 0b111),
    "1": (0b010, 0b110, 0b010, 0b010, 0b111),
    "2": (0b111, 0b001, 0b111, 0b100, 0b111),
    "3": (0b111, 0b001, 0b111, 0b001, 0b111),
    "4": (0b101, 0b101, 0b111, 0b001, 0b001),
    "5": (0b111, 0b100, 0b111, 0b001, 0b111),
    "6": (0b111, 0b100, 0b111, 0b101, 0b111),
    "7": (0b111, 0b001, 0b010, 0b010, 0b010),
    "8": (0b111, 0b101, 0b111, 0b101, 0b111),
    "9": (0b111, 0b101, 0b111, 0b001, 0b111),
    "-": (0b000, 0b000, 0b111, 0b000, 0b000),
    "+": (0b000, 0b010, 0b111, 0b010, 0b000),
    ".": (0b000, 0b000, 0b000, 0b000, 0b010),
    "/": (0b001, 0b001, 0b010, 0b100, 0b100),
    "=": (0b000, 0b111, 0b000, 0b111, 0b000),
    ":": (0b000, 0b010, 0b000, 0b010, 0b000),
    " ": (0b000, 0b000, 0b000, 0b000, 0b000),
    "F": (0b111, 0b100, 0b110, 0b100, 0b100),
    "H": (0b101, 0b101, 0b111, 0b101, 0b101),
    "C": (0b111, 0b100, 0b100, 0b100, 0b111),
    "M": (0b101, 0b111, 0b111, 0b101, 0b101),
    "S": (0b111, 0b100, 0b111, 0b001, 0b111),
    "T": (0b111, 0b010, 0b010, 0b010, 0b010),
    "O": (0b111, 0b101, 0b101, 0b101, 0b111),
    "P": (0b111, 0b101, 0b111, 0b100, 0b100),
    "Z": (0b111, 0b001, 0b010, 0b100, 0b111),
    "X": (0b101, 0b101, 0b010, 0b101, 0b101),
}


def write_png(path: str | Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 array as a valid 8-bit RGB PNG using only zlib."""
    img = np.ascontiguousarray(rgb, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 image, got shape {img.shape}")
    height, width, _ = img.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    # Filter byte 0 (None) before each scanline
    scanlines = np.empty((height, width * 3 + 1), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = img.reshape(height, width * 3)
    compressed = zlib.compress(scanlines.tobytes(), level=6)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png_bytes)


def _draw_text(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = (210, 215, 225),
    scale: int = 2,
) -> None:
    h_img, w_img, _ = canvas.shape
    cx = x
    for ch in text.upper():
        glyph = _FONT_3X5.get(ch, _FONT_3X5[" "])
        for row_idx, bits in enumerate(glyph):
            for col_idx in range(3):
                if bits & (1 << (2 - col_idx)):
                    y0 = y + row_idx * scale
                    x0 = cx + col_idx * scale
                    y1 = min(h_img, y0 + scale)
                    x1 = min(w_img, x0 + scale)
                    if y0 >= 0 and x0 >= 0 and y0 < y1 and x0 < x1:
                        canvas[y0:y1, x0:x1] = color
        cx += 4 * scale


def _draw_line(
    canvas: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    h_img, w_img, _ = canvas.shape
    steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 1.5))
    xs = np.linspace(x0, x1, steps)
    ys = np.linspace(y0, y1, steps)
    ix = np.rint(xs).astype(np.int64)
    iy = np.rint(ys).astype(np.int64)
    r = max(0, thickness // 2)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            px = ix + dx
            py = iy + dy
            ok = (px >= 0) & (px < w_img) & (py >= 0) & (py < h_img)
            canvas[py[ok], px[ok]] = color


def _nearest_indices(values: Sequence[float], targets: Sequence[float]) -> list[int]:
    arr = np.asarray(values, dtype=np.float64)
    return [int(np.argmin(np.abs(arr - t))) for t in targets]


def render_contact_sheet(
    bank: LoadedLensBank,
    out_path: str | Path,
    tile_scale: int = 3,
) -> Path:
    """Render a PSF contact sheet PNG: rows = stops x {-strong, -mild, 0, +mild, +strong}, cols = h."""
    defocus_targets = (-2.4, -0.3, 0.0, 0.3, 2.4)
    field_targets = (0.0, 0.38, 0.65, 0.85, 1.0)

    d_indices = _nearest_indices(bank.defocus_mm, defocus_targets)
    h_indices = _nearest_indices(bank.field_heights, field_targets)

    psf_size = bank.psfs.shape[3]
    tile = psf_size * tile_scale
    pad = 4
    stop_gap = 12
    left_margin = 132
    top_margin = 34

    n_stops = len(bank.stops)
    n_d = len(d_indices)
    n_h = len(h_indices)

    total_w = left_margin + n_h * (tile + pad) + pad
    total_h = (
        top_margin
        + n_stops * (n_d * (tile + pad) + stop_gap)
        + pad
    )
    canvas = np.full((total_h, total_w, 3), 14, dtype=np.uint8)

    # Column headers (field heights)
    for ci, hi in enumerate(h_indices):
        x0 = left_margin + ci * (tile + pad)
        _draw_text(canvas, x0 + 6, 10, f"H={bank.field_heights[hi]:.2f}", scale=2)

    y_cursor = top_margin
    for si, stop_val in enumerate(bank.stops):
        if si > 0:
            canvas[y_cursor - stop_gap // 2, left_margin : total_w - pad] = (48, 52, 62)

        for r_idx, di in enumerate(d_indices):
            c_val = bank.defocus_mm[di]
            # Normalize row by the on-axis peak so off-axis vignetting stays visible
            on_axis_rgb = bank.psfs[si, di, h_indices[0], :, :, :3].astype(np.float32)
            row_peak = max(float(np.max(on_axis_rgb)), 1e-8)

            label = f"F/{stop_val:g} {c_val:+.2f}" if r_idx == 0 else f"     {c_val:+.2f}"
            _draw_text(canvas, 8, y_cursor + tile // 2 - 5, label, scale=2)

            for ci, hi in enumerate(h_indices):
                rgb = bank.psfs[si, di, hi, :, :, :3].astype(np.float32)
                norm = np.clip(rgb / row_peak, 0.0, 1.0)
                srgb = np.power(norm, 1.0 / 2.2)
                tile_u8 = np.rint(srgb * 255.0).astype(np.uint8)
                if tile_scale > 1:
                    tile_u8 = np.repeat(np.repeat(tile_u8, tile_scale, axis=0), tile_scale, axis=1)

                x0 = left_margin + ci * (tile + pad)
                canvas[y_cursor : y_cursor + tile, x0 : x0 + tile] = tile_u8

            y_cursor += tile + pad
        y_cursor += stop_gap

    out = Path(out_path)
    write_png(out, canvas)
    return out


def render_ray_layout(
    lens: Lens,
    out_path: str | Path,
    width: int = 1000,
    height: int = 560,
) -> Path:
    """Render a 2D meridional (z, x) ray layout plot of the lens focused at 2 m."""
    parax = paraxial_analysis(lens, LAMBDA_D)
    focus = focus_at_distance(lens, lens.f_number, paraxial=parax)

    # Determine bounding box from surfaces and sensor plane
    z_min_lens = min(s.z_vertex for s in lens.surfaces)
    z_max_img = focus.z_focus
    max_semi = max(max(s.semi_diameter for s in lens.surfaces), 22.0)

    z_span = max(z_max_img - z_min_lens, 10.0)
    z_left = z_min_lens - 0.15 * z_span
    z_right = z_max_img + 0.08 * z_span
    x_half = max_semi * 1.25

    pad_px = 36
    plot_w = width - 2 * pad_px
    plot_h = height - 2 * pad_px
    scale_px = min(plot_w / (z_right - z_left), plot_h / (2.0 * x_half))
    z_mid = 0.5 * (z_left + z_right)

    def to_px(z_mm: float, x_mm: float) -> tuple[float, float]:
        px = width * 0.5 + (z_mm - z_mid) * scale_px
        py = height * 0.5 - x_mm * scale_px
        return px, py

    canvas = np.full((height, width, 3), 16, dtype=np.uint8)

    # Optical axis
    ax0, ay0 = to_px(z_left, 0.0)
    ax1, ay1 = to_px(z_right, 0.0)
    _draw_line(canvas, ax0, ay0, ax1, ay1, (55, 62, 74), thickness=1)

    # Sensor plane at z_focus (full-frame +/- 21.6333 mm)
    sx0, sy0 = to_px(focus.z_focus, -21.6333)
    sx1, sy1 = to_px(focus.z_focus, 21.6333)
    _draw_line(canvas, sx0, sy0, sx1, sy1, (220, 220, 230), thickness=2)

    # Draw lens surfaces and glass rim connectors
    surf_endpoints: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for i, surf in enumerate(lens.surfaces):
        r_lim = surf.semi_diameter
        if surf.is_stop:
            # Draw stop aperture ticks above and below focus.stop_radius
            for sign in (-1.0, 1.0):
                p0 = to_px(surf.z_vertex, sign * focus.stop_radius)
                p1 = to_px(surf.z_vertex, sign * max(r_lim, focus.stop_radius * 1.35))
                _draw_line(canvas, p0[0], p0[1], p1[0], p1[1], (235, 190, 70), thickness=3)
            surf_endpoints.append(((surf.z_vertex, -r_lim), (surf.z_vertex, r_lim)))
            continue

        xs = np.linspace(-r_lim, r_lim, 96)
        zs = surf.z_vertex + surf.sag(np.abs(xs))
        ok = np.isfinite(zs)
        xs = xs[ok]
        zs = zs[ok]
        if xs.size >= 2:
            pts = [to_px(float(z), float(x)) for z, x in zip(zs, xs)]
            for a, b in zip(pts[:-1], pts[1:]):
                _draw_line(canvas, a[0], a[1], b[0], b[1], (170, 205, 240), thickness=2)
            surf_endpoints.append(((float(zs[0]), float(xs[0])), (float(zs[-1]), float(xs[-1]))))
        else:
            surf_endpoints.append(((surf.z_vertex, -r_lim), (surf.z_vertex, r_lim)))

        # Connect front & back of glass elements along outer rim
        if i > 0 and lens.surfaces[i - 1].nd > 1.001:
            prev_bot, prev_top = surf_endpoints[i - 1]
            cur_bot, cur_top = surf_endpoints[i]
            p0, p1 = to_px(*prev_bot), to_px(*cur_bot)
            _draw_line(canvas, p0[0], p0[1], p1[0], p1[1], (120, 155, 195), thickness=1)
            q0, q1 = to_px(*prev_top), to_px(*cur_top)
            _draw_line(canvas, q0[0], q0[1], q1[0], q1[1], (120, 155, 195), thickness=1)

    # Trace 2D meridional ray fans for three field heights
    fan_specs = [
        (0.0, (80, 220, 210)),
        (0.52, (245, 195, 80)),
        (1.0, (240, 105, 95)),
    ]
    z_ep = parax.z_entrance_pupil
    dz_ep = z_ep - focus.z_obj
    n_fan = 9
    pupil_offsets = np.linspace(-focus.r_ep_marginal * 0.99, focus.r_ep_marginal * 0.99, n_fan)

    for h, color in fan_specs:
        try:
            x_obj, x_ep_chief, _ = find_field_object(
                lens, focus.z_obj, focus.z_focus, h, paraxial=parax
            )
        except Exception:
            continue
        xp = x_ep_chief + pupil_offsets
        res = trace_rays(
            lens,
            ox=np.full(n_fan, x_obj),
            oy=np.zeros(n_fan),
            oz=np.full(n_fan, focus.z_obj),
            dx=xp - x_obj,
            dy=np.zeros(n_fan),
            dz=np.full(n_fan, dz_ep),
            wavelength_nm=LAMBDA_D,
            stop_radius=focus.stop_radius,
            clip_apertures=True,
            apply_blades=lens.blades_active_at(lens.f_number),
            record_history=True,
        )
        if res.history is None:
            continue
        x_img, _ = res.intersect_z(focus.z_focus)

        for r_idx in range(n_fan):
            if not res.valid[r_idx]:
                continue
            # Start ray slightly left of the first surface
            x1 = float(res.history[1][0][r_idx])
            z1 = float(res.history[1][2][r_idx])
            vx0 = float(xp[r_idx] - x_obj)
            vz0 = float(dz_ep)
            x_enter = x1 + (z_left - z1) * (vx0 / vz0)
            pts = [to_px(z_left, x_enter)]
            for hx_arr, _, hz_arr in res.history[1:]:
                pts.append(to_px(float(hz_arr[r_idx]), float(hx_arr[r_idx])))
            pts.append(to_px(focus.z_focus, float(x_img[r_idx])))
            for a, b in zip(pts[:-1], pts[1:]):
                _draw_line(canvas, a[0], a[1], b[0], b[1], color, thickness=1)

    _draw_text(canvas, 14, 12, f"F/{lens.f_number:g}  Z={focus.z_focus:.1f}", scale=2)
    out = Path(out_path)
    write_png(out, canvas)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m optics.gallery",
        description="Render a PSF contact sheet and 2D ray layout PNG for a lens id.",
    )
    parser.add_argument("lens_id", help="Lens id in manifest.json")
    parser.add_argument(
        "--psf",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory containing manifest.json and *.psf (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--lenses",
        type=Path,
        default=DEFAULT_LENSES_DIR,
        help=f"Directory containing lens prescription *.json files (default: {DEFAULT_LENSES_DIR})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_GALLERY_OUT_DIR,
        help=f"Output PNG directory (default: {DEFAULT_GALLERY_OUT_DIR})",
    )
    args = parser.parse_args(argv)

    _, banks = read_psf_bank(args.psf)
    if args.lens_id not in banks:
        raise SystemExit(
            f"Lens id {args.lens_id!r} not found in {args.psf / 'manifest.json'} "
            f"(available: {sorted(banks)})"
        )

    gallery_path = render_contact_sheet(banks[args.lens_id], args.out / f"{args.lens_id}_gallery.png")
    print(f"[optics.gallery] wrote {gallery_path}")

    # Find matching lens JSON (by filename or id field)
    lens_obj: Lens | None = None
    direct = args.lenses / f"{args.lens_id}.json"
    if direct.exists():
        lens_obj = Lens.load(direct)
    elif args.lenses.exists():
        for jf in sorted(args.lenses.glob("*.json")):
            try:
                cand = Lens.load(jf)
            except Exception:
                continue
            if cand.id == args.lens_id:
                lens_obj = cand
                break

    if lens_obj is not None:
        layout_path = render_ray_layout(lens_obj, args.out / f"{args.lens_id}_layout.png")
        print(f"[optics.gallery] wrote {layout_path}")
    else:
        print(f"[optics.gallery] no prescription JSON found for {args.lens_id!r}; skipped 2D layout")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
