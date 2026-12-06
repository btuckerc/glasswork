"""Generate visual comparison PNG contact sheets per scene (`python -m color.report`).

Each contact sheet shows three side-by-side panels (sRGB-encoded Display P3):
  [ Scene + Native Baseline | Scene + Fitted Profile | Leica JPEG ]
written to `Tools/color/out/<scene>_compare.png` (gitignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
from typing import Sequence
import zlib

import numpy as np

from .fit import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, ScenePair, load_scenes
from .oklab import ciede2000, linear_to_srgb, p3_to_cielab
from .profile import ColorProfile, apply_native_baseline, apply_profile

DEFAULT_REPORT_OUT_DIR = Path(__file__).resolve().parents[1] / "out"

# Compact 3x5 bitmap font (uppercase + digits + punctuation)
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
    "A": (0b010, 0b101, 0b111, 0b101, 0b101),
    "B": (0b110, 0b101, 0b110, 0b101, 0b110),
    "C": (0b111, 0b100, 0b100, 0b100, 0b111),
    "D": (0b110, 0b101, 0b101, 0b101, 0b110),
    "E": (0b111, 0b100, 0b110, 0b100, 0b111),
    "F": (0b111, 0b100, 0b110, 0b100, 0b100),
    "G": (0b111, 0b100, 0b101, 0b101, 0b111),
    "H": (0b101, 0b101, 0b111, 0b101, 0b101),
    "I": (0b111, 0b010, 0b010, 0b010, 0b111),
    "J": (0b001, 0b001, 0b001, 0b101, 0b111),
    "K": (0b101, 0b101, 0b110, 0b101, 0b101),
    "L": (0b100, 0b100, 0b100, 0b100, 0b111),
    "M": (0b101, 0b111, 0b111, 0b101, 0b101),
    "N": (0b110, 0b101, 0b101, 0b101, 0b101),
    "O": (0b111, 0b101, 0b101, 0b101, 0b111),
    "P": (0b111, 0b101, 0b111, 0b100, 0b100),
    "Q": (0b111, 0b101, 0b101, 0b111, 0b001),
    "R": (0b110, 0b101, 0b110, 0b101, 0b101),
    "S": (0b111, 0b100, 0b111, 0b001, 0b111),
    "T": (0b111, 0b010, 0b010, 0b010, 0b010),
    "U": (0b101, 0b101, 0b101, 0b101, 0b111),
    "V": (0b101, 0b101, 0b101, 0b101, 0b010),
    "W": (0b101, 0b101, 0b111, 0b111, 0b101),
    "X": (0b101, 0b101, 0b010, 0b101, 0b101),
    "Y": (0b101, 0b101, 0b010, 0b010, 0b010),
    "Z": (0b111, 0b001, 0b010, 0b100, 0b111),
    "-": (0b000, 0b000, 0b111, 0b000, 0b000),
    ".": (0b000, 0b000, 0b000, 0b000, 0b010),
    ":": (0b000, 0b010, 0b000, 0b010, 0b000),
    "=": (0b000, 0b111, 0b000, 0b111, 0b000),
    "/": (0b001, 0b001, 0b010, 0b100, 0b100),
    "(": (0b010, 0b100, 0b100, 0b100, 0b010),
    ")": (0b010, 0b001, 0b001, 0b001, 0b010),
    " ": (0b000, 0b000, 0b000, 0b000, 0b000),
    "_": (0b000, 0b000, 0b000, 0b000, 0b111),
}


def write_png(path: str | Path, rgb: np.ndarray) -> Path:
    """Write an (H, W, 3) uint8 array as a valid 8-bit RGB PNG using only stdlib zlib."""
    img = np.ascontiguousarray(rgb, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 image, got shape {img.shape}")
    height, width, _ = img.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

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
    return out


def _draw_text(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = (230, 232, 238),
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


def _linear_p3_to_u8(rgb: np.ndarray) -> np.ndarray:
    return np.rint(linear_to_srgb(rgb) * 255.0).astype(np.uint8)


def render_scene_contact_sheet(
    scene: ScenePair,
    profile: ColorProfile,
    out_path: str | Path,
) -> Path:
    """Render a 3-panel side-by-side PNG: Native Baseline | Profile | Leica JPEG."""
    native_lin = apply_native_baseline(scene.scene, exposure=profile.exposure)
    profile_lin = apply_profile(scene.scene, profile, rendered_input=False)
    camera_lin = np.clip(scene.camera, 0.0, 1.0)

    lab_tgt = p3_to_cielab(scene.camera[scene.valid])
    de_base = ciede2000(p3_to_cielab(native_lin[scene.valid]), lab_tgt)
    de_prof = ciede2000(p3_to_cielab(profile_lin[scene.valid]), lab_tgt)

    panels = [
        (f"NATIVE BASELINE DE={float(np.median(de_base)):.2f}", _linear_p3_to_u8(native_lin)),
        (f"{profile.id.upper()} DE={float(np.median(de_prof)):.2f}", _linear_p3_to_u8(profile_lin)),
        ("LEICA JPEG", _linear_p3_to_u8(camera_lin)),
    ]

    h, w = scene.height, scene.width
    pad = 8
    header_h = 44
    total_w = 3 * w + 4 * pad
    total_h = header_h + h + pad

    canvas = np.full((total_h, total_w, 3), 18, dtype=np.uint8)
    _draw_text(canvas, pad, 6, f"SCENE: {scene.name[:55]}", color=(185, 190, 200), scale=2)

    for idx, (label, img_u8) in enumerate(panels):
        x0 = pad + idx * (w + pad)
        _draw_text(canvas, x0, 24, label, color=(235, 238, 245), scale=2)
        canvas[header_h : header_h + h, x0 : x0 + w] = img_u8

    return write_png(out_path, canvas)


def generate_reports(
    data_dir: Path = DEFAULT_DATA_DIR,
    profile_path: Path = DEFAULT_OUT_DIR / "leica-standard.json",
    out_dir: Path = DEFAULT_REPORT_OUT_DIR,
) -> list[Path]:
    """Generate contact sheet PNGs for all scenes in `data_dir`."""
    scenes = load_scenes(data_dir)
    profile = ColorProfile.load(profile_path)
    written: list[Path] = []
    for sc in scenes:
        out_path = out_dir / f"{sc.name}_compare.png"
        written.append(render_scene_contact_sheet(sc, profile, out_path))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m color.report",
        description="Render scene comparison PNG contact sheets to Tools/color/out/.",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--profile", type=Path, default=DEFAULT_OUT_DIR / "leica-standard.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_OUT_DIR)
    args = parser.parse_args(argv)

    paths = generate_reports(args.data, args.profile, args.out)
    for p in paths:
        print(f"[color.report] wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
