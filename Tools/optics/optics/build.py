"""Build PSF banks (manifest.json + <id>.psf) from lens prescription JSON files."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

from .lens import Lens
from .psf import (
    DEFAULT_DEFOCUS_MM,
    DEFAULT_FIELD_HEIGHTS,
    DEFAULT_RAYS,
    PSF_SIZE,
    WAVELENGTHS_NM,
    compute_lens_bank,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LENSES_DIR = _REPO_ROOT / "Resources" / "Lenses"
DEFAULT_OUT_DIR = _REPO_ROOT / "Resources" / "PSF"


@dataclass
class LoadedLensBank:
    """In-memory representation of one lens loaded from manifest.json + <id>.psf."""

    id: str
    name: str
    focal_length_mm: float
    blades: int
    stops: list[float]
    defocus_mm: list[float]
    field_heights: list[float]
    extent_mm: list[list[list[float]]]
    file: str
    psfs: np.ndarray  # float16 (<f2), shape (S, D, H, psfSize, psfSize, 4)


def build_bank(
    lenses_dir: str | Path = DEFAULT_LENSES_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    n_rays: int = DEFAULT_RAYS,
    defocus_mm: Sequence[float] = DEFAULT_DEFOCUS_MM,
    field_heights: Sequence[float] = DEFAULT_FIELD_HEIGHTS,
    wavelengths_nm: Sequence[float] = WAVELENGTHS_NM,
    psf_size: int = PSF_SIZE,
) -> dict[str, Any]:
    """Trace every *.json prescription in lenses_dir and write manifest.json + <id>.psf to out_dir."""
    lenses_path = Path(lenses_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_files = sorted(lenses_path.glob("*.json")) if lenses_path.exists() else []
    lens_entries: list[dict[str, Any]] = []

    t_all = time.perf_counter()
    for jf in json_files:
        t0 = time.perf_counter()
        try:
            lens = Lens.load(jf)
            stops, cube, extents = compute_lens_bank(
                lens=lens,
                defocus_mm=defocus_mm,
                field_heights=field_heights,
                wavelengths_nm=wavelengths_nm,
                n_rays=n_rays,
                psf_size=psf_size,
            )
        except Exception as exc:
            print(f"[optics.build] SKIP {jf.name}: {exc}", file=sys.stderr)
            continue

        psf_filename = f"{lens.id}.psf"
        psf_path = out_path / psf_filename
        cube_le = np.ascontiguousarray(cube, dtype="<f2")
        psf_path.write_bytes(cube_le.tobytes(order="C"))

        lens_entries.append(
            {
                "id": lens.id,
                "name": lens.name,
                "focalLengthMM": round(float(lens.target_focal_length), 4),
                "blades": int(lens.aperture_blades),
                "stops": [float(s) for s in stops],
                "defocusMM": [float(d) for d in defocus_mm],
                "fieldHeights": [float(h) for h in field_heights],
                "extentMM": [
                    [[float(e) for e in field_row] for field_row in stop_row]
                    for stop_row in extents
                ],
                "file": psf_filename,
            }
        )
        dt = time.perf_counter() - t0
        print(
            f"[optics.build] {lens.id}: {len(stops)} stops x {len(defocus_mm)} defocus "
            f"x {len(field_heights)} fields ({psf_path.stat().st_size / 1024:.1f} KiB) in {dt:.2f}s"
        )

    manifest: dict[str, Any] = {
        "version": 2,
        "psfSize": int(psf_size),
        "wavelengthsNM": [float(w) for w in wavelengths_nm],
        "lenses": lens_entries,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    total_dt = time.perf_counter() - t_all
    print(
        f"[optics.build] wrote {len(lens_entries)}/{len(json_files)} lenses to {out_path} "
        f"in {total_dt:.2f}s"
    )
    return manifest


def read_psf_bank(psf_dir: str | Path) -> tuple[dict[str, Any], dict[str, LoadedLensBank]]:
    """Read manifest.json and all referenced <id>.psf files from psf_dir."""
    root = Path(psf_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    version = manifest.get("version")
    if version != 2:
        raise ValueError(f"Unsupported PSF bank manifest version: {version!r} (expected 2)")
    psf_size = int(manifest["psfSize"])
    banks: dict[str, LoadedLensBank] = {}

    for entry in manifest["lenses"]:
        psf_file = root / entry["file"]
        raw = psf_file.read_bytes()
        n_stops = len(entry["stops"])
        n_defocus = len(entry["defocusMM"])
        n_fields = len(entry["fieldHeights"])
        expected_bytes = n_stops * n_defocus * n_fields * psf_size * psf_size * 4 * 2
        if len(raw) != expected_bytes:
            raise ValueError(
                f"{psf_file}: expected {expected_bytes} bytes, got {len(raw)}"
            )
        arr = np.frombuffer(raw, dtype="<f2").reshape(
            (n_stops, n_defocus, n_fields, psf_size, psf_size, 4)
        )
        banks[entry["id"]] = LoadedLensBank(
            id=entry["id"],
            name=entry["name"],
            focal_length_mm=float(entry["focalLengthMM"]),
            blades=int(entry["blades"]),
            stops=[float(s) for s in entry["stops"]],
            defocus_mm=[float(d) for d in entry["defocusMM"]],
            field_heights=[float(h) for h in entry["fieldHeights"]],
            extent_mm=[
                [[float(e) for e in field_row] for field_row in stop_row]
                for stop_row in entry["extentMM"]
            ],
            file=entry["file"],
            psfs=arr.copy(),
        )

    return manifest, banks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m optics.build",
        description="Generate Glasswork PSF bank from lens prescriptions.",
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
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for manifest.json and *.psf (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--rays",
        type=int,
        default=DEFAULT_RAYS,
        help=f"Target pupil ray count per (stop, field, wavelength) (default: {DEFAULT_RAYS})",
    )
    args = parser.parse_args(argv)
    build_bank(lenses_dir=args.lenses, out_dir=args.out, n_rays=args.rays)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
