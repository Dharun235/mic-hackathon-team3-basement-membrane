"""Measure membrane thickness from grey values, with Karol's method, on any folder of masks.

uv run python scripts/run_thickness.py --masks outputs/masks --out outputs/thickness.csv

The masks only say where to look. The edges are found on the clean image.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "thickness")]

from data import RAW_DIR, clean_paths, load_image, load_mask, mask_paths  # noqa: E402
from measure_tem_thickness import measure_arm, split_arms  # noqa: E402
from membrane_measurements import centerline_geometry  # noqa: E402

FIELDS = ["image", "row", "col", "thickness_nm", "arm_id", "coarse_sampling", "pixel_nm"]


def measure(name: str, image: np.ndarray, mask: np.ndarray, pixel_nm: float) -> list[dict]:
    """Same steps as Karol's `measure_image`, without the TIFF alignment, because our masks fit the clean image."""
    _, centerline, _, _ = centerline_geometry(mask, (pixel_nm, pixel_nm))
    arms, junctions = split_arms(centerline)
    distance = ndi.distance_transform_edt(~junctions) if junctions.any() else np.full(mask.shape, np.inf)
    radius = ndi.distance_transform_edt(mask)
    smoothed = ndi.gaussian_filter(np.rint(image * 255).astype(np.float32), sigma=0.9)
    rows = []
    for arm_id, arm in enumerate(arms, start=1):
        for row, col, width_nm, _, _ in measure_arm(smoothed, arm, radius, distance, pixel_nm):
            coarse = int(pixel_nm >= 10 or width_nm < 3 * pixel_nm)
            rows.append(dict(zip(FIELDS, (name, row, col, round(width_nm, 4), arm_id, coarse, round(pixel_nm, 6)))))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--masks", type=Path, help="folder of .npy masks. Default: the organisers' masks")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "thickness.csv")
    args = parser.parse_args()

    images = clean_paths("TEM", args.raw_dir)
    if args.masks:
        masks = {p.stem: p for p in sorted(args.masks.glob("*.npy")) if p.stem in images}
    else:
        masks = mask_paths("TEM", args.raw_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for name, path in masks.items():
            image, pixel_nm = load_image(images[name])
            mask = np.load(path) if args.masks else load_mask(path)
            rows = measure(name, image, mask, pixel_nm)
            writer.writerows(rows)
            good = [r["thickness_nm"] for r in rows if not r["coarse_sampling"]]
            print(f"{name}: {len(rows)} positions, median {np.median(good):.0f} nm" if good else f"{name}: none", flush=True)


if __name__ == "__main__":
    main()
