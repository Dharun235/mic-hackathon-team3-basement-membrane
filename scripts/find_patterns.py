"""Group similar 1 um stretches of membrane, flag unusual ones, and save example pictures.

uv run python scripts/find_patterns.py --stretches results/stretches.csv --thickness results/thickness_quality.csv

--stretches comes from scripts/measure_gaps.py and --thickness from thickness/measure_tem_thickness.py.
Writes clusters.csv (the group of each stretch), pca.png (a map of the groups) and examples/.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bm.patterns import FEATURES, SHAPE_FEATURES, add_thickness_features, cluster_stretches

THICKNESS_PATH = Path(__file__).resolve().parents[1] / "outputs" / "thickness" / "thickness_quality.csv"

MIN_STRETCHES = 30  # fewer than this cannot be split into 3 to 5 groups
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "patterns"
IMAGE_PATH = "entry1/measurement/event1/image1/image_2d/real"


def _clean_stem(image_name: str) -> str:
    """Strip the _Basal... suffix to get the clean .nxs stem."""
    return re.split(r"_[Bb]asal", image_name)[0]


def _read_clean_image(nxs_folder: Path, image_name: str) -> np.ndarray | None:
    """Read the clean TEM image for *image_name*."""
    stem = _clean_stem(image_name)
    nxs_path = nxs_folder / f"{stem}.nxs"
    if not nxs_path.exists():
        return None
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(nxs_path, "r") as f:
        return f[IMAGE_PATH][()]


def _save_crop(
    img: np.ndarray,
    row: float,
    col: float,
    pixel_size_nm: float,
    path: Path,
    crop_um: float = 2.0,
) -> None:
    """Save a ~crop_um wide crop centred on (row, col)."""
    half_px = int(round(crop_um * 1000 / (2 * pixel_size_nm)))
    r, c = int(round(row)), int(round(col))
    r0 = max(0, r - half_px)
    r1 = min(img.shape[0], r + half_px)
    c0 = max(0, c - half_px)
    c1 = min(img.shape[1], c + half_px)
    crop = img[r0:r1, c0:c1]
    if crop.size == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(str(path), crop, cmap="gray")


def save_pca_plot(df: pd.DataFrame, path: Path) -> None:
    """Plot all stretches in two dimensions, coloured by group."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for cid in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == cid]
        ax.scatter(sub["pc1"], sub["pc2"], s=20, label=f"cluster {cid}", alpha=0.7)

    outliers = df[df["outlier"]]
    if len(outliers):
        ax.scatter(
            outliers["pc1"], outliers["pc2"],
            s=60, marker="x", c="black", linewidths=1.5, label="outlier",
            zorder=5,
        )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8)
    ax.set_title("Membrane stretches — PCA coloured by cluster")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_example_crops(
    df: pd.DataFrame, nxs_folder: Path, out_dir: Path,
) -> None:
    """Save up to 3 crops per group and 6 unusual stretches."""
    examples_dir = out_dir / "examples"
    image_cache: dict[str, np.ndarray | None] = {}

    def get_image(name: str) -> np.ndarray | None:
        if name not in image_cache:
            image_cache[name] = _read_clean_image(nxs_folder, name)
        return image_cache[name]

    for cid in sorted(df["cluster"].unique()):
        members = df[df["cluster"] == cid].head(3)
        for i, (_, row) in enumerate(members.iterrows()):
            img = get_image(row["image"])
            if img is None:
                continue
            _save_crop(
                img, row["center_row"], row["center_col"],
                row["pixel_size_nm"],
                examples_dir / f"cluster{cid}_{i}.png",
            )

    outliers = df[df["outlier"]].head(6)
    for i, (_, row) in enumerate(outliers.iterrows()):
        img = get_image(row["image"])
        if img is None:
            continue
        _save_crop(
            img, row["center_row"], row["center_col"],
            row["pixel_size_nm"],
            examples_dir / f"outlier_{i}.png",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stretches",
        default="outputs/gaps/stretches.csv",
        help="Path to stretches.csv from scripts/measure_gaps.py",
    )
    parser.add_argument(
        "--nxs-folder",
        default="data/raw/TEM_nxs_files",
        help="Folder with clean .nxs TEM files for crops",
    )
    parser.add_argument("--out", default=str(OUT_DIR), help="Output folder (default: outputs/patterns)")
    parser.add_argument("--thickness", type=Path, default=THICKNESS_PATH,
                        help="thickness_quality.csv from thickness/measure_tem_thickness.py")
    parser.add_argument("--shape-only", action="store_true",
                        help="Cluster on shape only (waviness, bulges, branch points); no thickness")
    parser.add_argument("--exclude", default="",
                        help="Comma-separated image stems to leave out, e.g. Os80_IIb_01,Os80_IIb_10")
    args = parser.parse_args()
    out_dir = Path(args.out)

    df = pd.read_csv(args.stretches)
    print(f"Loaded {len(df)} stretches from {args.stretches}")
    if args.exclude:
        drop = {x.strip() for x in args.exclude.split(",") if x.strip()}
        df = df[~df["image"].map(_clean_stem).isin(drop)].reset_index(drop=True)
        print(f"Excluded {sorted(drop)} -> {len(df)} stretches left")

    if args.shape_only:
        feats = SHAPE_FEATURES
    else:
        feats = FEATURES
        df = add_thickness_features(df, args.thickness)
        n_with = df["thickness_median_nm"].notna().sum()
        print(f"Thickness joined: {n_with}/{len(df)} stretches have >= 5 nearby points")

    n_usable = int(df[feats].notna().all(axis=1).sum())
    if n_usable < MIN_STRETCHES:
        print(f"Only {n_usable} stretches, too few to group (needs {MIN_STRETCHES})")
        return

    df, pca, scaler, best_k, scores = cluster_stretches(df, features=feats)

    print("\n=== Silhouette scores ===")
    for k, s in sorted(scores.items()):
        tag = " <-- best" if k == best_k else ""
        print(f"  k={k}  silhouette={s:.4f}{tag}")

    df_clustered = df[df["cluster"] >= 0]
    df_unclustered = df[df["cluster"] == -1]

    print(f"\n=== Clusters (k={best_k}, n={len(df_clustered)}) ===")
    for cid in sorted(df_clustered["cluster"].unique()):
        sub = df_clustered[df_clustered["cluster"] == cid]
        images = sorted(sub["image"].unique())
        print(f"\n  Cluster {cid}  (n={len(sub)})")
        for feat in feats:
            print(f"    mean {feat}: {sub[feat].mean():.4f}")
        print(f"    images: {', '.join(_clean_stem(im) for im in images)}")

    if len(df_unclustered):
        print(f"\n=== Unclustered (no thickness): {len(df_unclustered)} stretches ===")
        for im in sorted(df_unclustered["image"].unique()):
            n = (df_unclustered["image"] == im).sum()
            print(f"  {_clean_stem(im)}: {n}")

    n_outliers = df_clustered["outlier"].sum()
    print(f"\n=== Outliers: {n_outliers} ===")
    if n_outliers:
        for _, row in df_clustered[df_clustered["outlier"]].iterrows():
            print(
                f"  {_clean_stem(row['image'])} "
                f"row={row['center_row']:.0f} col={row['center_col']:.0f} "
                f"wavy={row['waviness']:.3f} bulges={int(row['n_bulges'])} "
                f"bp={int(row['n_branch_points'])}"
                + (f" thick={row['thickness_median_nm']:.1f}" if 'thickness_median_nm' in row else "")
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_cols = [
        "image", "pixel_size_nm", "center_row", "center_col",
        *feats, "cluster", "outlier", "pc1", "pc2",
    ]
    df[csv_cols].to_csv(out_dir / "clusters.csv", index=False)
    print(f"\nSaved {out_dir / 'clusters.csv'}")

    save_pca_plot(df_clustered, out_dir / "pca.png")
    print(f"Saved {out_dir / 'pca.png'}")

    nxs_folder = Path(args.nxs_folder)
    if nxs_folder.exists():
        save_example_crops(df, nxs_folder, out_dir)
        n_examples = len(list((out_dir / "examples").glob("*.png")))
        print(f"Saved {n_examples} example crops to {out_dir / 'examples'}/")
    else:
        print(f"Skipping crops — {nxs_folder} not found")


if __name__ == "__main__":
    main()
