"""Generate a synthetic membrane with three gaps and save a figure."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bm.synthetic import make_membrane

PIXEL_SIZE_NM = 10.0
GAPS_NM = [100.0, 300.0, 600.0]
OUT = Path(__file__).resolve().parents[1] / "outputs" / "synthetic.png"


def main() -> None:
    mask, gap_info = make_membrane(GAPS_NM, pixel_size_nm=PIXEL_SIZE_NM, seed=0)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.imshow(mask, cmap="gray", aspect="equal", interpolation="nearest")
    ax.set_title("Synthetic membrane – gaps: 100, 300, 600 nm")
    ax.set_xlabel(f"x  (1 px = {PIXEL_SIZE_NM} nm)")
    ax.set_ylabel("y")

    for gi in gap_info:
        col = int(round(gi["start_nm"] / PIXEL_SIZE_NM))
        ax.axvline(col, color="red", linewidth=0.5, linestyle="--")
        ax.text(
            col + 2, mask.shape[0] * 0.1,
            f'{gi["length_nm"]:.0f} nm',
            color="red", fontsize=8, va="top",
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")
    print(f"Mask shape: {mask.shape}, membrane pixels: {int(mask.sum())}")
    for gi in gap_info:
        print(f"  gap at arc {gi['start_nm']:.0f} nm, length {gi['length_nm']:.0f} nm")


if __name__ == "__main__":
    main()
