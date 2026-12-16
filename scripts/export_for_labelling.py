"""Export every raw image (TEM + SBF-SEM) as a contrast-stretched JPEG for the
background/membrane labelling page, plus the organisers' mask as a transparent
overlay where one exists.

    python scripts/export_for_labelling.py data/raw outputs/labelling
"""
import json, sys
from pathlib import Path
import h5py, numpy as np
from PIL import Image

LONG_EDGE = 1536
IMG = "entry1/measurement/event1/image1/image_2d"
MASK = "entry1/measurement/event2/image1/image_2d/real"

def stretch(a):
    lo, hi = np.percentile(a, [0.5, 99.5])
    return (np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)

def main(raw, out):
    raw, out = Path(raw), Path(out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(exist_ok=True)
    files = sorted((raw / "TEM_nxs_files").glob("*.nxs")) + sorted((raw / "SEM_nxs_files").glob("*.nxs"))
    clean = [p for p in files if "_Basal" not in p.name]
    masks = {p.name.split("_Basal")[0]: p for p in files if "_Basal" in p.name}
    index = []
    for p in clean:
        with h5py.File(p) as f:
            a = f[IMG + "/real"][()].astype(np.float32)
            ax = f[IMG + "/axis_i"][()]
        px = float(ax[1] - ax[0])
        if px < 1:  # SBF-SEM axis is in micrometres
            px *= 1000
        h, w = a.shape
        s = LONG_EDGE / max(h, w)
        nh, nw = round(h * s), round(w * s)
        Image.fromarray(stretch(a)).resize((nw, nh), Image.LANCZOS).save(out / "img" / f"{p.stem}.jpg", quality=88)
        has_gt = p.stem in masks
        if has_gt:
            with h5py.File(masks[p.stem]) as f:
                m = f[MASK][()] > 0
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 0
            rgba = np.zeros((nh, nw, 4), np.uint8)
            rgba[m] = (0, 200, 255, 255)
            Image.fromarray(rgba).save(out / "gt" / f"{p.stem}.png")
        index.append({"id": p.stem, "kind": "TEM" if "Os80" in p.stem else "SBF-SEM",
                      "orig_w": w, "orig_h": h, "w": nw, "h": nh,
                      "pixel_size_orig": px, "pixel_size_display": px / s, "has_gt": has_gt})
        print(p.stem, w, h, round(px, 2), has_gt)
    (out / "index.json").write_text(json.dumps(index, indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
