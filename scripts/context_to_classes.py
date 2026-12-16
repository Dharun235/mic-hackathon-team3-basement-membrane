"""Convert context_labels.zip (from the context labelling page) into full-size
class maps, one PNG per image, in labels/context/.

Pixel values: 0..8 = classes in legend.json order minus one
(0 air, 1 capillary lumen, 2 red blood cell, 3 epithelial cell, 4 endothelial cell,
 5 other cell, 6 nucleus, 7 collagen/interstitium, 8 basement membrane),
255 = unlabelled (ignore in the loss).

    python scripts/context_to_classes.py ~/Downloads/context_labels.zip labels/context
"""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

def main(zip_path, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(zip_path)
    legend = json.loads(z.read("legend.json"))
    classes = sorted(legend.values(), key=lambda c: c["id"])
    pal = np.array([c["rgb"] for c in classes], float)
    info = json.loads(z.read("labels.json"))
    for r in info:
        name = f"scribbles/{r['id']}.png"
        if name not in z.namelist():
            continue
        rgba = np.array(Image.open(io.BytesIO(z.read(name))).convert("RGBA")).astype(float)
        lab = np.full(rgba.shape[:2], 255, np.uint8)
        on = rgba[..., 3] > 127
        d = ((rgba[on][:, None, :3] - pal[None]) ** 2).sum(-1)
        lab[on] = d.argmin(1).astype(np.uint8)
        full = Image.fromarray(lab).resize((r["orig_w"], r["orig_h"]), Image.NEAREST)
        full.save(out / f"{r['id']}.png")
        counts = {classes[k]["name"]: int((lab == k).sum()) for k in range(len(classes))}
        print(r["id"], {k: v for k, v in counts.items() if v})
    (out / "classes.json").write_text(json.dumps([c["name"] for c in classes], indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
