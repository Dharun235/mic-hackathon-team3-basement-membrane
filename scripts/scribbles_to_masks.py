"""Turn the labelling page's zip (bm_scribbles.zip) into full-size training
label maps, one PNG per image, in labels/bm_scribbles/.

Pixel values in the output:
    0   = not basement membrane (painted red, or whole image marked "no membrane")
    1   = basement membrane (painted green)
    255 = unlabelled -> IGNORE in the training loss

    python scripts/scribbles_to_masks.py ~/Downloads/bm_scribbles.zip labels/bm_scribbles

In PyTorch: nn.CrossEntropyLoss(ignore_index=255), or for a sigmoid model
mask the loss with (label != 255).
"""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

def main(zip_path, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(zip_path)
    info = json.loads(z.read("labels.json"))
    rows = []
    for r in info:
        name = f"scribbles/{r['id']}.png"
        lab = np.full((r["orig_h"], r["orig_w"]), 255, np.uint8)
        if r["status"] == "nobm":
            lab[:] = 0
        elif name in z.namelist():
            rgba = np.array(Image.open(io.BytesIO(z.read(name))).convert("RGBA"))
            a = rgba[..., 3] > 127
            small = np.full(a.shape, 255, np.uint8)
            small[a & (rgba[..., 1] > rgba[..., 0])] = 1   # green
            small[a & (rgba[..., 0] > rgba[..., 1])] = 0   # red
            lab = np.array(Image.fromarray(small).resize((r["orig_w"], r["orig_h"]), Image.NEAREST))
        else:
            continue
        Image.fromarray(lab).save(out / f"{r['id']}.png")
        rows.append({"id": r["id"], "kind": r["kind"], "pixel_size_nm": r["pixel_size_orig"],
                     "status": r["status"], "membrane_px": int((lab == 1).sum()),
                     "not_membrane_px": int((lab == 0).sum()), "note": r["note"]})
        print(r["id"], r["status"], rows[-1]["membrane_px"], rows[-1]["not_membrane_px"])
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} label maps written to {out}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
