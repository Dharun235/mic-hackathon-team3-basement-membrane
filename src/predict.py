"""Mask the images that have no expert mask, and score the model on the test images.

python src/predict.py  writes outputs/masks/

<image>.npy          boolean mask on the pixel grid of <image>.nxs
<image>_overlay.jpg  model in red, expert in green
scores.json          scores of the test images
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from skimage.io import imsave
from skimage.segmentation import find_boundaries
from skimage.transform import resize

from clean import remove_specks
from data import RAW_DIR, clean_paths, load_image, load_mask, mask_paths, rescale
from kidney_net import KIDNEY_DIR, KidneyNet, normalize
from metrics import segmentation_metrics
from train import MODEL_PATH, PIXEL_SIZE_NM, TEST, TILE_PX, TRAIN


def tile_starts(length: int) -> list[int]:
    """Start positions of half-overlapping tiles that cover `length` exactly."""
    return [*range(0, length - TILE_PX, TILE_PX // 2), length - TILE_PX]


@torch.no_grad()
def predict(model: KidneyNet, image: np.ndarray, pixel_size_nm: float) -> np.ndarray:
    """Return the membrane mask on the pixel grid of `image`."""
    resampled = normalize(rescale(image, pixel_size_nm / PIXEL_SIZE_NM))
    height, width = resampled.shape
    resampled = np.pad(resampled, [(0, max(0, TILE_PX - n)) for n in resampled.shape], mode="reflect")
    window = np.sin(np.linspace(0, np.pi, TILE_PX + 2)[1:-1]) ** 2 + 1e-3  # tiles fade out at their edges
    window = np.outer(window, window).astype(np.float32)
    total, weight = np.zeros_like(resampled), np.zeros_like(resampled)
    for top in tile_starts(resampled.shape[0]):
        for left in tile_starts(resampled.shape[1]):
            tile = (slice(top, top + TILE_PX), slice(left, left + TILE_PX))
            x = torch.from_numpy(resampled[tile])[None, None].cuda()
            # Average over the tile and its two mirror images.
            views = [model(x), model(x.flip(-1)).flip(-1), model(x.flip(-2)).flip(-2)]
            total[tile] += torch.stack(views).sigmoid().mean(0)[0, 0].cpu().numpy() * window
            weight[tile] += window
    probability = resize((total / weight)[:height, :width], image.shape, order=1)
    return remove_specks(probability > 0.5, pixel_size_nm)


def save_overlay(path: Path, image: np.ndarray, pred: np.ndarray, true: np.ndarray | None) -> None:
    overlay = np.repeat((image * 255).astype(np.uint8)[..., None], 3, axis=2)
    if true is not None:
        overlay[find_boundaries(true)] = (0, 255, 0)
    overlay[find_boundaries(pred)] = (255, 0, 0)
    imsave(path, overlay, check_contrast=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--kidney-dir", type=Path, default=KIDNEY_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--out-dir", type=Path, default=MODEL_PATH.parent / "masks")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = KidneyNet(args.kidney_dir)
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.cuda().eval()

    images = clean_paths("TEM", args.raw_dir) | clean_paths("SEM", args.raw_dir)
    masks = mask_paths("TEM", args.raw_dir) | mask_paths("SEM", args.raw_dir)
    scores = {}
    for name in [n for n in images if n not in TRAIN]:
        true = load_mask(masks[name]) if name in masks else None
        image, pixel_size_nm = load_image(images[name])
        pred = predict(model, image, pixel_size_nm)
        save_overlay(args.out_dir / f"{name}_overlay.jpg", image, pred, true)
        if true is not None:
            scores[name] = segmentation_metrics(pred, true)
            print(name, {k: round(v, 3) for k, v in scores[name].items()}, flush=True)
        elif pred.any():
            np.save(args.out_dir / f"{name}.npy", pred)
        else:
            print(name, "model found nothing, no mask saved", flush=True)

    mean = {k: float(np.mean([scores[n][k] for n in TEST])) for k in scores[TEST[0]]}
    print("mean of the TEM test images", {k: round(v, 3) for k, v in mean.items()})
    (args.out_dir / "scores.json").write_text(json.dumps({"tem_mean": mean, "per_image": scores}, indent=2))


if __name__ == "__main__":
    main()
