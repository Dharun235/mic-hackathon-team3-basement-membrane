"""Fine-tune the kidney basement-membrane network on 6 annotated lung TEM images.

python src/train.py  saves outputs/model.pt

With --reviewed-masks, the model marks that a microscopist judged on REVIEWED are added to the training data.

The tile sampling and training loop are adapted from
https://github.com/roanenicki/membraneai-mic-hackathon3 (MIT, Copyright (c) 2026 roanenicki)
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data import RAW_DIR, clean_paths, load_image, load_mask, mask_paths, rescale
from kidney_net import KIDNEY_DIR, KidneyNet, normalize
from losses import membrane_loss
from review import IGNORE, review_labels

# 05, 11 and 17 show the same tissue, so they stay on the same side of the split.
TRAIN = [f"Os80_IIb_{n}" for n in ("05", "11", "17", "26", "28", "39")]
TEST = [f"Os80_IIb_{n}" for n in ("38", "44", "46")]
# None of these shows the same tissue as a test image. Many of the other reviewed images do.
REVIEWED = [f"Os80_IIb_{n}" for n in ("24", "25", "42")]
PIXEL_SIZE_NM = 8.0  # every image is resampled to this
COARSEST_NM = 26.0  # the most zoomed-out image in the dataset
TILE_PX = 512
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
EPOCHS_WITHOUT_CLDICE = 3
SEED = 0
MODEL_PATH = Path(__file__).resolve().parents[1] / "outputs" / "model.pt"


class Tiles(Dataset):
    """Random augmented tiles. 70% of them are placed on membrane, or on any judged mark of a reviewed image."""

    def __init__(self, pairs: list[tuple[np.ndarray, np.ndarray]], length: int):
        self.items = [
            (image, label, np.argwhere(label != IGNORE if (label == IGNORE).any() else label)) for image, label in pairs
        ]
        self.length = length
        self.rng = np.random.default_rng(SEED)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.rng.integers(1 << 31) + i)
        image, mask, membrane = self.items[rng.integers(len(self.items))]
        last = np.array(image.shape) - TILE_PX
        if rng.random() < 0.7:
            centre = membrane[rng.integers(len(membrane))]
            shift = [rng.integers(-TILE_PX // 4, TILE_PX // 4 + 1) for _ in range(2)]
            top, left = np.clip(centre - TILE_PX // 2 + shift, 0, last)
        else:
            top, left = (rng.integers(0, n + 1) for n in last)
        tile = (slice(top, top + TILE_PX), slice(left, left + TILE_PX))
        turns = rng.integers(4)
        image, mask = np.rot90(image[tile], turns), np.rot90(mask[tile], turns)
        if rng.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        image = image * rng.uniform(0.8, 1.25) + rng.uniform(-0.3, 0.3)
        if rng.random() < 0.3:
            image = image + rng.normal(0, rng.uniform(0.02, 0.15), image.shape)
        return zoom_and_blur(*(torch.from_numpy(a.astype(np.float32))[None] for a in (image, mask)))


def zoom_and_blur(image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly zoom, and imitate the blur of an image taken at a coarser pixel size."""
    if torch.rand(1) < 0.5:
        zoom = float(torch.empty(1).uniform_(0.75, 1.33))
        grid = F.affine_grid(torch.tensor([[[zoom, 0, 0], [0, zoom, 0]]]), (1, *image.shape), align_corners=False)
        image = F.grid_sample(image[None], grid, padding_mode="reflection", align_corners=False)[0]
        mask = F.grid_sample(mask[None], grid, "nearest", padding_mode="reflection", align_corners=False)[0]
    if torch.rand(1) < 0.3:
        coarse_nm = float(torch.empty(1).uniform_(PIXEL_SIZE_NM, COARSEST_NM))
        small = F.interpolate(image[None], size=round(TILE_PX * PIXEL_SIZE_NM / coarse_nm), mode="area")
        image = F.interpolate(small, size=TILE_PX, mode="bilinear", align_corners=False)[0]
    return image, mask


def load_pair(image_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the normalised image and its expert mask, both at PIXEL_SIZE_NM."""
    image, pixel_size_nm = load_image(image_path)
    factor = pixel_size_nm / PIXEL_SIZE_NM
    return normalize(rescale(image, factor)), rescale(load_mask(mask_path), factor)


def load_reviewed(image_path: Path, masks_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the normalised image and the labels from its review, both at PIXEL_SIZE_NM."""
    image, pixel_size_nm = load_image(image_path)
    labels = review_labels(np.load(masks_dir / f"{image_path.stem}.npy"), image_path.stem)
    factor = pixel_size_nm / PIXEL_SIZE_NM
    small = np.where(rescale(labels != IGNORE, factor), rescale(labels == 1, factor), IGNORE)
    return normalize(rescale(image, factor)), small.astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--kidney-dir", type=Path, default=KIDNEY_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="where to save the trained model")
    parser.add_argument("--reviewed-masks", type=Path, help="folder with the reviewed model masks")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps", type=int, default=100, help="per epoch")
    args = parser.parse_args()

    images, masks = clean_paths("TEM", args.raw_dir), mask_paths("TEM", args.raw_dir)
    assert set(masks) == {*TRAIN, *TEST}
    pairs = [load_pair(images[name], masks[name]) for name in TRAIN]
    if args.reviewed_masks:
        pairs += [load_reviewed(images[name], args.reviewed_masks) for name in REVIEWED]

    torch.manual_seed(SEED)
    model = KidneyNet(args.kidney_dir)
    model.load_kidney_weights(args.kidney_dir)
    model.cuda().train()
    tiles = Tiles(pairs, args.steps * BATCH_SIZE)
    loader = DataLoader(tiles, BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, total_steps=args.epochs * args.steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda")
    # The length is fixed and the last model is kept, so the test images choose nothing.
    for epoch in range(args.epochs):
        total = 0.0
        for image, mask in loader:
            with torch.autocast("cuda"):
                logits = model(image.cuda())
            loss = membrane_loss(logits.float(), mask.cuda(), use_cldice=epoch >= EPOCHS_WITHOUT_CLDICE)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{args.epochs} loss {total / args.steps:.5f}", flush=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.model)


if __name__ == "__main__":
    main()
