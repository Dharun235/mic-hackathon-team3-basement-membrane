"""Turn a microscopist's review of model masks into training labels.

labels/review_boxes.csv holds boxes in pixels of the clean image. Model marks inside a "not_membrane" box are
wrong, everything inside an "ignore" box is unsure, and all other model marks on a reviewed image are membrane.
"""

import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

BOXES_PATH = Path(__file__).resolve().parents[1] / "labels" / "review_boxes.csv"
IGNORE = 255
MIN_LINE_PX = 3000  # a mark with this much approved area outside the boxes is a membrane line


def review_labels(mask: np.ndarray, name: str, boxes_path: Path = BOXES_PATH) -> np.ndarray:
    """Return 1 = membrane, 0 = wrong mark, IGNORE = not judged, including membrane the model may have missed."""
    wrong, unsure = np.zeros_like(mask), np.zeros_like(mask)
    with open(boxes_path) as f:
        for box in csv.DictReader(f):
            if box["image"] == name:
                area = (slice(int(box["y0"]), int(box["y1"])), slice(int(box["x0"]), int(box["x1"])))
                (wrong if box["type"] == "not_membrane" else unsure)[area] = True
    approved = mask & ~wrong & ~unsure
    labels = np.full(mask.shape, IGNORE, np.uint8)
    labels[approved] = 1
    # Some boxes clip the corner of a good line. That corner stays IGNORE instead of becoming a wrong mark.
    pieces, n = ndi.label(mask, np.ones((3, 3)))
    is_line = np.bincount(pieces[approved], minlength=n + 1) >= MIN_LINE_PX
    labels[mask & wrong & ~unsure & ~is_line[pieces]] = 0
    return labels
