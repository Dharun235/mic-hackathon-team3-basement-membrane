"""Segmentation metrics for thin structures."""

import numpy as np
from skimage.morphology import skeletonize


def segmentation_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Dice, IoU and clDice of two boolean masks. `true` must not be empty."""
    overlap = (pred & true).sum()
    pred_line, true_line = skeletonize(pred), skeletonize(true)
    # Share of the predicted centre line inside the true mask, and the reverse.
    precision = true[pred_line].mean() if pred_line.any() else 0.0
    recall = pred[true_line].mean()
    return {
        "dice": float(2 * overlap / (pred.sum() + true.sum())),
        "iou": float(overlap / (pred | true).sum()),
        "line_precision": float(precision),
        "line_recall": float(recall),
        "cldice": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
    }
