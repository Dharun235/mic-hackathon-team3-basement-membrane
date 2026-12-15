"""Detect gaps in a binary membrane mask."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from skimage.morphology import skeletonize


def _endpoints(skel: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Return (N, 2) array of [row, col] skeleton endpoint coordinates."""
    kernel = np.ones((3, 3), dtype=int)
    neighbour_count = ndimage.convolve(skel.astype(int), kernel, mode="constant") - skel.astype(int)
    pts = np.argwhere(skel & (neighbour_count == 1))
    return pts


def _trace_gap_length(
    mask: NDArray[np.uint8], r1: int, c1: int, r2: int, c2: int,
) -> float:
    """Measure gap in pixels by sampling the mask along the line between endpoints."""
    dr = r2 - r1
    dc = c2 - c1
    length = np.sqrt(dr**2 + dc**2)
    if length < 1:
        return 0.0
    n_samples = int(length * 3) + 2
    ts = np.linspace(0.0, 1.0, n_samples)
    rows = np.clip(np.round(r1 + dr * ts).astype(int), 0, mask.shape[0] - 1)
    cols = np.clip(np.round(c1 + dc * ts).astype(int), 0, mask.shape[1] - 1)
    values = mask[rows, cols]
    zero_idx = np.where(values == 0)[0]
    if len(zero_idx) == 0:
        return 0.0
    first, last = zero_idx[0], zero_idx[-1]
    return float(np.sqrt(
        (rows[last] - rows[first]) ** 2 + (cols[last] - cols[first]) ** 2
    ))


def find_gaps(
    mask: NDArray[np.uint8],
    pixel_size_nm: float,
    max_gap_nm: float = 2000.0,
) -> list[dict[str, float]]:
    """Find gaps in a membrane mask.

    Parameters
    ----------
    mask : ndarray of uint8, shape (H, W)
        Binary mask (1 = membrane).
    pixel_size_nm : float
        Pixel size in nm.
    max_gap_nm : float
        Ignore endpoint pairs farther apart than this.

    Returns
    -------
    gaps : list of dict
        Each dict has ``length_nm``, ``mid_row``, ``mid_col`` (pixel coords).
    """
    skel = skeletonize(mask > 0)

    # Dilate skeleton by 1 px to merge staircase fragmentation artifacts,
    # then label the merged regions and map back to original skeleton pixels.
    dilated = ndimage.binary_dilation(skel, structure=np.ones((3, 3), dtype=bool))
    group_labels, n_groups = ndimage.label(dilated)
    skel_labels = group_labels * skel

    if n_groups < 2:
        return []

    piece_endpoints: dict[int, NDArray[np.intp]] = {}
    for gid in range(1, n_groups + 1):
        component = skel_labels == gid
        pts = _endpoints(component)
        if len(pts) > 0:
            piece_endpoints[gid] = pts

    max_gap_px = max_gap_nm / pixel_size_nm
    candidates: list[tuple[float, int, int, int, int]] = []

    label_ids = sorted(piece_endpoints.keys())
    for i, id_a in enumerate(label_ids):
        for id_b in label_ids[i + 1 :]:
            pts_a = piece_endpoints[id_a]
            pts_b = piece_endpoints[id_b]
            for pa in pts_a:
                for pb in pts_b:
                    dist_px = np.sqrt(float((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2))
                    if dist_px <= max_gap_px:
                        candidates.append((dist_px, pa[0], pa[1], pb[0], pb[1]))

    candidates.sort(key=lambda c: c[0])

    used_endpoints: set[tuple[int, int]] = set()
    gaps: list[dict[str, float]] = []

    for dist_px, r1, c1, r2, c2 in candidates:
        ep_a = (int(r1), int(c1))
        ep_b = (int(r2), int(c2))
        if ep_a in used_endpoints or ep_b in used_endpoints:
            continue
        used_endpoints.add(ep_a)
        used_endpoints.add(ep_b)
        gap_px = _trace_gap_length(mask, int(r1), int(c1), int(r2), int(c2))
        gaps.append({
            "length_nm": gap_px * pixel_size_nm,
            "mid_row": (r1 + r2) / 2.0,
            "mid_col": (c1 + c2) / 2.0,
        })

    gaps.sort(key=lambda g: g["mid_col"])
    return gaps
