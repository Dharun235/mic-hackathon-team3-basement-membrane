"""Synthetic basement-membrane masks with known geometry for testing."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def make_membrane(
    gaps_nm: list[float],
    pixel_size_nm: float = 10.0,
    seed: int = 0,
    thickness_nm: float = 60.0,
    image_width_nm: float = 5000.0,
    image_height_nm: float = 2000.0,
) -> tuple[
    NDArray[np.uint8],
    list[dict[str, float]],
]:
    """Return a binary mask of a gently curved band with gaps.

    Parameters
    ----------
    gaps_nm : list[float]
        Lengths of gaps to cut into the membrane, in nm.
    pixel_size_nm : float
        Size of one pixel in nm.
    seed : int
        RNG seed for reproducibility.
    thickness_nm : float
        Membrane thickness in nm.
    image_width_nm, image_height_nm : float
        Canvas size in nm.

    Returns
    -------
    mask : ndarray of uint8, shape (H, W)
        Binary mask (1 = membrane, 0 = background).
    gap_info : list of dict
        Each dict has keys ``start_nm``, ``length_nm`` giving the gap's
        position along the centreline arc-length and its true length.
    """
    rng = np.random.default_rng(seed)

    w_px = int(round(image_width_nm / pixel_size_nm))
    h_px = int(round(image_height_nm / pixel_size_nm))
    half_thick_px = thickness_nm / (2.0 * pixel_size_nm)

    xs = np.arange(w_px)

    n_modes = 4
    amplitudes = rng.uniform(30, 80, size=n_modes) / pixel_size_nm
    periods = rng.uniform(w_px * 0.4, w_px * 1.2, size=n_modes)
    phases = rng.uniform(0, 2 * np.pi, size=n_modes)

    centreline_y = np.full(w_px, h_px / 2.0)
    for a, p, ph in zip(amplitudes, periods, phases):
        centreline_y += a * np.sin(2 * np.pi * xs / p + ph)

    dx = np.ones(w_px) * pixel_size_nm
    dy = np.diff(centreline_y, prepend=centreline_y[0]) * pixel_size_nm
    arc_step = np.sqrt(dx**2 + dy**2)
    arc_length = np.cumsum(arc_step)

    total_gap = sum(gaps_nm)
    total_arc = arc_length[-1]
    available = total_arc - total_gap
    n_gaps = len(gaps_nm)
    segment_len = available / (n_gaps + 1)

    gap_info: list[dict[str, float]] = []
    gap_mask_1d = np.ones(w_px, dtype=bool)

    cursor_nm = 0.0
    for g_nm in gaps_nm:
        cursor_nm += segment_len
        start_nm = cursor_nm
        end_nm = start_nm + g_nm

        in_gap = (arc_length >= start_nm) & (arc_length < end_nm)
        gap_mask_1d[in_gap] = False

        gap_info.append({"start_nm": float(start_nm), "length_nm": float(g_nm)})
        cursor_nm = end_nm

    ys = np.arange(h_px)[:, None]
    dist = np.abs(ys - centreline_y[None, :])
    mask = (dist <= half_thick_px).astype(np.uint8)

    mask[:, ~gap_mask_1d] = 0

    return mask, gap_info


def make_parallel_membranes(
    gaps_top_nm: list[float],
    gaps_bottom_nm: list[float],
    separation_nm: float = 1000.0,
    pixel_size_nm: float = 10.0,
    seed: int = 0,
    thickness_nm: float = 60.0,
    image_width_nm: float = 5000.0,
) -> tuple[NDArray[np.uint8], list[dict[str, float]], list[dict[str, float]]]:
    """Two parallel wavy membranes on one canvas, each with its own gaps."""
    rng = np.random.default_rng(seed)

    w_px = int(round(image_width_nm / pixel_size_nm))
    margin_nm = 400.0
    image_height_nm = 2 * margin_nm + separation_nm + 2 * thickness_nm
    h_px = int(round(image_height_nm / pixel_size_nm))
    half_thick_px = thickness_nm / (2.0 * pixel_size_nm)

    xs = np.arange(w_px)
    mask = np.zeros((h_px, w_px), dtype=np.uint8)

    top_center_px = margin_nm / pixel_size_nm
    bottom_center_px = top_center_px + separation_nm / pixel_size_nm

    all_gap_info: list[list[dict[str, float]]] = []

    for center_px, gaps_nm in [
        (top_center_px, gaps_top_nm),
        (bottom_center_px, gaps_bottom_nm),
    ]:
        n_modes = 4
        amplitudes = rng.uniform(10, 40, size=n_modes) / pixel_size_nm
        periods = rng.uniform(w_px * 0.4, w_px * 1.2, size=n_modes)
        phases = rng.uniform(0, 2 * np.pi, size=n_modes)

        centreline_y = np.full(w_px, center_px)
        for a, p, ph in zip(amplitudes, periods, phases):
            centreline_y += a * np.sin(2 * np.pi * xs / p + ph)

        dx = np.ones(w_px) * pixel_size_nm
        dy = np.diff(centreline_y, prepend=centreline_y[0]) * pixel_size_nm
        arc_step = np.sqrt(dx**2 + dy**2)
        arc_length = np.cumsum(arc_step)

        total_gap = sum(gaps_nm)
        available = arc_length[-1] - total_gap
        n_gaps = len(gaps_nm)
        segment_len = available / (n_gaps + 1) if n_gaps > 0 else available

        gap_info: list[dict[str, float]] = []
        gap_mask_1d = np.ones(w_px, dtype=bool)

        cursor_nm = 0.0
        for g_nm in gaps_nm:
            cursor_nm += segment_len
            start_nm = cursor_nm
            in_gap = (arc_length >= start_nm) & (arc_length < start_nm + g_nm)
            gap_mask_1d[in_gap] = False
            gap_info.append({"start_nm": float(start_nm), "length_nm": float(g_nm)})
            cursor_nm = start_nm + g_nm

        all_gap_info.append(gap_info)

        ys = np.arange(h_px)[:, None]
        dist = np.abs(ys - centreline_y[None, :])
        band = (dist <= half_thick_px).astype(np.uint8)
        band[:, ~gap_mask_1d] = 0
        mask = np.maximum(mask, band)

    return mask, all_gap_info[0], all_gap_info[1]
