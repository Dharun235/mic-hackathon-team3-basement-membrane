"""Test gap detection against synthetic membranes with known gaps."""

from bm.continuity import find_gaps
from bm.synthetic import make_membrane

PIXEL_SIZE_NM = 10.0
TRUE_GAPS_NM = [100.0, 300.0, 600.0]
TOLERANCE_NM = 30.0


def test_finds_correct_number_of_gaps():
    mask, _ = make_membrane(TRUE_GAPS_NM, pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    assert len(gaps) == len(TRUE_GAPS_NM), (
        f"Expected {len(TRUE_GAPS_NM)} gaps, found {len(gaps)}"
    )


def test_gap_lengths_within_tolerance():
    mask, _ = make_membrane(TRUE_GAPS_NM, pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    detected = sorted(g["length_nm"] for g in gaps)
    expected = sorted(TRUE_GAPS_NM)
    for det, exp in zip(detected, expected):
        assert abs(det - exp) <= TOLERANCE_NM, (
            f"Gap length {det:.1f} nm not within {TOLERANCE_NM} nm of expected {exp:.1f} nm"
        )


def test_no_gaps_in_continuous_membrane():
    mask, _ = make_membrane([], pixel_size_nm=PIXEL_SIZE_NM, seed=42)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    assert len(gaps) == 0, f"Expected 0 gaps, found {len(gaps)}"
