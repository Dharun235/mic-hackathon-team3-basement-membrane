# Parts 4 and 5: interruptions, irregularities and morphological patterns

Owner: Vismayashhree (microscopist). Covers challenge goals 4 (interruptions and structural irregularities) and 5 (previously unrecognised morphological patterns), plus expert review of the segmentation masks.

All code here works on any binary basement-membrane mask (organisers' hand masks or model predictions) and reads the pixel size from each image's `.nxs` file, so every number is in nanometres or micrometres.

## Quick start

```bash
uv sync
uv run pytest -v                                        # 12 tests, all should pass

# Part 4 on the organisers' hand masks (*_Basal*.nxs)
uv run python scripts/run_part4.py data/raw/TEM_nxs_files

# Part 4 on model predictions (one .npy or .png per image, same name as the clean .nxs)
uv run python scripts/run_part4.py data/raw/TEM_nxs_files --masks <mask_folder> --out outputs/<run>/part4

# Part 5 (patterns), with or without Karol's thickness
uv run python scripts/run_part5.py --stretches outputs/<run>/part4/stretches.csv --out outputs/<run>/part5
uv run python scripts/run_part5.py --stretches outputs/<run>/part4/stretches.csv --shape-only \
    --exclude Os80_IIb_01,Os80_IIb_10,Os80_IIb_32,Os80_IIb_33 --out outputs/<run>/part5_shape
```

## Part 4: interruptions and irregularities

### Gap finder (`bm/continuity.py`, `find_gaps`)

1. Skeletonise the mask to a one-pixel centre line.
2. Merge small staircase fragments, fill small holes and remove short spurs (< 200 nm).
3. Find line ends and pair two ends only if they **point towards each other** (within 45°). This stops false gaps between neighbouring cells or parallel membranes.
4. Measure the gap from the **mask edge**, not the skeleton end (skeleton ends stop short and added about 45 nm to every gap).
5. Y-shaped branches are treated as branches, not breaks.

Checked on synthetic membranes (`bm/synthetic.py`, `scripts/show_synthetic.py`): gaps of 100, 300 and 600 nm are measured as 92, 290 and 591 nm; bulged and Y-shaped membranes give no false gaps.

### Irregularity per 1 µm stretch (`bm/irregularity.py`, `measure_segments`)

| Measure | Meaning |
|---|---|
| `waviness` | Path length / straight-line length of a smoothed centre line (1.0 = straight). Smoothing removes the pixel-staircase bias, which otherwise reads straight diagonal lines as 1.06–1.09 |
| `mask_width_mean_nm`, `mask_width_cv` | Width of the mask and its variation (from the distance transform; about 1 px low) |
| `n_bulges` | Places wider than 2 × the median width |
| `n_branch_points` | Junctions along the stretch |

Outputs in `outputs/<run>/part4/`: `gaps.csv` (one row per candidate gap), `stretches.csv` (one row per 1 µm stretch), `summary.csv` (one row per image).

### Expert check of gaps (`labels/gap_labels.csv`)

All 22 candidate gaps on the organisers' masks were checked by eye on the original micrographs: **11 real breaks, 7 unsure, 4 "not drawn"** (membrane visible but not traced). On the hand masks most "gaps" are untraced membrane, not breaks, so **every gap is reported as a candidate for expert review**.

## Part 5: morphological patterns (`bm/patterns.py`, `scripts/run_part5.py`)

Each 1 µm stretch is described by waviness, bulges and branch points (and, when available, Karol's grey-value thickness median and variation within 500 nm). Features are standardised, k-means is run for k = 3, 4, 5 and the best silhouette score is kept; an Isolation Forest flags the 5 % most unusual stretches. PCA is used only for the plot. Seed = 42, so runs repeat exactly.

### Results on the organisers' masks

- Shape only: **k = 4, silhouette 0.91**. Groups: straight thin barrier (235 stretches), branch zones (10), very wavy / folds (5), bulges (3, image 44). 13 outliers; the expert confirmed 9 of 12 checked crops (`labels/group_labels.csv`, `labels/group_names.csv`).
- With thickness (152 stretches, image 05 excluded as too coarse): k = 3, silhouette 0.61: smooth (73 nm), bulges + branches (41 nm, only 3 stretches, kept as an observation), wavy + branched (74 nm).

### Results on Dharun's v1 model masks (37 TEM images; 01, 10, 32, 33 excluded as too low magnification)

| Part | Result |
|---|---|
| Gaps | **87 candidate gaps over 676.6 µm = 0.13 per µm**. Reproduced exactly in two independent runs |
| Gap rate vs magnification | Low-magnification images (12–26 nm/px) give 0.2–0.6 gaps/µm, high magnification mostly 0–0.2, so low magnification adds false gaps |
| Thickness (Karol's method, grey values) | Per-image medians 47–113 nm, typical ~77 nm (only 13.8 % of positions passed quality checks) |
| Patterns, shape only | Smooth (896 stretches, 94 %), bulges (44), very wavy (17). The same kinds of groups as on the hand masks |
| Patterns with thickness | 5 groups, silhouette 0.34 (weak); thickness splits the straight group into thick (~108 nm) and thin (~57 nm) |

Caution: branch counts are much higher on model masks (wider masks catch junctions and spurs), and several stretches have waviness exactly 2.414, which points to small loops in the traced line rather than real folding.

## Expert review of the model masks

- `labels/NOTES_basement_membrane.md`: how to tell basement membrane from collagen and cell outlines, rule-outs, how to find it (air → epithelium, red blood cells → endothelium), what the model does well and badly, and training suggestions.
- Review of all 37 masks (ratings Good / Partial / Bad, red = not membrane, green = missed): `dharun_mask_review.zip`, shared with the team.
- Main finding: **good around capillaries** (03, 08, 20, 21, 22, 43), **bad in collagen-rich interstitium** (24, 25, 34, 42), where collagen fibres and cell-process outlines are marked. Masks find where the membrane is but are often too wide or offset, so thickness comes from grey values, not mask width.
- Suggested test images (keep out of training): 18, 21, 02, 08, 34, 40.

## Labelling tools

| Script | Purpose |
|---|---|
| `scripts/export_for_labelling.py` | Export all 53 images (46 TEM, 7 SBF-SEM) as contrast-stretched JPEGs plus the organisers' masks for the labelling pages |
| `scripts/scribbles_to_masks.py` | Convert the labelling-page zip into full-size labels: 1 membrane, 0 not membrane, 255 ignore |
| `scripts/context_to_classes.py` | Convert context labels (air, capillary lumen, red blood cell, epithelial, endothelial, other cell, nucleus, collagen, basement membrane) into class maps, 255 = ignore |

## Limitations

- Gaps are candidates. A break in a mask may be untraced membrane; confirm on the image.
- Pixel size limits everything below ~3 px: at 15.6 nm/px (image 05) a 30–60 nm membrane is only 2–4 px wide.
- Measured widths (~30–130 nm) are below the ~200 nm reported for adult human alveolar basement membrane, which may reflect species, annotation of the dense core only, or preparation.
- Pattern groups describe features of the masks; their biological meaning needs expert confirmation.
- No results yet for SBF-SEM (the v1 model found nothing there).

## How the work was done

Code was written with Claude (Claude Code), directed step by step. All biological judgements, labels and validation were made by a microscopist on the team: the gap labels, the pattern-group names, the review of the model masks and the rules in `labels/NOTES_basement_membrane.md`.

Data: [NOMAD challenge dataset](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ), CC BY 4.0, not stored in this repository.
