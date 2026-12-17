# Task 3 · Basement membrane thickness

Place `measure_tem_thickness.py` and `membrane_measurements.py` together in the repository root. Use the versions in this bundle as the canonical copies. The scripts are based on Karol’s latest notebook upload. The thickness method is unchanged, with a batch input path for Dharun’s predictions.

## Run one model

With Python 3.11 or newer, install the Task 3 dependencies if they are missing from your environment.

```bash
python -m pip install -r requirements-task3.txt
python measure_tem_thickness.py data/raw/TEM_nxs_files \
  --masks predictions/model_name \
  --output outputs/model_name/part3
```

Use a separate mask folder and output directory for each model. Supply one 2-D binary NumPy or PNG mask per image. The exact stem must match the clean NeXus image, for example `Os80_IIb_11.npy` and `Os80_IIb_11.nxs`. Use masks already on the clean image’s zero-based row and column grid. If model inference resized, cropped, or padded the image, restore the mask to this grid in the model’s export step. Matching dimensions alone cannot establish registration. Keep visualization overlays outside the mask folder.

The batch checks binary values, exact ID, image shape, and square calibration from both NeXus axes. It reads the grayscale image from the clean NeXus file. Use `--tiff-folder data/raw/TEM_TIF_files` to verify the matching TIFF crop pixel for pixel and measure on that crop. The challenge root `data/raw` is also accepted as the positional argument. Without `--masks`, the original annotated TEM workflow uses the matching TIFFs.

To record a deliberate exclusion, repeat `--exclude-image IMAGE_ID` for the relevant run. There are no exclusions tied to the old model. Use `--no-overlays` for a table-only run. Invalid or missing inputs are reported per image and the batch continues. A batch with zero usable images exits with status 1.

## Outputs for the combined pipeline

| File | Use |
| --- | --- |
| `thickness_per_position.csv` | Exact schema `image,row,col,thickness_nm`. |
| `thickness_quality.csv` | The same accepted points with `arm_id`, `bulge_flag`, `coarse_sampling`, calibration and edge contrast. TIFF coordinates are populated when using TIFFs. Pass this CSV to Part 5 for the same model run. |
| `image_summary.csv` | Accepted and skipped centreline position counts, branch-arm counts and flag counts per processed image. Skipped positions are total skeleton pixels minus accepted profiles. |
| `skipped_images.csv` | Images excluded or rejected, with the reason. |
| `overlays/` | Grayscale QC images with sampled profile lines. Orange lines flag possible local thickening. |

Use Vismayashree’s Part 4 gap counts and the same model’s Part 4 stretch table for Part 5. Point Part 5’s thickness input at `thickness_quality.csv`. In the Part 5 runner with a `--thickness` option, the argument is `--thickness outputs/model_name/part3/thickness_quality.csv`.

The mask locates the centreline. Thickness comes from opposite grayscale edges on the normal to each branch arm. The algorithm skips ambiguous junctions and weak edge profiles. The coarse flag is a rule of thumb for pixel sizes of at least 10 nm or widths under three pixels. Keep flagged points in the quality table and exclude them from the Part 5 join, including all accepted points from image 05 if run. Arm measurements near a branch describe the individual arms and exclude the junction area. Differences based on only a few stretches remain descriptive.

## Handoff checks

The clean-NeXus run reproduced 27,991 thickness records and their quality flags across 33 earlier prediction masks. The existing Part 4 stretch table and new Task 3 quality CSV reproduced the same Part 5 cluster table, with 743 successful joins. A mixed-input run tested binary PNG, TIFF verification, and continued processing after missing, empty, and shape-mismatched inputs. All measured profiles from annotated image 05 were correctly flagged as coarse. These checks used the earlier predictions, before Dharun’s retraining.
