# Basement Membrane Segmentation and Quantification

Give it an electron micrograph of lung tissue. It finds the basement membrane, then measures its thickness, gaps and irregularities.

![From image to measurements](images/pipeline.gif)

**Team 3, Challenge 1.11, ML for Microscopy Hackathon 2026**

| Summary (PDF) | Video |
|---|---|
| _link to be added_ | _YouTube link to be added_ |

## Try it

You need [uv](https://docs.astral.sh/uv/). The trained model and two example images are included. A GPU is faster but not required.

```bash
git clone https://github.com/Dharun235/mic-hackathon-team3-basement-membrane.git
cd mic-hackathon-team3-basement-membrane
uv run python run.py examples --out my_results
```

**Input:** TEM images as `.nxs` files, or a folder of them. The pixel size is read from each file.

**Output:**

| File | What is in it |
|---|---|
| `overview.json` | The main numbers for all images together |
| `summary.csv` | One row per image: membrane length, thickness, gaps, waviness, bulges, branch points |
| `masks/`, `overlays/` | The membrane as a mask, and drawn in red on the image |
| `thickness_quality.csv` | Thickness in nm at each measured position |
| `gaps.csv`, `stretches.csv` | Each candidate gap, and the shape of each 1 µm stretch |
| `patterns/` | Groups of similar stretches, and unusual ones. Needs at least 30 stretches |

## How it works

1. **Find the membrane.** A network trained on kidney basement membrane ([FPW-DL](https://github.com/najafian-lab/fpw-dl-v1)) was fine-tuned on 6 lung TEM images with expert masks.
2. **Thickness.** The mask shows where to look. The width is measured between the two edges in the grey values of the image.
3. **Gaps and irregularities.** The centre line of the membrane is followed to find breaks, waviness, bulges and branches.
4. **Patterns.** Similar 1 µm stretches are grouped, and unusual ones are flagged.

## Results

All result files are in [results/](results).

**Finding the membrane,** on 3 test images that were not used for training:

| Image | Dice | IoU | clDice | Membrane found | Marks that are right |
|---|---|---|---|---|---|
| 38 | 0.478 | 0.314 | 0.593 | 98% | 43% |
| 44 | 0.766 | 0.620 | 0.911 | 91% | 91% |
| 46 | 0.691 | 0.528 | 0.809 | 88% | 75% |
| **Mean** | **0.645** | **0.488** | **0.771** | **93%** | **69%** |

![Model in red, expert in green](images/test.jpg)

**Measurements** on the images without an expert mask:

| | |
|---|---|
| Images | 33 (4 more are too zoomed out) |
| Membrane measured | 967 µm |
| Typical thickness | 78 nm (the middle half is 39 to 118 nm) |
| Candidate gaps | 87 (0.09 per µm) |
| Groups of similar stretches | 5, and 54 unusual stretches |

**Limits**

- There are only 3 test images. They were also used once to choose between two trained models.
- The model sometimes marks collagen or cell outlines as membrane.
- A gap can be membrane that the model missed, so every gap is a candidate for an expert to check.
- Images more zoomed out than 15 nm per pixel are unreliable and are left out of the totals.
- It works on TEM images. It does not work on SBF-SEM images yet.

## Train it yourself

Training needs an NVIDIA GPU. It took about 40 minutes on a free Kaggle T4.

```bash
uv run python scripts/download_data.py    # the full dataset, about 760 MB, into data/raw/
curl -L -o models/kidney/weights.h5 https://raw.githubusercontent.com/najafian-lab/fpw-dl-v1/main/model/weights.h5
uv run python src/train.py                # saves outputs/model.pt
uv run python src/predict.py --model outputs/model.pt --out-dir outputs/test   # scores it on the 3 test images
```

To use your new model, add `--model outputs/model.pt` to `run.py`.

## Data

[Lung electron micrographs from the challenge](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) by Sara Timm (Charité) and Christoph Koch (Humboldt University of Berlin), CC BY 4.0. The images in `examples/`, `images/` and `results/` come from it. Those in `images/` and `results/` were changed by adding our results.

## Contributors

| | Part |
|---|---|
| **Dharunkumar Senthilkumar** ([@Dharun235](https://github.com/Dharun235)) | Finding the membrane: detection and segmentation |
| **Karol Murgrabia** ([@karolus876](https://github.com/karolus876)) | Thickness |
| **Vismayashhree (Dr Dhanashree)** ([@VismayaShhree](https://github.com/VismayaShhree)) | Gaps, irregularities and patterns, and expert checks ([labels/](labels)) |

## Credits

- **Model:** [FPW-DL](https://github.com/najafian-lab/fpw-dl-v1) network and kidney weights, Najafian Lab, MIT.
- **Training code:** partly adapted from [MembraneAI](https://github.com/roanenicki/membraneai-mic-hackathon3), roanenicki, MIT. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- **Literature search:** [Valency](https://valency.io). Our searches found basement membrane methods for kidney but none for lung, so we started from a kidney network. They also pointed to ideas for SBF-SEM, such as [shape-based training](https://arxiv.org/abs/2510.27646) and [making TEM images look like SEM](https://arxiv.org/abs/2412.02858).
- **Code** was written with Claude Code. Expert labels and biological judgements were made by the microscopist on our team.
