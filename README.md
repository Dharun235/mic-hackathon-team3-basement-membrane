# Basement Membrane Segmentation and Quantification

Team 3, ML in Microscopy Hackathon 2026.

**Team:** Dharunkumar Senthilkumar, Karol Murgrabia, Vismayashhree (Dr Dhanashree)

## Challenge description

> **1.11. AI-Powered Basement Membrane Segmentation and Quantification** (Sara Timm, Charité; Christoph Koch, Humboldt University of Berlin)
>
> Develop a proof of concept for the automated segmentation of basement membranes in electron micrographs of human lung tissue, and for their morphological analysis. Beyond the segmentation we are particularly interested in quantifying structural features: **thickness, continuity, local interruptions and irregularities**.
>
> The goal is to develop an AI model that can:
>
> 1. reliably detect basement membranes,
> 2. segment them at pixel level,
> 3. quantify their thickness and continuity,
> 4. identify interruptions and structural irregularities, and
> 5. potentially discover previously unrecognised morphological patterns.
>
> **The central question:** can artificial intelligence learn not only to recognise basement membranes, but also to quantify their structural changes automatically and reveal new morphological patterns across different organs?
>
> **Input:** conventional transmission electron microscopy (TEM) images and three-dimensional serial block-face scanning electron microscopy (SBF-SEM) data of biological tissue, starting with human lung tissue.
>
> **Expected output:** automated segmentation of basement membranes and a quantitative analysis of their thickness, continuity and morphological features, potentially revealing patterns that have not been recognised before.
>
> **You do not need a background in biology or histology to take part.** The essential point is that the basement membrane is a thin, anatomically defined structure that can be identified in electron micrographs by its **location, shape and electron density**.

- **Dataset and biological background:** [NOMAD project](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ)
- **Contacts:** Sara Timm (sara.timm@charite.de), Christoph Koch (christoph.koch@hu-berlin.de)

## Get the data

```bash
python3 scripts/download_data.py
```

This downloads about 760 MB from [NOMAD](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) into `data/raw/`. The data is CC BY 4.0 and is not committed to git. Start with `data/raw/example_basallamina_v1.ipynb`.

## Segment

A network trained on kidney basement membrane ([FPW-DL](https://github.com/najafian-lab/fpw-dl-v1)) is fine-tuned on 6 annotated lung TEM images. Every image is first resampled to 8 nm per pixel using its own pixel size. An NVIDIA GPU is needed.

```bash
uv sync
curl -L --create-dirs --output-dir data/kidney --remote-name-all https://raw.githubusercontent.com/najafian-lab/fpw-dl-v1/main/model/{weights.h5,model.json}
uv run python src/train.py    # saves outputs/model.pt
uv run python src/predict.py  # saves outputs/masks/
```

`outputs/masks/` gets one boolean `<image>.npy` for each image without an expert mask, on the same pixel grid as `<image>.nxs`. A break in a mask is not always a real gap, because the model can miss membrane.

### How it was trained

1. **Start:** the FPW-DL network with its published kidney weights.
2. **Data:** 6 lung TEM images (05, 11, 17, 26, 28, 39) with the expert masks used as drawn, resampled to 8 nm per pixel.
3. **Input:** random 512 × 512 tiles, 70% placed on membrane, with flips, rotations, zoom, blur, noise and contrast changes.
4. **Training:** all layers, 40 epochs of 100 steps, 8 tiles per step, AdamW, learning rate 1e-4, loss = Dice + cross-entropy + clDice.
5. **Hardware:** one free Kaggle T4 GPU, about 40 minutes, then about 15 minutes to make the masks.

The test images were never used in training. They were used once to choose between two trained models (see below).

### Results

Trained on 05, 11, 17, 26, 28 and 39. Scored on the other three annotated TEM images:

| Image | Dice | IoU | clDice | Membrane found | Marks that are right |
|---|---|---|---|---|---|
| 38 | 0.478 | 0.314 | 0.593 | 98% | 43% |
| 44 | 0.766 | 0.620 | 0.911 | 91% | 91% |
| 46 | 0.691 | 0.528 | 0.809 | 88% | 75% |
| **Mean** | **0.645** | **0.488** | **0.771** | **93%** | **69%** |

The last two columns are measured along the centre line. Limits: only three test images, the model fails on SBF-SEM (Dice 0), and it is unreliable on zoomed-out TEM images (01, 10, 32, 33).

**A second training round did not help.** Vismayashhree reviewed the model's masks, and we added the reviewed marks on 24, 25 and 42 to the training data (`--reviewed-masks`). The mean Dice on the same three test images fell from 0.645 to 0.625, and clDice from 0.771 to 0.765, so we kept the first model. The test images were therefore scored twice.

### How we used Valency

We searched the literature with the [Valency](https://valency.io) MCP server inside Claude Code. It guided two decisions:

1. **Which model to start from.** We searched for basement membrane segmentation in electron micrographs. The methods we found were for kidney ([example](https://pubmed.ncbi.nlm.nih.gov/31019546/)), and none were for lung. So we fine-tuned a kidney network instead of training from scratch.
2. **What to try for SBF-SEM.** Our model fails there, so we searched for ways to learn shape instead of image texture. Two ideas fit: pre-training on synthetic tubes with random textures ([VessShape](https://arxiv.org/abs/2510.27646)) and randomising the look of the training images ([Ouyang et al.](https://arxiv.org/abs/2111.12525)). We have not tested either yet.

### Credits

- Network and kidney weights: [FPW-DL](https://github.com/najafian-lab/fpw-dl-v1), MIT, Najafian Lab
- Loss, tile sampling and training loop: adapted from [MembraneAI](https://github.com/roanenicki/membraneai-mic-hackathon3), MIT, roanenicki

## Measure

These steps run on a normal computer, without a GPU. They work on the model masks, or on the organisers' masks if `--masks` is left out.

```bash
uv run python thickness/measure_tem_thickness.py data/raw --masks outputs/masks --output outputs/part3
uv run python scripts/run_part4.py --masks outputs/masks --out outputs/part4
uv run python scripts/run_part5.py --stretches outputs/part4/stretches.csv --thickness outputs/part3/thickness_quality.csv \
    --exclude Os80_IIb_01,Os80_IIb_10,Os80_IIb_32,Os80_IIb_33 --out outputs/part5
```

1. **Thickness** (Karol): the distance between the two edges of the membrane, read from the grey values of the image. The mask only says where to look. It also saves images that show where each width was measured. See [thickness/README.md](thickness/README.md).
2. **Gaps and irregularities** (Vismayashhree): candidate breaks, waviness, bulges and branch points.
3. **Patterns** (Vismayashhree): groups of similar 1 µm stretches, and unusual stretches. Add `--shape-only` to leave thickness out.

The four excluded images are too zoomed out. Details, results and the expert review of the masks are in [docs/PARTS_4_5.md](docs/PARTS_4_5.md).

## Contribute

The segmentation code is on `membrane-seg`. Work there, then open a pull request to bring it into `main`, which is protected:

```bash
git switch membrane-seg && git pull
# edit and commit
git push
gh pr create --base main --head membrane-seg
```

Merge with a merge commit, not squash, and keep `membrane-seg` afterwards.

Code practices and dataset pitfalls are in [CLAUDE.md](CLAUDE.md).

Global kickoff - https://www.youtube.com/live/7uA6rCvJR_M