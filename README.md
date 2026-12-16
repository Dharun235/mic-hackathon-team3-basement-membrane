# Basement Membrane Segmentation and Quantification

Team 3, ML in Microscopy Hackathon 2026.

**Team:** Dharunkumar Senthilkumar, Karol Murgrabia, Vismayashhree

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

The test images were never used in training or to choose a model.

### Results

Trained on 05, 11, 17, 26, 28 and 39. Scored once on the other three annotated TEM images:

| Image | Dice | IoU | clDice | Membrane found | Marks that are right |
|---|---|---|---|---|---|
| 38 | 0.478 | 0.314 | 0.593 | 98% | 43% |
| 44 | 0.766 | 0.620 | 0.911 | 91% | 91% |
| 46 | 0.691 | 0.528 | 0.809 | 88% | 75% |
| **Mean** | **0.645** | **0.488** | **0.771** | **93%** | **69%** |

The last two columns are measured along the centre line. Limits: only three test images, the model fails on SBF-SEM (Dice 0), and it is unreliable on zoomed-out TEM images (01, 10, 32, 33).

### Credits

- Network and kidney weights: [FPW-DL](https://github.com/najafian-lab/fpw-dl-v1), MIT, Najafian Lab
- Loss, tile sampling and training loop: adapted from [MembraneAI](https://github.com/roanenicki/membraneai-mic-hackathon3), MIT, roanenicki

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

Google drive - https://drive.google.com/drive/folders/0AGrRedcEYMh3Uk9PVA

Hackathon problems - https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989

Global kickoff - https://www.youtube.com/live/7uA6rCvJR_M