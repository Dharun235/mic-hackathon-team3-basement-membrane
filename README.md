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

## Contribute

We use two branches. Work on `main2`, then open a pull request to bring it into `main`, which is protected:

```bash
git switch main2 && git pull
# edit and commit
git push
gh pr create --base main --head main2
```

Merge with a merge commit, not squash, and keep `main2` afterwards.

Code practices and dataset pitfalls are in [CLAUDE.md](CLAUDE.md).

Google drive - https://drive.google.com/drive/folders/0AGrRedcEYMh3Uk9PVA

Hackathon problems - https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989

Global kickoff - https://www.youtube.com/live/7uA6rCvJR_M