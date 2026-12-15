# Basement Membrane Segmentation and Quantification

Team 3, ML in Microscopy Hackathon 2026. Challenge 1.11 by Sara Timm (Charité) and Christoph Koch (HU Berlin).

**Goal:** segment basement membranes in electron micrographs (TEM and SBF-SEM) of human lung tissue, then measure their thickness, continuity, interruptions and irregularities.

**Team:** Dharunkumar Senthilkumar, Karol Murgrabia, Vismayashhree

## Get the data

```bash
python3 scripts/download_data.py
```

This downloads about 760 MB from [NOMAD](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) into `data/raw/`. The data is CC BY 4.0 and is not committed to git. Start with `data/raw/example_basallamina_v1.ipynb`.

## Contribute

`main` is protected, so all changes go through a pull request:

```bash
git switch main && git pull
git switch -c feat/short-name
git push -u origin feat/short-name
gh pr create
```

Code practices and dataset pitfalls are in [CLAUDE.md](CLAUDE.md).
