# CLAUDE.md

Proof of concept for the ML in Microscopy Hackathon 2026, Team 3: segment basement membranes in lung electron micrographs, then quantify thickness, continuity, interruptions and irregularities. See [README.md](README.md) for setup.

## Git workflow

- Use only two branches: `main` and `main2`. Don't create others.
- Never commit or push to `main`. Commit to `main2`, then open a pull request from `main2` to `main`.
- Run `git pull` on `main2` before working and before pushing, because the whole team shares it. Never force-push it.
- Merge PRs with a merge commit, not squash, and never delete `main2`. Squashing makes the two branches diverge.
- Keep commits small and on one topic. Commit messages are imperative and say why when it isn't obvious.
- Never commit data, model weights, generated outputs or secrets. `data/` and `outputs/` are gitignored.
- Clear notebook outputs before committing.

## Dataset facts

Checked against the files in `data/raw/`:

- Use the `.nxs` files. Image: `entry1/measurement/event1/image1/image_2d/real`. Mask: the same path under `event2`, with values 0 and 1. Reading them may need `import hdf5plugin`.
- Clean images: 46 TEM (2048 x 2048) and 7 SBF-SEM (4068 x 4638, rows x columns). Masks: 9 TEM and 1 SBF-SEM, in the files named `*_Basal*`. One is misspelled `Basallmina`.
- **Label leakage:** the image inside an annotated file has the annotation's tint burned in. Take only the mask from it, and take the image from the clean file with the same ID. The two share a pixel grid.
- **Pixel size varies per TEM image**, from 2.5 to 25.7 nm. The challenge page lists only 15.61 nm. Read it from `axis_i` in each file and check its `units` attribute: TEM uses nm, SBF-SEM uses um.
- The masks cover only about 1-4% of pixels, so pixel accuracy is meaningless. Report Dice or IoU, plus a boundary or centre-line metric.
- The masks were drawn by hand with a few brush widths. They show where the basal lamina is, not how thick it is. Measure thickness from the image, for example from grey-value profiles across the band.

## Code practices

- Python 3.11+, managed with `uv`. Add a dependency only when code needs it.
- Reusable code goes in modules and scripts. Notebooks are for exploration and figures.
- Use `pathlib`, type hints on public functions, and names that carry units (`thickness_nm`, `pixel_size_nm`).
- Split train and validation by image, never by patch from the same image. Fix and record random seeds.
- Test the measurement code on synthetic masks with known thickness and gaps.
- Look at overlays as well as metrics before claiming that a model works.
- Report only numbers produced by code in this repo. Never invent or estimate results.

## Working guidelines (Karpathy-inspired)

Adapted from [andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills) (MIT), which is based on Andrej Karpathy's observations about LLM coding mistakes. They favour caution over speed, so use judgment on trivial tasks.

### 1. Think before coding

Don't assume. Don't hide confusion. Surface tradeoffs.

- State assumptions explicitly. If uncertain, ask.
- If a request has several interpretations, present them instead of picking one silently.
- If a simpler approach exists, say so, and push back when warranted.

### 2. Simplicity first

Write the minimum code that solves the problem.

- No features beyond what was asked, and no abstractions for single-use code.
- No configurability that wasn't requested, and no error handling for impossible cases.
- If 200 lines could be 50, rewrite them.

### 3. Surgical changes

Touch only what you must. Clean up only your own mess.

- Don't improve or refactor adjacent code that isn't broken. Match the existing style.
- Remove imports, variables and functions that your change made unused.
- Mention unrelated dead code instead of deleting it.

### 4. Goal-driven execution

Define success criteria, then loop until they are verified.

- "Fix the bug" becomes "write a test that reproduces it, then make it pass".
- For multi-step work, state a brief plan with a check for each step.
