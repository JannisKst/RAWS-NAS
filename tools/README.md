# `tools/` — Offline Scripts for the Memory Bank and Experiment Analysis

These are development/analysis scripts, not part of the actual competition
submission (`submission=submission` in the Makefile only packages
`submission/`). They are run manually, from the repo root, with
`submission/` on the Python path (each script inserts the repo root itself),
typically on a machine with a real GPU.

## Scripts

| File | Purpose |
|---|---|
| `build_memory_bank.py` | Offline phase of our approach: for every dataset under `--datasets-dir`, it (1) computes both dataset embeddings (`simple` and `task2vec`), (2) runs a full NAS search under a given time budget, and (3) keeps the top-k architectures found. Everything is accumulated into one `MemoryBank` (`bank.npz`). Resumable by default — if a bank already exists at `--out`, only datasets missing from it are (re-)built, and progress is saved after every dataset so a crashed/disconnected Colab session doesn't lose finished work (`--fresh` forces a clean rebuild). |
| `embed_dataset.py` | Cheap sanity-check helper: embeds a single dataset with `TrainingDynamicsEmbedder` (no NAS search involved) and prints the resulting feature vector. Useful for spot-checking embeddings on a laptop before committing to a full, expensive `build_memory_bank.py` run. |
| `merge_banks.py` | Combines several partial per-dataset banks (as produced by separate, parallel `build_memory_bank.py` runs, one per Colab session/dataset) into the single `submission/bank.npz` that ships with the submission. Fixes up each entry's `codename` to the intended dataset name along the way. |
| `plot.py` | Exploratory analysis script (pandas-based): loads all `.npz` run logs from a results folder, flattens config + per-evaluation + final-result fields into one dataframe per run, and prints per-dataset/per-seed comparison tables (initial-population fitness and final best fitness, grouped by warm-start strategy). Meant for interactive exploration, not for generating the final report figures. |
| `plot_results.py` | Produces the polished comparison figures actually used in our writeup, saved under `<results_dir>/plots/`. Reads the `.npz` files from both `submission/results/` (time-budgeted runs) and `submission/results/v2/` (evaluation-budgeted runs) and renders: search-progress curves (best fitness vs. number of real, non-cached evaluations), final-accuracy dot/errorbar plots, initial-population quality plots, and (where applicable) time-budget and neighbour/archs-per-neighbour ablation plots — each split into a "main strategies" and an "architecture-selection ablation" view. |

## What we used them for

- `build_memory_bank.py` was run once per real competition dataset (Sudoku,
  GameOfLife, Gutenberg, Language, Chesseract, AddNIST, MultNIST, Voxel,
  GeoClassing, CIFARTile, Myofibre), split across several Colab sessions to
  fit within their runtime limits.
- `merge_banks.py` then combined those 11 partial banks into the single
  `submission/bank.npz` that `submission/nas.py` loads at retrieval time.
- `run_experiment.py` (in `submission/`) produced the `.npz` run logs, and
  `plot_results.py` turned them into every figure under
  `submission/results/plots/`