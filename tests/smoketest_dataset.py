"""
Throwaway data fixture for the pipeline smoketest -- NOT a general dataset tool.

Its ONLY purpose is to produce a tiny, trivially-learnable dataset in the
competition's on-disk format so that `make all` (or tests/smoketest_pipeline.py)
has something to run against. Do not use this for real experiments.

Usage (from the repo root, with the project env active):
    python tests/smoketest_dataset.py

Writes datasets/dataset_smoke/ (gitignored). The task has a deliberate
per-class signal, so a healthy pipeline scores well above the benchmark.
"""
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NAME = "dataset_smoke"
C, H, W = 3, 16, 16
NUM_CLASSES = 3
N_TRAIN, N_VALID, N_TEST = 300, 90, 90
SEED = 0


def make_split(rng, n):
    """One split of inputs/labels with a per-class pattern baked in."""
    y = rng.integers(0, NUM_CLASSES, n)
    x = rng.standard_normal((n, C, H, W)).astype(np.float32) * 0.5
    # Inject a class-dependent stripe so the classes are separable.
    for c in range(NUM_CLASSES):
        mask = y == c
        x[mask, c % C, (c * 4):(c * 4) + 4, :] += 2.0
    return x.astype(np.float32), y.astype(np.int64)


def main():
    out = os.path.join(REPO, "datasets", NAME)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)

    splits = {
        "train": make_split(rng, N_TRAIN),
        "valid": make_split(rng, N_VALID),
        "test": make_split(rng, N_TEST),
    }
    for split, (x, y) in splits.items():
        np.save(os.path.join(out, f"{split}_x.npy"), x)
        np.save(os.path.join(out, f"{split}_y.npy"), y)

    metadata = {
        "codename": NAME,
        "num_classes": NUM_CLASSES,
        "input_shape": [N_TRAIN + N_VALID + N_TEST, C, H, W],
        "benchmark": 40.0,
        "time_limit": 0.03,  # hours (~108s)
    }
    with open(os.path.join(out, "metadata"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("wrote", out)
    print("files:", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
