"""
Fast smoketest of the submission pipeline -- does the code run end to end?

This drives DataProcessor -> NAS -> Trainer in the same order the competition
harness (evaluation/main.py) does, but on a tiny in-memory synthetic dataset and
with a short time budget, so it finishes in a few seconds. It checks that each
stage runs and that predictions come out with the right length -- it does NOT
check accuracy or benchmark the search.

For the full, harness-faithful run (assembles package/, scores predictions) use
the Makefile instead:  make all submission=submission

Usage (from the repo root, with the project env active):
    python tests/smoketest_pipeline.py
"""
import os
import sys
import time
import traceback

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The harness runs with submission/* flattened onto the path; emulate that.
sys.path.insert(0, os.path.join(REPO, "submission"))

# --- tiny in-memory synthetic dataset (learnable per-class signal) ---
N_TRAIN, N_VALID, N_TEST = 128, 48, 32
C, H, W = 3, 16, 16
NUM_CLASSES = 3


def make_split(rng, n):
    y = rng.integers(0, NUM_CLASSES, n)
    x = rng.standard_normal((n, C, H, W)).astype(np.float32) * 0.5
    for c in range(NUM_CLASSES):
        mask = y == c
        x[mask, c % C, (c * 4):(c * 4) + 4, :] += 2.0
    return x.astype(np.float32), y.astype(np.int64)


rng = np.random.default_rng(0)
train_x, train_y = make_split(rng, N_TRAIN)
valid_x, valid_y = make_split(rng, N_VALID)
test_x, _test_y = make_split(rng, N_TEST)

metadata = {
    "num_classes": NUM_CLASSES,
    "codename": "smoke",
    "input_shape": [N_TRAIN + N_VALID + N_TEST, C, H, W],
    "time_remaining": 999,
}


class CountdownClock:
    """Stand-in for the harness Clock: counts down from `budget` real seconds."""

    def __init__(self, budget=12.0):
        self.deadline = time.perf_counter() + budget

    def check(self):
        return self.deadline - time.perf_counter()


def stage(name, fn):
    print(f"\n===== STAGE: {name} =====")
    try:
        out = fn()
        print(f"[OK] {name}")
        return out
    except Exception as exc:  # noqa: BLE001 - smoketest wants the full traceback
        print(f"[CRASH] {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise SystemExit(1)


def run_data_processor():
    from data_processor import DataProcessor

    dp = DataProcessor(
        train_x, train_y, valid_x, valid_y, test_x, metadata, CountdownClock()
    )
    return dp.process()


loaders = stage("DataProcessor.process", run_data_processor)
train_loader, valid_loader, test_loader = loaders


def run_nas():
    from nas import NAS

    return NAS(train_loader, valid_loader, metadata, CountdownClock()).search()


model = stage("NAS.search", run_nas)


def run_trainer():
    import torch
    from trainer import Trainer

    trainer = Trainer(
        model, torch.device("cpu"), train_loader, valid_loader, metadata,
        CountdownClock(),
    )
    trainer.train()
    preds = trainer.predict(test_loader)
    print(f"  predictions: shape={preds.shape}, first few={preds[:8]}")
    assert len(preds) == N_TEST, f"expected {N_TEST} predictions, got {len(preds)}"
    return preds


stage("Trainer.train + predict", run_trainer)

print("\n===== smoketest passed =====")
