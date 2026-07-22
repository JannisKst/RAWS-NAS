"""
Quick helper to just embed a single dataset and print its vector - no NAS, so
it's cheap enough to run on a laptop. Handy for sanity-checking embeddings
before committing to a full memory-bank build.

    python tools/embed_dataset.py datasets/dataset_smoke
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUBMISSION = os.path.join(HERE, "..", "submission")
sys.path.insert(0, SUBMISSION)

from data_processor import DataProcessor
from retrieval.simple_embedding import TrainingDynamicsEmbedder, FEATURE_NAMES


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_dir", help="path to a dataset folder (train_x.npy, ...)")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or pick_device()

    with open(os.path.join(args.dataset_dir, "metadata")) as f:
        metadata = json.load(f)

    def load(name):
        return np.load(os.path.join(args.dataset_dir, name))

    # a Clock isn't needed for embedding, DataProcessor just stores it
    dp = DataProcessor(
        load("train_x.npy"), load("train_y.npy"),
        load("valid_x.npy"), load("valid_y.npy"),
        load("test_x.npy"), metadata, clock=None,
    )
    train_loader, _, _ = dp.process()

    extractor = TrainingDynamicsEmbedder(
        train_loader.dataset, metadata["num_classes"],
        metadata["input_shape"][1], device=device,
    )
    embedding = extractor.build()

    print(f"dataset: {metadata['codename']}  (device: {device})")
    for name, value in zip(FEATURE_NAMES, embedding):
        print(f"  {name:<14} {value:.4f}")


if __name__ == "__main__":
    main()
