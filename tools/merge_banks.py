import numpy as np

from pathlib import Path

print("hello")

import sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

print("hello2")

print("before torch")
import torch
print("after torch")

print("before torchvision")
import torchvision
print("after torchvision")

from submission.retrieval.memory_bank import MemoryBank

DATASETS=(
    "Sudoku",
    "GameOfLife",
    "Gutenberg",
    "Language",
    "Chesseract",
    "AddNIST",
    "MultNIST",
    "Voxel",
    "GeoClassing",
    "CIFARTile",
    "Myofibre",
)

from submission.retrieval.simple_embedding import TrainingDynamicsEmbedder
from submission.retrieval.simple_embedding import FEATURE_NAMES as FN_simple
from submission.retrieval.task2vec_embedding import Task2VecEmbedder
from submission.retrieval.task2vec_embedding import FEATURE_NAMES as FN_task2vec

print("hello3")

def get_embedders():
    return {
        "simple": (TrainingDynamicsEmbedder, FN_simple),
        "task2vec": (Task2VecEmbedder, FN_task2vec),
    }

if __name__ == "__main__":
    partial_bank_paths = [f"partial_banks/{d}/bank.npz" for d in DATASETS]

    embedders = get_embedders()
    feature_names = {
        name: fn 
        for name, (_, fn) in embedders.items()
    }
    merged = MemoryBank(feature_names=feature_names)

    for dataset, bank_path in zip(DATASETS, partial_bank_paths):
        if not Path(bank_path).exists():
            raise ValueError(f"Bank at {bank_path} wasnt found")
        print(f"Loading bank with path: {bank_path}")
        bank = MemoryBank.load(bank_path)
        if bank.feature_names != feature_names:
            raise ValueError(
                f"{bank_path} has incompatible feature names."
            )

        for entry in bank.entries:
            print(
                f"Fixing codename: {entry['codename']} -> {dataset}"
            )
            entry["codename"] = dataset

            merged.entries.append(entry)

    merged.finalize()
    merged.summary()
    merged.save("submission/bank.npz")