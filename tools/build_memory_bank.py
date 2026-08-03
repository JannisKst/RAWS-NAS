"""
Offline phase - build the memory bank.

For every dataset under --datasets-dir we:
  1. embed it (structural stats + a small probe network's training dynamics)
  2. run NAS to search for good architectures
  3. keep the top-K architectures found

All of that goes into one bank.json that the online phase loads to warm-start
search on new datasets.

This trains a lot of small models, so run it on a machine with a proper GPU
(CUDA). Example:

    python tools/build_memory_bank.py --datasets-dir datasets --budget-hours 0.5
"""
import argparse
import json
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import time

import numpy as np
import torch

from submission.data_processor import DataProcessor
from submission.nas import NAS
from submission.retrieval.simple_embedding import TrainingDynamicsEmbedder
from submission.retrieval.simple_embedding import FEATURE_NAMES as FN_simple
from submission.retrieval.task2vec_embedding import Task2VecEmbedder
from submission.retrieval.task2vec_embedding import FEATURE_NAMES as FN_task2vec
from submission.retrieval.memory_bank import MemoryBank

class Clock:
    """Same countdown clock the competition harness uses, minus the extras."""

    def __init__(self, time_limit_in_hours):
        self.time_limit = time.perf_counter() + time_limit_in_hours * 3600

    def check(self):
        return self.time_limit - time.perf_counter()


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def load_raw(dataset_dir):
    def load(name):
        return np.load(os.path.join(dataset_dir, name))

    with open(os.path.join(dataset_dir, "metadata")) as f:
        metadata = json.load(f)

    return (
        load("train_x.npy"), load("train_y.npy"),
        load("valid_x.npy"), load("valid_y.npy"),
        load("test_x.npy"), metadata,
    )


def top_k_from_search(nas, k):
    # NAS caches every architecture it evaluated (genes -> accuracy), so we just
    # read the best ones back out instead of re-running anything.
    ranked = sorted(nas.cache.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {"genes": [int(g) for g in genes], "fitness": float(acc)}
        for genes, acc in ranked[:k]
    ]


def subsample(x, y, n, seed=0):
    # take a random n-sample subset - used to make big datasets tractable on a laptop
    if n is None or n >= len(x):
        return x, y
    idx = np.random.default_rng(seed).choice(len(x), n, replace=False)
    return x[idx], y[idx]


def fmt_time(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def attach_progress(nas, clock, every=10):
    """
    Wrap nas.evaluate so the (otherwise silent) search prints how it's going -
    number of architectures tried so far, the best accuracy seen, time spent and
    budget left. Done here rather than in nas.py so the shipped code stays clean.
    """
    original = nas.evaluate
    state = {"n": 0, "best": 0.0, "start": time.perf_counter()}

    def wrapped(architecture):
        acc = original(architecture)
        state["n"] += 1
        if acc > state["best"]:
            state["best"] = acc
        if state["n"] % every == 0:
            elapsed = time.perf_counter() - state["start"]
            print(f"    [{state['n']:4d} archs]  best acc={state['best']:.3f}"
                  f"  elapsed={fmt_time(elapsed)}  budget left={fmt_time(max(0, clock.check()))}",
                  flush=True)
        return acc

    nas.evaluate = wrapped
    return state

def get_embedders():
    return {
        "simple": (TrainingDynamicsEmbedder, FN_simple),
        "task2vec": (Task2VecEmbedder, FN_task2vec),
    }
    
def check_loaded_bank(bank, embedder_str, dist_metric):
    if bank.embedder_str != embedder_str:
        raise ValueError(
            f"Bank was built with '{bank.embedder_str}', "
            f"not '{embedder_str}'."
        )

    if bank.dist_metric != dist_metric:
        raise ValueError(
            f"Bank uses '{bank.dist_metric}' distance, "
            f"not '{dist_metric}'."
        )


def build(datasets_dir, out_dir, budget_hours, top_k, device, dataset_name=None, sub_train=None, fresh=False):
    # Resume support: if a bank is already there we keep its datasets and only
    # build the missing ones. Colab sessions drop a lot, so we don't want to
    # redo hours of work just because we got disconnected. --fresh starts over.
    embedders = get_embedders()
    feature_names = {
        name: fn 
        for name, (_, fn) in embedders.items()
    }

    bank_path = os.path.join(out_dir, "bank.npz")
    if os.path.exists(bank_path) and not fresh:
        bank = MemoryBank.load(bank_path)
        done = {e["codename"] for e in bank.entries}
        print(f"resuming from {bank_path} - already have: {sorted(done)}")
    else:
        bank = MemoryBank(feature_names=feature_names)
        done = set()

    # the builder walks every dataset folder, not just ones named "dataset_*",
    # so real competition datasets (AddNIST, Language, ...) get picked up too
    names = sorted(
        d for d in os.listdir(datasets_dir)
        if os.path.isdir(os.path.join(datasets_dir, d))
        and os.path.exists(os.path.join(datasets_dir, d, "metadata"))
    )
    print(f"found {len(names)} datasets in {datasets_dir}: {', '.join(names)}")
    print(f"device={device}  budget/dataset={budget_hours}h  top_k={top_k}"
          + (f"  subsample={sub_train}" if sub_train else ""))

    run_start = time.perf_counter()
    summary = []   # one (name, n_archs, best_acc, seconds) row per dataset

    for i, name in enumerate(names, 1):
        if name in done:
            print(f"\n=== [{i}/{len(names)}] {name}  (already in bank, skipping)")
            continue

        if dataset_name is not None and name != dataset_name:
            print(f"found {name} searched for {dataset_name}", flush=True)
            continue

        path = os.path.join(datasets_dir, name)
        ds_start = time.perf_counter()
        print(f"\n=== [{i}/{len(names)}] {name} " + "=" * max(0, 40 - len(name)))

        train_x, train_y, valid_x, valid_y, test_x, metadata = load_raw(path)
        metadata["time_remaining"] = budget_hours * 3600
        C, H, W = metadata["input_shape"][1:]
        print(f"  codename={metadata['codename']}  classes={metadata['num_classes']}  "
              f"shape={C}x{H}x{W}  train={len(train_x)}")

        if sub_train is not None:
            before = len(train_x)
            train_x, train_y = subsample(train_x, train_y, sub_train)
            print(f"  subsampled train {before} -> {len(train_x)}")

        # build loaders the same way the online pipeline does
        dp_embedding = DataProcessor(train_x, train_y, valid_x, valid_y, test_x,
                           metadata, Clock(budget_hours), search_mode=False)
        train_loader, valid_loader, _ = dp_embedding.process()

        # 1) embed the dataset
        print("  [1/2] embedding dataset ...", flush=True)
        t0 = time.perf_counter()
        in_channels = metadata["input_shape"][1]

        embeddings = {}
        for embedder_name, (EmbedderClass, _) in embedders.items():
            print(f"  building {embedder_name} embedding...")
            extractor = EmbedderClass(
                train_loader.dataset,
                metadata["num_classes"],
                in_channels,
                device=device,
            )
            embeddings[embedder_name] = extractor.build()
            print(f"  {embedder_name} embedding size:", len(embeddings[embedder_name]))
        
        print(f"        done in {fmt_time(time.perf_counter() - t0)}")

        # 2) search, then keep the best architectures it found
        print(f"  [2/2] searching architectures (~{budget_hours}h budget) ...", flush=True)
        dp_search = DataProcessor(train_x, train_y, valid_x, valid_y, test_x,
                           metadata, Clock(budget_hours), search_mode=True)
        train_loader, valid_loader, _ = dp_search.process()

        nas = NAS(train_loader, valid_loader, metadata, Clock(budget_hours), search_time_reserve=0.05)
        nas.device = torch.device(device)   # nas defaults to cuda/cpu; respect our choice
        progress = attach_progress(nas, nas.clock)
        nas.search()
        archs = top_k_from_search(nas, top_k)

        if not archs:
            print("  WARNING: no architectures were evaluated (budget too small?) - skipping")
            continue

        ds_time = time.perf_counter() - ds_start
        print(f"        evaluated {progress['n']} architectures, kept top {len(archs)}")
        print("        top architectures (genes -> fitness):")
        for a in archs:
            print(f"          {a['genes']} -> {a['fitness']:.3f}")
        print(f"  finished {name} in {fmt_time(ds_time)}")

        bank.add(name, embeddings, metadata["num_classes"], archs)
        summary.append((name, progress["n"], archs[0]["fitness"], ds_time))

        # save after every dataset so a crash/disconnect never loses finished work
        bank.finalize()
        bank.save(bank_path)
        print(f"  saved progress: {len(bank.entries)} datasets in {bank_path}")

    if not bank.entries:
        print("\nno datasets produced entries - nothing to save")
        return

    # closing recap so a long run ends with something readable
    print("\n" + "=" * 52)
    print(f"bank has {len(bank.entries)} datasets, run took {fmt_time(time.perf_counter() - run_start)}")
    if summary:
        print(f"{'dataset':<16}{'archs':>7}{'best acc':>10}{'time':>9}")
        for name, n, best, secs in summary:
            print(f"{name:<16}{n:>7}{best:>10.3f}{fmt_time(secs):>9}")
    else:
        print("(nothing new built - everything was already in the bank)")
    print(f"saved to {bank_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets-dir", default="datasets")
    p.add_argument("--out", default="submission/retrieval/memory_bank")
    p.add_argument("--budget-hours", type=float, default=0.5,
                   help="compute budget for the NAS search on each dataset")
    p.add_argument("--top-k", type=int, default=5,
                   help="how many top architectures to store per dataset")
    p.add_argument("--subsample", type=int, default=None,
                   help="cap training samples per dataset (for laptop test runs). "
                        "Note: this also changes the embedding, so leave it off for the real bank")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (auto-detected by default)")
    p.add_argument("--fresh", action="store_true",
                   help="ignore any existing bank and rebuild from scratch "
                        "(default is to resume and only build missing datasets)")
    p.add_argument("--dataset-name", default=None)
    args = p.parse_args()

    device = args.device or pick_device()
    print("using device:", device)
    build(args.datasets_dir, args.out, args.budget_hours, args.top_k, device, dataset_name=args.dataset_name,
            sub_train=args.subsample, fresh=args.fresh)


if __name__ == "__main__":
    main()
