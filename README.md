# RAWS-NAS — Retrieval-Augmented Warm-Started Neural Architecture Search

Group **JMT** · Jannis Kastner, Maximilian Olschewski, Tom Sommerfeld
AutoML project · built on the [NAS Unseen-Data competition](https://www.nascompetition.com/) starter kit.

## Idea

Neural Architecture Search (NAS) is usually run from scratch for every new
dataset, throwing away everything learned on previous tasks. We're testing
whether **reusing architectures that worked on similar datasets** gives NAS a
better starting point under a fixed compute budget.

> **Research question:** Can retrieving architectures from similar datasets
> improve the efficiency and final performance of NAS on unseen tasks under a
> fixed computational budget?

The method has two phases:

- **Offline** — run NAS on a set of datasets and store, per dataset, its
  representation plus the top architectures found. This builds a memory bank of
  dataset ↔ architecture pairs.
- **Online** — for a new dataset, compute its representation, retrieve the most
  similar datasets, and **warm-start** the search population with their best
  architectures (plus a fraction of random ones to keep exploring).

We compare three settings under identical budgets: random-init NAS (baseline),
retrieval warm-start NAS (ours), and a standard NAS reference.

## Setup

```bash
conda create -n raws-nas python=3.11
conda activate raws-nas
pip install torch torchvision scikit-learn
```

## Running

The competition pipeline is driven by the Makefile. `submission=submission`
tells it which folder to package (see the note at the top of the Makefile):

```bash
make all submission=submission
```

`all` = `clean → build → run → score`. This needs at least one dataset under
`datasets/` (gitignored). For a quick local check you can generate a throwaway
fixture first:

```bash
python tests/smoketest_dataset.py      # writes datasets/dataset_smoke/
make all submission=submission         # ends with "Final Score: ..."
```

### Fast smoketest (no Makefile, ~10s)

Just checks that all three stages run and predictions come out the right shape:

```bash
python tests/smoketest_pipeline.py     # expect "===== smoketest passed ====="
```

## Notes

- `datasets/`, `package/`, and `scoring/` are gitignored — only source is
  tracked, not data or build artifacts.
- The Makefile calls `python3`; make sure that resolves to your `raws-nas` env
  (`which python3`) or the run will use the wrong interpreter.
- `evaluation/main.py` is the provided harness. The grading server runs its own
  copy, so treat any local edits there as test-only conveniences.
