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

We compare four warm-start strategies under identical evaluation budgets:
`random` (random-init baseline), `random_bank` (random architectures drawn
from the memory bank, without similarity retrieval), `simple` (retrieval via a
cheap training-dynamics embedding), and `task2vec` (retrieval via a Task2Vec
embedding — our main approach) — plus ablations on how retrieved architectures
are selected and on the neighbour/architectures-per-neighbour split. See
[Results](#results) below.

## Repository Structure

`submission/`(submission/README.md) | The actual competition submission: the `DataProcessor` → `NAS` → `Trainer` pipeline, plus `run_experiment.py` for our own strategy-comparison runs. |
`submission/retrieval/`(submission/retrieval/README.md) | Our core contribution: the dataset embedders (`simple`, `task2vec`) and the `MemoryBank` used for warm-starting. |
`tools/`(tools/README.md) | Offline scripts to build/merge the memory bank and to generate the result plots — not part of the packaged submission. |
`tests/` | `smoketest_dataset.py` and `smoketest_pipeline.py` — quick end-to-end sanity checks, run from the repo root. |
`evaluation/` | The competition's grading harness (`main.py`); the grading server runs its own copy. |

## Results

Comparing `task2vec` against the `random`, `random_bank`, and `simple`
strategies on CIFAR-10, Fashion-MNIST, and SVHN (3 seeds each), retrieval-based
warm-starting gives a clear final-accuracy edge on CIFAR-10 (~1 point over the
random baseline), but little to no edge on Fashion-MNIST/SVHN, where all
strategies land within seed variance. The more consistent effect is in the
**initial-population quality and cache-hit rate**: retrieved populations start
substantially stronger and reach near-final accuracy in far fewer real
evaluations than a random start, even where the final accuracy ends up
similar.

## Setup

```bash
conda create -n raws-nas python=3.11
conda activate raws-nas
pip install torch torchvision scikit-learn
```

## Running

### Competition submission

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

#### Fast smoketest (no Makefile, ~10s)

Just checks that all three stages run and predictions come out the right shape:

```bash
python tests/smoketest_pipeline.py     # expect "===== smoketest passed ====="
```

### Reproducing our experiments

Building a memory bank and running the strategy comparisons is separate from
the competition pipeline above:

```bash
python tools/build_memory_bank.py --datasets-dir datasets     # offline: embed + search + store top-k per dataset
python tools/merge_banks.py                                   # combine partial banks into submission/bank.npz
python submission/run_experiment.py --dataset cifar10 --strategy task2vec   # online: one warm-started run
python tools/plot_results.py                                  # regenerate the figures under submission/results/plots/
```

See [`tools/README.md`](tools/README.md) for what each script does and how we
actually used them (parallel Colab runs, resumable bank-building, etc.).

## Notes

- `datasets/`, `package/`, and `scoring/` are gitignored — only source is
  tracked, not data or build artifacts.
- The Makefile calls `python3`; make sure that resolves to your `raws-nas` env
  (`which python3`) or the run will use the wrong interpreter.
- `evaluation/main.py` is the provided harness. The grading server runs its own
  copy, so treat any local edits there as test-only conveniences.

## References

1. Dong, X., & Yang, Y. (2020). NAS-Bench-201: Extending the Scope of
   Reproducible Neural Architecture Search. *ICLR*.
2. Real, E., Aggarwal, A., Huang, Y., & Le, Q. V. (2019). Regularized
   Evolution for Image Classifier Architecture Search. *AAAI*.
3. Achille, A., et al. (2019). Task2Vec: Task Embedding for Meta-Learning.
   *ICCV*.
4. [NAS Unseen-Data Competition](https://www.nascompetition.com/)