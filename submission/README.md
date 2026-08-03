# Unseen Data 2024 Submission Template

# `submission/` — Core Package (Competition Submission)

This package constitutes the actual submission for the NAS Unseen-Data competition (`make all submission=submission` packages this directory). It contains the complete **data → architecture search (NAS) → training → prediction** pipeline, together with our retrieval-based warm-start method (see [`retrieval/README.md`](retrieval/README.md)).

## Modules and Classes

| File | Classes/Functions | Purpose |
|---|---|---|
| `data_processor.py` | `DataProcessor` | Constructs the three PyTorch `DataLoader` objects (train/valid/test) from the raw NumPy arrays. Normalizes each channel using training-set statistics, adds a missing channel dimension for grayscale images, selects the batch size dynamically based on image size and available GPU memory, and subsamples/downsizes images in search mode (`search_mode=True`) so that NAS does not need to operate on the full dataset. |
| `operations.py` | `Zero`, `Skip`, `Conv1x1`, `Conv3x3`, `AvgPool3x3` | The five operations from which a cell in the search space can be composed. |
| `model.py` | `Architecture`, `Cell`, `CellStack`, `ResBlock`, `Network` | Defines the search space (genotype = 6 edges × 5 operations) and the NAS-Bench-201-style macro skeleton (stem → 3× (CellStack + ResBlock downsampling) → global pooling → linear layer). `Architecture` represents the genotype, and `Network` is the corresponding trainable `nn.Module` built from it. |
| `nas.py` | `NAS`, `RegularizedEvolution` | Implements the actual architecture search: a Regularized Evolution algorithm (tournament selection, mutation, aging population) with time-budget control, fitness caching, early stopping when training individual candidates, and optional logging of every evaluation (`--log`). Depending on `warmstart_strategy`, the initial population is constructed either randomly (`random`), by sampling from the entire memory bank (`random_bank`), or through retrieval of similar datasets (`task2vec`/`simple`; see `retrieval/`). |
| `trainer.py` | `Trainer` | Completes training of the model produced by `NAS` (SGD with cosine annealing, time-budget aware with early termination) and generates the final test predictions. |
| `datasets.py`, `prepare_datasets.py` | `get_dataset`, `prepare_datasets` | Utility functions for local development using public datasets (CIFAR-10, Fashion-MNIST, SVHN) in place of the actual competition data. |
| `run_experiment.py` | CLI (`main`) | Launches a single NAS run for our experiments (dataset, warm-start strategy, seed, and time/evaluation budget as parameters) and writes the result to `results/` as an `.npz` file. Forms the basis for all plots in `results/plots/`. |
| `test.py` | `test_nas_logging` | Regression test verifying that `NAS.search()`, when called with `log=True`, writes a valid `.npz` log file containing the configuration, all evaluations, and the final result. |

The compute time budget is passed through the entire pipeline via a `clock` object (`.check()` returns the remaining number of seconds). `DataProcessor`, `NAS`, and `Trainer` check it regularly, including mid-epoch, to ensure the allotted budget is never exceeded.

## Required Competition Interface

The evaluation pipeline (`evaluation/main.py`) invokes the three classes in the following order:

```
Raw data → DataProcessor.process() → train/valid/test DataLoader
train/valid DataLoader → NAS.search() → Model
Model + train/valid DataLoader → Trainer.train() → Fully trained model
Model + test DataLoader → Trainer.predict() → Class predictions
```

- `DataProcessor.__init__` receives the raw NumPy arrays and metadata; `process()` must return the three DataLoaders (the test loader **without** shuffling or dropping the last batch).
- `NAS.__init__` receives the DataLoaders and metadata; `search()` returns a PyTorch model.
- `Trainer.__init__` receives the model, DataLoaders, and metadata; `train()` returns the fully trained model, and `predict(test_loader)` returns the predicted class labels.

## Implementing the Submission

A valid submission requires implementing a defined set of functions within this template. The expected inputs and outputs for each function are documented in detail within the corresponding files.

Specifically, the following functions must be implemented within the following classes:

* `DataProcessor`
  * `__init__()`: Receives the raw training, validation, and test data as NumPy arrays, together with the dataset metadata.
  * `process()`: Must return three PyTorch DataLoaders for the training, validation, and test splits.
* `NAS`
  * `__init__()`: Receives the DataLoaders created by `DataProcessor`, together with the dataset metadata.
  * `search()`: Searches for an optimal architecture for the given dataset and returns a PyTorch model.
* `Trainer`
  * `__init__()`: Receives the DataLoaders created by `DataProcessor` and the model produced by the `NAS` class.
  * `train()`: Fully trains the model and returns it.
  * `predict(test_loader)`: Produces a list of predicted class labels for the test DataLoader.

The evaluation script executes the following pipeline for each dataset:

1. Raw dataset → `DataProcessor` → training, validation, and test DataLoaders
2. Training and validation DataLoaders → `NAS` → model
3. Model + training and validation DataLoaders → `Trainer.train()` → fully trained model
4. Fully trained model + test DataLoader → `Trainer.predict()` → predictions
