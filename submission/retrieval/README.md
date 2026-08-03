# `submission/retrieval/` — Dataset Embeddings and Memory Bank

This subpackage constitutes the core of our actual contribution: **retrieval-based warm-starting** of NAS. It addresses two questions:

1. How can a dataset be represented as a fixed-length vector so that datasets can be compared with one another? (`*_embedding.py`)
2. How can a collection of such dataset vectors, together with the well-performing architectures found for them, be stored and queried? (`memory_bank.py`)

`nas.py` (in the parent package) uses both components to initialize the population at the start of a new search not randomly, but with architectures that have already performed well on similar datasets.

## Modules and Classes

| File | Classes/Functions | Purpose |
|---|---|---|
| `abstract_embedder.py` | `AbstractEmbedder` (abstract base class), `get_dataset_embedding` | Shared foundation for all embedders: seeding for reproducibility, a `DataLoader` helper, and `_structural_stats()` (dataset size, number of classes, and label entropy as cheap, always-available baseline features). `get_dataset_embedding` caches a computed embedding to disk (`embeddings/`) so that expensive embedders (in particular Task2Vec) are not recomputed unnecessarily. |
| `simple_embedding.py` | `TrainingDynamicsEmbedder`, `ProbeCNN` | The low-cost embedder ("simple"): trains a small, fixed CNN for a few steps on the dataset and uses the resulting loss and gradient-norm trajectory (final value, decrease, mean, and variance), in addition to the structural statistics, as a fingerprint of the dataset. |
| `task2vec_embedding.py` | `Task2VecEmbedder`, `ChannelAdapter`, `Task2VecDataset`, `ImageNetNormalize` | Our Task2Vec implementation: a frozen, ImageNet-pretrained ResNet18 (weights stored under `pretrained/`) has its input channels projected to 3 channels via a 1×1 `ChannelAdapter`; only the classifier head is briefly adapted to the dataset. The Fisher information diagonal of `layer4` is then estimated and pooled per output channel, yielding the Task2Vec embedding vector. Considerably more expensive than `simple`, but semantically richer, as it is grounded in the representations of an actual image model. |
| `memory_bank.py` | `MemoryBank` | Stores, for each dataset: multiple embeddings (e.g., `simple` and `task2vec` in parallel), the number of classes, and the top-k architectures found (`genes` + `fitness`). Each embedding space is normalized independently via z-score (`finalize()`); `retrieve(query_embedding, embedder, metric, k)` returns the k nearest datasets (cosine or Euclidean distance); and the bank is persisted as an `.npz` file (`save`/`load`). |

## Interaction (Offline/Online)

```
Offline (tools/build_memory_bank.py):
  for each known dataset:
    compute embedding (simple + task2vec)  →  run NAS search  →  keep top-k architectures
  save everything together in a MemoryBank (bank.npz)

Online (submission/nas.py, NAS.build_initial_population):
  embed the new dataset  →  MemoryBank.retrieve(...) returns k similar datasets
  the initial population is assembled from their architectures
  (selection per neighbor: `weighted` by estimated fitness / `top` / `random`,
   plus a fixed share of entirely random architectures for exploration)
```