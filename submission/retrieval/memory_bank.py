import json
import os

import numpy as np


class MemoryBank:
    """
    Stores dataset representations and the architectures found by NAS.

    Each dataset has:
        - one or more embeddings (e.g. simple, task2vec)
        - top-k architectures discovered by NAS

    Retrieval chooses:
        - which embedding space to use
        - which distance metric to use

    The expensive NAS search is therefore independent of retrieval choices.
    """

    def __init__(self, feature_names=None):
        self.feature_names = feature_names or {}
        self.entries = []      # one record per dataset

        # normalization statistics per embedding type
        #
        # {
        #   "simple": {
        #       "mean": [...],
        #       "std": [...]
        #   },
        #   "task2vec": {
        #       "mean": [...],
        #       "std": [...]
        #   }
        # }
        self.statistics = {}

    def add(self, codename, embeddings, num_classes, architectures):
        """
        embeddings:
            {
                "simple": np.array([...]),
                "task2vec": np.array([...])
            }

        architectures:
            [
                {
                    "genes": [...],
                    "fitness": float
                }
            ]
        """
        # check dimensions against existing datasets
        if self.entries:
            previous = self.entries[0]["embeddings"]
            for name, embedding in embeddings.items():
                if name not in previous:
                    raise ValueError(
                        f"Embedding '{name}' missing from existing bank"
                    )
                if len(embedding) != len(previous[name]):
                    raise ValueError(
                        f"Embedding dimension mismatch for '{name}'. "
                        f"Expected {len(previous[name])}, got {len(embedding)}"
                    )

        self.entries.append({
            "codename": codename,
            "num_classes": int(num_classes),
            "embeddings": {
                name: [
                    float(v)
                    for v in embedding
                ]
                for name, embedding in embeddings.items()
            },
            "architectures": architectures,
        })

    def finalize(self):
        """
        Compute z-score statistics independently for every embedding type.
        """
        self.statistics = {}
        if not self.entries:
            return self
        
        embedding_names = self.entries[0]["embeddings"].keys()
        for name in embedding_names:
            X = np.array(
                [entry["embeddings"][name] for entry in self.entries],
                dtype=np.float64,
            )
            self.statistics[name] = {
                "mean": X.mean(axis=0),
                "std": X.std(axis=0) + 1e-8,
            }
        
        return self

    def save(self, path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        
        np.savez_compressed(
            path,
            feature_names=self.feature_names,
            statistics=self.statistics,
            entries=self.entries,
        )

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)

        bank = cls(feature_names=data["feature_names"].item())
        bank.statistics = data["statistics"].item()
        bank.entries = data["entries"].tolist()

        return bank

    def _normalise(self, embedding, embedder):
        emb = np.asarray(embedding, dtype=np.float64)

        if embedder not in self.statistics:
            return emb

        stats = self.statistics[embedder]

        return (emb - stats["mean"]) / stats["std"]

    def retrieve(
        self,
        query_embedding,
        embedder="simple",
        metric="cosine",
        k=3,
        exclude=None,
    ):
        """
        Retrieve architectures from the nearest datasets.

        Parameters
        ----------
        query_embedding:
            embedding of the new dataset

        embedder:
            embedding space to search in:
            "simple", "task2vec", ...

        metric:
            "cosine" or "euclidean"

        k:
            number of neighbours

        exclude:
            datasets to ignore (used for leave-one-out testing)
        """

        if isinstance(exclude, str):
            exclude = {exclude}
        exclude = set(exclude or [])

        self._check_embedding_size(query_embedding, embedder)
        query = self._normalise(query_embedding, embedder)

        scored = []
        for entry in self.entries:
            if entry["codename"] in exclude:
                continue
            candidate = self._normalise(entry["embeddings"][embedder], embedder)
            distance = self._distance(query, candidate, metric)
            scored.append((distance, entry))

        scored.sort(
            key=lambda x: x[0]
        )
        neighbours = scored[:k]

        architectures = []
        for _, entry in neighbours:
            architectures.append(entry["architectures"])
        
        return (
            architectures,
            [entry["codename"] for _, entry in neighbours],
            [float(d) for d, _ in neighbours]
        )
    
    def _distance(self, x, y, metric):
        if metric == "euclidean":
            return np.linalg.norm(x - y)
        elif metric == "cosine":
            denom = (np.linalg.norm(x) * np.linalg.norm(y))

            if denom < 1e-12:
                return 1.0

            cosine = (np.dot(x, y) / denom)
            return 1.0 - cosine
        else:
            raise ValueError(
                f"Unknown distance metric '{metric}'"
            )
        
    def _check_embedding_size(self, embedding, embedder):
        if embedder not in self.statistics:
            return

        expected = len(self.statistics[embedder]["mean"])

        if len(embedding) != expected:
            raise ValueError(
                f"Embedding dimension mismatch for '{embedder}'. "
                f"Expected {expected}, got {len(embedding)}"
            )

    def summary(self):
        print("=" * 70)
        print("Memory Bank")
        print("=" * 70)
        print(f"Datasets: {len(self.entries)}")
        print(f"Embedders: {list(self.statistics.keys())}")

        print("\nEmbedding dimensions:")
        for name, stats in self.statistics.items():
            print(f"  {name:10} {len(stats['mean'])}")

        print("\nFeature names:")
        for name, features in self.feature_names.items():
            print(f"  {name}:")
            for feature in features:
                print(f"    - {feature}")

        print("\nDatasets:")
        for entry in self.entries:
            print(
                f"  {entry['codename']:15}"
                f" classes={entry['num_classes']:2}"
                f" architectures:"
            )
            for arch in entry["architectures"]:
                print(arch)

        print("=" * 70)
