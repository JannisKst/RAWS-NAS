import json
import os

import numpy as np


class MemoryBank:
    """
    Stores, per dataset, its embedding together with the top architectures NAS
    found on it. This is the thing the online phase loads to warm-start: embed
    the new dataset, retrieve the nearest stored datasets, and seed the search
    with their architectures.

    Everything goes into a single human-readable bank.json - it stays small
    (just embeddings + 6-int genotypes) so we can commit it next to the code.
    """

    def __init__(self, feature_names=None):
        self.feature_names = feature_names
        self.entries = []      # one record per dataset
        self.mean = None       # z-score stats fit over the whole bank
        self.std = None

    def add(self, codename, embedding, num_classes, architectures):
        # architectures: list of {"genes": [6 ints], "fitness": float}
        self.entries.append({
            "codename": codename,
            "num_classes": int(num_classes),
            "embedding": [float(v) for v in embedding],
            "architectures": architectures,
        })

    def finalize(self):
        # normalise per feature, otherwise big-scale features (num_samples) would
        # dominate the distance and retrieval becomes "nearest by dataset size"
        X = np.array([e["embedding"] for e in self.entries], dtype=np.float64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        return self

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        blob = {
            "feature_names": self.feature_names,
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
            "entries": self.entries,
        }
        with open(os.path.join(path, "bank.json"), "w") as f:
            json.dump(blob, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "bank.json")) as f:
            blob = json.load(f)
        bank = cls(feature_names=blob.get("feature_names"))
        bank.entries = blob["entries"]
        bank.mean = None if blob["mean"] is None else np.array(blob["mean"])
        bank.std = None if blob["std"] is None else np.array(blob["std"])
        return bank

    def _normalise(self, embedding):
        emb = np.asarray(embedding, dtype=np.float64)
        if self.mean is None:
            return emb
        return (emb - self.mean) / self.std

    def retrieve(self, query_embedding, k=3, exclude=None):
        """
        Return the architectures of the k nearest datasets to the query, plus the
        codenames we retrieved from.

        exclude: codename(s) to skip. Used for leave-one-out evaluation so we
        never warm-start a dataset using architectures found on itself.
        """
        if isinstance(exclude, str):
            exclude = {exclude}
        exclude = set(exclude or [])

        q = self._normalise(query_embedding)
        scored = []
        for e in self.entries:
            if e["codename"] in exclude:
                continue
            dist = np.linalg.norm(self._normalise(e["embedding"]) - q)
            scored.append((dist, e))
        scored.sort(key=lambda t: t[0])

        neighbours = scored[:k]
        archs = []
        for _, e in neighbours:
            archs.extend(e["architectures"])
        return archs, [e["codename"] for _, e in neighbours]
