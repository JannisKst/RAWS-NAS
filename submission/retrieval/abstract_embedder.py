import numpy as np
import torch
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod
import os

def get_dataset_embedding(
        dataset_name,
        embedder,
        seed,
        log,
    ):
        path= (f"embeddings/{dataset_name}_{embedder.__class__.__name__}_s{seed}.npy")
        if log:
            os.makedirs("embeddings", exist_ok=True)

            if os.path.exists(path):
                print(f"Loading cached embedding: {path}")
                return np.load(path)

        print(f"Computing embedding:")

        embedding = embedder.build()
        if log:
            np.save(
                path,
                embedding,
            )

        return embedding

class AbstractEmbedder(ABC):

    def __init__(
        self,
        dataset,
        num_classes,
        in_channels=3,
        device="cpu",
        seed=42,
    ):
        self.dataset = dataset
        self.num_classes = num_classes
        self.device = device
        self.seed = seed
        self.in_channels = in_channels

        self._set_seed()

    def _set_seed(self):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _get_loader(self, batch_size, shuffle=True):
        return DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=shuffle
        )

    @abstractmethod
    def build(self, epochs=3, lr=1e-3, batch_size=64):
        raise NotImplementedError

    def _structural_stats(self):
        n = len(self.dataset)

        # sample a subset of labels to estimate class balance without reading everything
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(n, min(1000, n), replace=False)
        labels = np.array([int(self.dataset[i][1]) for i in idx])

        counts = np.bincount(labels, minlength=self.num_classes)
        p = counts / counts.sum()
        entropy = -np.sum(p * np.log(p + 1e-8))  # high = balanced, low = skewed

        return np.array([n, self.num_classes, entropy], dtype=np.float32)
    
    def _validate_dataset(self):
        """
        Optional dataset validation hook.
        Override if the embedder has special requirements.
        """
        return