import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# order of the values in the embedding vector - handy when debugging or plotting
FEATURE_NAMES = [
    "num_samples", "num_classes", "label_entropy",
    "final_loss", "loss_drop", "mean_loss", "loss_std",
    "mean_grad", "grad_std",
]


class ProbeCNN(nn.Module):
    """
    Tiny fixed CNN we train for a few steps just to probe how a dataset behaves.
    Kept small on purpose so extracting an embedding stays cheap.
    """

    def __init__(self, in_channels=3, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # resolution-agnostic, so any image size works
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class TaskEmbeddingExtractor:
    """
    Turns a dataset into a fixed-length vector describing it. Two parts:
      - cheap structural stats (size, #classes, how balanced the labels are)
      - training dynamics of the probe (loss curve + gradient magnitudes)

    Everything is seeded so the same dataset always maps to the same embedding,
    otherwise comparing two datasets would be meaningless.
    """

    def __init__(self, dataset, num_classes, in_channels=3, device="cpu", seed=42):
        self.dataset = dataset
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.device = device
        self.seed = seed

    def build(self, epochs=3, lr=1e-3, batch_size=64):
        stats = self._structural_stats()
        dyn = self._probe_dynamics(epochs, lr, batch_size)
        return np.concatenate([stats, dyn]).astype(np.float32)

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

    def _probe_dynamics(self, epochs, lr, batch_size):
        # fully deterministic run so embeddings are comparable across datasets
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        model = ProbeCNN(self.in_channels, self.num_classes).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

        losses, grad_norms = [], []
        model.train()
        for _ in range(epochs):
            running = 0.0
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)

                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()

                grad_norm = torch.sqrt(
                    sum(p.grad.detach().pow(2).sum()
                        for p in model.parameters() if p.grad is not None)
                )
                grad_norms.append(grad_norm.item())

                optimizer.step()
                running += loss.item()
            losses.append(running / len(loader))

        losses = np.array(losses)
        grad_norms = np.array(grad_norms)
        return np.array([
            losses[-1],                # where the loss ended up
            losses[0] - losses[-1],    # how much it learned overall
            losses.mean(),             # average loss level
            losses.std(),              # how noisy the curve was
            grad_norms.mean(),         # typical gradient size
            grad_norms.std(),          # gradient variability
        ], dtype=np.float32)
