import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

class ProbeCNN(nn.Module):
    """
    Lightweight CNN used to probe dataset characteristics.
    Keep it intentionally small for fast embedding extraction.
    """

    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

class TaskEmbeddingExtractor:
    """
    Produces dataset embeddings using training dynamics of a small probe network.
    """

    def __init__(self, dataset, device="cuda", num_classes=10, seed=42):
        self.device = device
        self.dataset = dataset
        self.num_classes = num_classes
        self.seed = seed

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)

    def _embed_dataset(self, epochs=3, lr=1e-3):
        """
        Returns a vector representation of the dataset.
        """

        model = ProbeCNN(num_classes=self.num_classes).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        loader = DataLoader(self.dataset, batch_size=64, shuffle=True)

        loss_history = []
        grad_norms = []

        model.train()

        for epoch in range(epochs):
            epoch_loss = 0.0

            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)

                optimizer.zero_grad()

                logits = model(x)
                loss = criterion(logits, y)

                loss.backward()

                # gradient statistics
                total_norm = torch.sqrt(
                    sum(p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None)
                ).item()

                grad_norms.append(total_norm)

                optimizer.step()

                epoch_loss += loss.item()

            loss_history.append(epoch_loss / len(loader))

        return self._build_embedding(loss_history, grad_norms, model)
    
    def _compute_basic_dataset_stats(self):
        """
        Cheap structural features (VERY useful for kNN retrieval).
        """

        num_samples = len(self.dataset)

        idx = np.random.choice(num_samples, min(1000, num_samples), replace=False)
        labels = [self.dataset[i][1] for i in idx]
        labels = np.array(labels)

        entropy = -np.sum(
            np.bincount(labels) / len(labels)
            * np.log(np.bincount(labels) / len(labels) + 1e-8)
        )

        return np.array([
            num_samples,
            self.num_classes,
            entropy
        ])
    
    def _build_embedding(self, loss_history, grad_norms):
        """
        Converts training signals into fixed-length vector.
        """

        loss_history = np.array(loss_history)
        grad_norms = np.array(grad_norms)

        embedding = np.array([
            loss_history[-1],                     # final loss
            loss_history[0] - loss_history[-1],   # learning progress
            np.mean(loss_history),                # avg loss
            np.std(loss_history),                # stability

            np.mean(grad_norms),                 # gradient magnitude
            np.std(grad_norms),                  # gradient variability
        ])

        return embedding
    
    def build_dataset_embedding(self):
        """
        Final embedding used for retrieval.
        """

        stats = self._compute_basic_dataset_stats()
        dyn = self._embed_dataset()

        return np.concatenate([stats, dyn], axis=0)