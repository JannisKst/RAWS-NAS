from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision

from torchvision.models import ResNet18_Weights
from submission.retrieval.abstract_embedder import AbstractEmbedder


FEATURE_NAMES = [
    "num_samples",
    "num_classes",
    "label_entropy",
    "task2vec_embedding",
]

class EnsureRGB:
    def __call__(self, x):
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)

        return x

class Task2VecDataset(Dataset):
    """
    Dataset wrapper that applies the preprocessing required by ResNet18.
    """

    def __init__(self, dataset):
        self.dataset = dataset

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            EnsureRGB(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        x, y = self.dataset[idx]

        if not torch.is_tensor(x):
            x = transforms.toTensor()(x)

        x = self.transform(x)

        return x, y


class Task2VecEmbedder(AbstractEmbedder):
    """
    Lightweight Task2Vec implementation.

    Pipeline

        Dataset
           │
           ▼
    Pretrained ResNet18
           │
    Freeze backbone
           │
    Train classifier
           │
    Estimate Fisher diagonal
           │
    Mean Fisher per output channel
           │
    Dataset embedding
    """

    def __init__(
        self,
        dataset,
        num_classes,
        in_channels=3,
        device="cpu",
        seed=42,
    ):
        super().__init__(
            dataset,
            num_classes,
            in_channels,
            device,
            seed,
        )

        self.dataset = Task2VecDataset(dataset)

    def _validate_dataset(self):
        x, _ = self.dataset[0]

        if x.ndim != 3:
            raise ValueError(
                "Expected image tensor [C,H,W]"
            )

        if x.shape[0] != 3:
            raise ValueError(
                "Task2Vec requires 3 channels. "
                "Apply RGB conversion before creating the dataset."
            )

        if x.shape[1] != 224 or x.shape[2] != 224:
            raise ValueError(
                "Task2Vec requires 224x224 images."
            )

    def build(
        self,
        epochs=2,
        lr=1e-3,
        batch_size=64,
    ):
        self._validate_dataset()
        self._set_seed()

        stats = self._structural_stats()
        model = self._build_model()

        self._adapt_classifier(
            model,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
        )
        fisher = self._estimate_fisher(
            model,
            batch_size=batch_size,
        )

        embedding = self._pool_fisher(fisher)

        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

        return np.concatenate([stats, embedding]).astype(np.float32)

    # model
    def _build_model(self):
        model = torchvision.models.resnet18(weights=None)
        path = Path(__file__).parent / "pretrained" / "resnet18-f37072fd.pth"
        state = torch.load(path, map_location=self.device)
        model.load_state_dict(state)
        # freeze backbone
        for p in model.parameters():
            p.requires_grad = False

        # replace classifier
        model.fc = nn.Linear(
            model.fc.in_features,
            self.num_classes,
        )
        return model.to(self.device)

    # classifier adaptation
    def _adapt_classifier(
        self,
        model,
        epochs,
        lr,
        batch_size,
    ):
        loader = self._get_loader(batch_size)
        optimizer = torch.optim.Adam(
            model.fc.parameters(),
            lr=lr,
        )
        criterion = nn.CrossEntropyLoss()
        model.train()

        for _ in range(epochs):

            for x, y in loader:

                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()

                logits = model(x)

                loss = criterion(
                    logits,
                    y,
                )

                loss.backward()

                optimizer.step()

    # fisher estimation
    def _estimate_fisher(
        self,
        model,
        batch_size,
    ):
        # enable gradients only for layer4
        for p in model.parameters():
            p.requires_grad = False

        for p in model.layer4.parameters():
            p.requires_grad = True

        loader = self._get_loader(batch_size)

        criterion = nn.CrossEntropyLoss()

        fisher = {}
        for name, param in model.layer4.named_parameters():

            fisher[name] = torch.zeros_like(param)

        model.eval()

        n_batches = 0
        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)

            model.zero_grad()

            logits = model(x)
            loss = criterion(
                logits,
                y,
            )
            loss.backward()

            for name, param in model.layer4.named_parameters():
                if param.grad is None:
                    continue
                fisher[name] += param.grad.detach().pow(2)

            n_batches += 1

        for name in fisher:
            fisher[name] /= n_batches

        return fisher

    # embedding construction
    def _pool_fisher(
        self,
        fisher,
    ):
        """
        Convert Fisher tensors into one value per output channel.

        Conv weight:
            [out_channels, in_channels, k, k]
                ↓
            mean over all but output channel

        BatchNorm weight:
            [channels]
                ↓
            keep

        Bias:
            ignored
        """
        embedding = []
        for name, value in fisher.items():
            if "bias" in name:
                continue

            if value.ndim == 4:
                pooled = value.mean(
                    dim=(1, 2, 3)
                )
            elif value.ndim == 2:
                pooled = value.mean(
                    dim=1
                )
            elif value.ndim == 1:
                pooled = value
            else:
                pooled = value.flatten()

            embedding.append(
                pooled.cpu().numpy()
            )

        embedding = np.concatenate(
            embedding,
            axis=0,
        )

        return embedding