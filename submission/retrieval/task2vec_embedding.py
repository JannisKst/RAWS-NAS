from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision

from submission.retrieval.abstract_embedder import AbstractEmbedder


FEATURE_NAMES = [
    "num_samples",
    "num_classes",
    "label_entropy",
    "task2vec_embedding",
]

class ChannelAdapter(nn.Module):
    """
    Projects arbitrary input channels to 3 channels for ResNet18.
    """

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            3,
            kernel_size=1,
            bias=False,
        )

    def forward(self, x):
        return self.conv(x)

class Task2VecDataset(Dataset):
    """
    Dataset wrapper that applies the preprocessing required by ResNet18.
    """
    def __init__(self, dataset):
        self.dataset = dataset

        self.transform = transforms.Resize((224,224))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]

        if not torch.is_tensor(x):
            x = transforms.ToTensor()(x)
        
        if x.max() > 1:
            x = x / 255.0

        x = self.transform(x)

        return x, y

class ImageNetNormalize(nn.Module):
    def __init__(self):
        super().__init__()

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406])
            .view(1,3,1,1)
        )

        self.register_buffer(
            "std",
            torch.tensor([0.229,0.224,0.225])
            .view(1,3,1,1)
        )

    def forward(self, x):
        return (x - self.mean) / self.std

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

        if x.shape[1] != 224 or x.shape[2] != 224:
            raise ValueError(
                "Task2Vec requires 224x224 images."
            )

    def build(
        self,
        epochs=5,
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
        adapter = ChannelAdapter(self.in_channels)

        backbone = torchvision.models.resnet18(weights=None)

        path = Path(__file__).parent / "pretrained" / "resnet18-f37072fd.pth"
        state = torch.load(path, map_location=self.device)
        backbone.load_state_dict(state)

        for p in backbone.parameters():
            p.requires_grad = False

        backbone.fc = nn.Linear(
            backbone.fc.in_features,
            self.num_classes,
        )

        model = nn.Sequential(
            adapter,
            ImageNetNormalize(),
            backbone,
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
            list(model[0].parameters()) +
            list(model[2].fc.parameters()),
            lr=lr,
        )
        criterion = nn.CrossEntropyLoss()
        model.train()

        model[2].eval()
        model[2].fc.train()
        model[0].train()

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

        resnet = model[-1]
        for p in resnet.layer4.parameters():
            p.requires_grad = True

        loader = self._get_loader(batch_size)

        criterion = nn.CrossEntropyLoss()

        fisher = {}
        for name, param in resnet.layer4.named_parameters():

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

            for name, param in resnet.layer4.named_parameters():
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