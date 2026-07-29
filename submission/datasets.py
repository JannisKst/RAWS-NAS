import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import train_test_split
import numpy as np


def get_dataset(name):

    if name == "cifar10":
        dataset = datasets.CIFAR10(
            root="./data",
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )

        return make_dataset(dataset, name)

    elif name == "fashion_mnist":
        dataset = datasets.FashionMNIST(
            root="./data",
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )
        
        return make_dataset(dataset, name)
    elif name == "svhn":
        dataset = datasets.SVHN(
            root="./data",
            split="train",
            download=True,
            transform=transforms.ToTensor(),
        )
        
        return make_dataset(dataset, name)

    else:
        raise ValueError(f"Unknown dataset: {name}")

def make_dataset(dataset, codename):
    # Convert torchvision dataset to numpy
    images = np.stack([img.numpy() for img, _ in dataset])
    labels = np.array([label for _, label in dataset], dtype=np.int64)

    # Stratified train/validation split
    train_x, valid_x, train_y, valid_y = train_test_split(
        images,
        labels,
        test_size=0.1,
        stratify=labels,
        random_state=42,
    )

    # Empty test set (not used for these experiments)
    test_x = np.empty((0, *train_x.shape[1:]), dtype=train_x.dtype)

    metadata = {
        "codename": codename,
        "num_classes": len(np.unique(labels)),
        "input_shape": (
            len(images),
            images.shape[1],
            images.shape[2],
            images.shape[3],
        ),
    }

    return (
        train_x,
        train_y,
        valid_x,
        valid_y,
        test_x,
        metadata,
    )