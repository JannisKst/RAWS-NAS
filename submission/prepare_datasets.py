from pathlib import Path

from torchvision import datasets, transforms


DATA_ROOT = Path("./data")


def prepare_datasets():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    transform = transforms.ToTensor()

    print("Downloading CIFAR10...")
    datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=transform,
    )

    print("Downloading FashionMNIST...")
    datasets.FashionMNIST(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=transform,
    )

    print("Downloading SVHN...")
    datasets.SVHN(
        root=DATA_ROOT,
        split="train",
        download=True,
        transform=transform,
    )

    print("All datasets are ready.")


if __name__ == "__main__":
    prepare_datasets()