import argparse
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
import numpy as np
import time

from nas import NAS
from data_processor import DataProcessor


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=[
            "cifar10",
            "fashion_mnist",
            "svhn",
        ],
    )

    parser.add_argument(
        "--strategy",
        type=str,
        default="task2vec",
        choices=[
            "random",
            "task2vec",
            "simple",
            "random_bank",
        ],
    )

    parser.add_argument(
        "--selection",
        type=str,
        default="weighted",
        choices=[
            "weighted",
            "random",
            "top",
        ],
    )

    parser.add_argument(
        "--num-neighbours",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--archs-per-neighbour",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results",
    )

    parser.add_argument(
        "--random_reserve",
        type=int,
        default=5
    )

    parser.add_argument(
        "--time_limit_in_hours",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--log",
        action="store_true",
        help="Enable NAS logging"
    )

    parser.add_argument(
        "--max_evaluations",
        type=int,
        default=1000000,
    )

    return parser.parse_args()


def get_dataset(name, seed):

    if name == "cifar10":
        dataset = datasets.CIFAR10(
            root="./data",
            train=True,
            download=False,
            transform=transforms.ToTensor(),
        )

    elif name == "fashion_mnist":
        dataset = datasets.FashionMNIST(
            root="./data",
            train=True,
            download=False,
            transform=transforms.ToTensor(),
        )
        
    elif name == "svhn":
        dataset = datasets.SVHN(
            root="./data",
            split="train",
            download=False,
            transform=transforms.ToTensor(),
        )
        
    else:
        raise ValueError(f"Unknown dataset: {name}")
    
    return make_dataset(dataset, name, seed)

def make_dataset(dataset, codename, seed):
    # Convert torchvision dataset to numpy
    images = np.stack([img.numpy() for img, _ in dataset])
    labels = np.array([label for _, label in dataset], dtype=np.int64)

    # Stratified train/validation split
    train_x, valid_x, train_y, valid_y = train_test_split(
        images,
        labels,
        test_size=0.1,
        stratify=labels,
        random_state=seed,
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

class Clock:
    """Same countdown clock the competition harness uses, minus the extras."""

    def __init__(self, time_limit_in_hours):
        self.time_limit = time.perf_counter() + time_limit_in_hours * 3600

    def check(self):
        return self.time_limit - time.perf_counter()

def main():

    args = parse_args()

    train_x, train_y, valid_x, valid_y, test_x, metadata = get_dataset(args.dataset, args.seed)

    clock = Clock(time_limit_in_hours=args.time_limit_in_hours)

    processor = DataProcessor(
        train_x=train_x,
        train_y=train_y,
        valid_x=valid_x,
        valid_y=valid_y,
        test_x=test_x,
        metadata=metadata,
        clock=clock,
        search_mode=True,
    )

    train_loader, valid_loader, _ = processor.process()

    random_reserve = 0
    if args.strategy in ("task2vec", "simple"):
        random_reserve = 30 - args.num_neighbours * args.archs_per_neighbour
        print(f"random reserve: {random_reserve} = 30 - {args.num_neighbours} * {args.archs_per_neighbour}")

    metadata.update(
        {
            "warmstart_strategy": args.strategy,
            "architecture_selection": args.selection,
            "num_neighbours": args.num_neighbours,
            "archs_per_neighbour": args.archs_per_neighbour,
            "random_reserve": random_reserve,
            "seed": args.seed,
            "search_time_reserve": 0,
            "log": args.log,
            "time_limit_in_hours": args.time_limit_in_hours,
            "max_evaluations": args.max_evaluations,
            "file_path": (
                f"{args.output}/v2/"
                f"{args.dataset}_"
                f"{args.strategy}_"
                f"{args.selection}_"
                f"n{args.num_neighbours}_"
                f"a{args.archs_per_neighbour}_"
                f"r{args.random_reserve}_"
                f"eval{args.max_evaluations}_"
                f"seed{args.seed}.npz"
            ),
        }
    )

    nas = NAS(
        train_loader,
        valid_loader,
        metadata,
        clock
    )

    nas.search()


if __name__ == "__main__":
    main()