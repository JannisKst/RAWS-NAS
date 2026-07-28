import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from nas import NAS


class DummyClock:
    """
    Fake clock that gives enough time for testing.
    """
    def __init__(self):
        self.time = 1000

    def check(self):
        self.time -= 1
        return self.time


def create_dummy_loader():
    """
    Creates a tiny fake image dataset.
    """
    x = torch.randn(20, 3, 32, 32)
    y = torch.randint(0, 10, (20,))

    dataset = TensorDataset(x, y)

    loader = DataLoader(
        dataset,
        batch_size=5,
        shuffle=False,
    )

    return loader


def test_nas_logging():
    seed = 42

    # Check reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_loader = create_dummy_loader()
    valid_loader = create_dummy_loader()

    metadata = {
        "codename": "dummy_dataset",

        "num_classes": 10,
        "input_shape": (20, 3, 32, 32),

        "warmstart_strategy": "task2vec",
        "architecture_selection": "top",

        "population_size": 30,
        "sample_size": 2,

        "seed": seed,

        "file_path": "test_logs/test_run.npz",
    }


    nas = NAS(
        train_loader=train_loader,
        valid_loader=valid_loader,
        metadata=metadata,
        clock=DummyClock(),
        search_time_reserve=0.1,
    )

    model = nas.search()


    # ---------------------------
    # Check file exists
    # ---------------------------
    assert os.path.exists(
        metadata["file_path"]
    ), "Log file was not created"


    # ---------------------------
    # Load log
    # ---------------------------
    data = np.load(
        metadata["file_path"],
        allow_pickle=True,
    )


    config = data["config"][0]
    evaluations = data["evaluations"]
    result = data["result"][0]


    print("\nCONFIG")
    print(config)


    print("\nNUMBER OF EVALUATIONS")
    print(len(evaluations))


    for e in evaluations:
        print(e)


    print("\nRESULT")
    print(result)


    # ---------------------------
    # Assertions
    # ---------------------------
    assert config["dataset"] == "dummy_dataset"

    assert len(evaluations) > 0

    assert "genes" in evaluations[0]
    assert "fitness" in evaluations[0]
    assert "generation" in evaluations[0]

    assert "best_fitness" in result
    assert "best_genes" in result


    print("\n✓ Logging test passed!")


if __name__ == "__main__":
    test_nas_logging()