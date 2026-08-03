import torch
import torchvision.transforms as transforms
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

class DataProcessor:
    """
    -===================================================================================================================
    INIT ===============================================================================================================
    ====================================================================================================================
    The DataProcessor class will receive the following inputs:
        * train_x: numpy array of shape [n_train_datapoints, channels, height, width], these are the training inputs
        * train_y: numpy array of shape [n_train_datapoints], these are the training labels
        * valid_x: numpy array of shape [n_valid_datapoints, channels, height, width], these are the validation inputs
        * valid_y: numpy array of shape [n_valid_datapoints], these are the validation labels
        * test_x: numpy array of shape [n_valid_datapoints, channels, height, width], these are the test inputs
        * metadata: A dictionary with information about this dataset, with the following keys:
            'num_classes' : The number of output classes in the classification problem
            'codename' : A unique string that represents this dataset
            'input_shape': A tuple describing [n_total_datapoints, channel, height, width] of the input data
            'time_remaining': The amount of compute time left for your submission

    You can modify or add anything into the metadata that you wish, if you want to pass messages between your classes

    """
    def __init__(self, train_x, train_y, valid_x, valid_y, test_x, metadata, clock, search_mode=False):
        self.train_x = train_x
        self.train_y = train_y
        self.valid_x = valid_x
        self.valid_y = valid_y
        self.test_x = test_x
        self.metadata = metadata
        self.clock = clock
        self.search_mode=search_mode

        # Pick the batch size based on how big the images are (and how much VRAM
        # we actually have), instead of hardcoding 64. Big/high-res datasets get
        # a smaller batch so we don't OOM the GPU - an OOM crash scores -10.
        self.batch_size = self._choose_batch_size()

    def _choose_batch_size(self):
        # values per image, e.g. 3*32*32 for CIFAR-like data
        try:
            _, c, h, w = self.metadata["input_shape"]
            per_sample = int(c) * int(h) * int(w)
        except Exception:
            # metadata missing/odd shape - fall back to the old default
            return 64

        # Aim for a fixed number of values per batch, then clamp to a sane range.
        # Small images keep a big batch, high-res ones shrink automatically.
        target_values = 2_000_000

        # If we're on a GPU, scale the target to the free memory we have so a
        # small card doesn't get the same batch as a big one.
        if torch.cuda.is_available():
            try:
                free, _ = torch.cuda.mem_get_info()
                # keep a safety margin, assume ~a few bytes of activations per value
                target_values = int(min(target_values, (free * 0.5) / 16))
            except Exception:
                pass

        bs = target_values // max(per_sample, 1)
        return int(max(8, min(256, bs)))

    """
    ====================================================================================================================
    PROCESS ============================================================================================================
    ====================================================================================================================
    This function will be called, and it expects you to return three outputs:
        * train_loader: A Pytorch dataloader of (input, label) tuples
        * valid_loader: A Pytorch dataloader of (input, label) tuples
        * test_loader: A Pytorch dataloader of (inputs)  <- Make sure shuffle=False and drop_last=False!
        
    See https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader for more info.  
        
    Here, you can do whatever you want to the input data to process it for your NAS algorithm and training functions
    """
    def process(self):

        self._prepare_search_data()
        # Per-channel normalisation using training-set statistics only, so no
        # information from the validation/test splits leaks into preprocessing.
        train_x = self.train_x.astype(np.float32, copy=False)
        valid_x = self.valid_x.astype(np.float32, copy=False)
        test_x = self.test_x.astype(np.float32, copy=False)

        # some datasets (e.g. Sudoku) store grayscale images as [N,H,W] without
        # a channel axis - add it back so everything downstream sees [N,C,H,W]
        if train_x.ndim == 3:
            train_x = train_x[:, None]
            valid_x = valid_x[:, None]
            test_x = test_x[:, None]

        mean = train_x.mean(axis=(0, 2, 3), keepdims=True)
        std = train_x.std(axis=(0, 2, 3), keepdims=True) + 1e-6

        def normalise(x):
            return (x - mean) / std

        train_ds = TensorDataset(
            torch.from_numpy(normalise(train_x)),
            torch.from_numpy(self.train_y.astype(np.int64)),
        )
        valid_ds = TensorDataset(
            torch.from_numpy(normalise(valid_x)),
            torch.from_numpy(self.valid_y.astype(np.int64)),
        )
        # Test split has no labels; only inputs are provided.
        test_ds = TensorDataset(torch.from_numpy(normalise(test_x)))

        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True, drop_last=False
        )
        valid_loader = DataLoader(
            valid_ds, batch_size=self.batch_size, shuffle=False, drop_last=False
        )
        # IMPORTANT: test loader must not shuffle or drop samples (harness asserts this).
        test_loader = DataLoader(
            test_ds, batch_size=self.batch_size, shuffle=False, drop_last=False
        )

        return train_loader, valid_loader, test_loader

    def _prepare_search_data(self):

        if not self.search_mode:
            return

        # -------------------------
        # Subsample training data
        # -------------------------
        max_samples = min(20000, len(self.train_y))

        if len(self.train_x) > max_samples:
            indices, _ = train_test_split(
                np.arange(len(self.train_y)),
                train_size=max_samples,
                stratify=self.train_y,
            )

            self.train_x = self.train_x[indices]
            self.train_y = self.train_y[indices]


        # -------------------------
        # Resize large images
        # -------------------------
        _, c, h, w = self.metadata["input_shape"]

        max_dim = max(h, w)
        if max_dim > 64:

            target_size = None
            if max_dim > 128:
                target_size = 96
            elif max_dim > 64:
                target_size = 64

            if target_size is not None:
                resize = transforms.Resize(
                    (target_size, target_size),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    antialias=True,
                )

            def resize_images(x):
                x = torch.from_numpy(
                    x.astype(np.float32, copy=False)
                )
                return resize(x)

            self.train_x = resize_images(self.train_x).numpy()
            self.valid_x = resize_images(self.valid_x).numpy()
            self.test_x = resize_images(self.test_x).numpy()
