import torch
import torch.nn as nn


class Zero(nn.Module):
    """Returns a tensor of zeros with the same shape as the input."""

    def forward(self, x):
        return torch.zeros_like(x)


class Skip(nn.Module):
    """Identity mapping."""

    def forward(self, x):
        return x


class Conv1x1(nn.Module):
    """1x1 convolution + BatchNorm + ReLU."""

    def __init__(self, channels):
        super().__init__()

        self.op = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.op(x)


class Conv3x3(nn.Module):
    """3x3 convolution + BatchNorm + ReLU."""

    def __init__(self, channels):
        super().__init__()

        self.op = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.op(x)


class AvgPool3x3(nn.Module):
    """3x3 average pooling."""

    def __init__(self):
        super().__init__()

        self.op = nn.AvgPool2d(
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        )

    def forward(self, x):
        return self.op(x)