from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from submission.operations import Zero, Skip, Conv1x1, Conv3x3, AvgPool3x3
from typing import Optional

NUM_EDGES = 6
NUM_OPS = 5
EDGE_LIST = [
    (0,1),
    (0,2),
    (0,3),
    (1,2),
    (1,3),
    (2,3)
]
OPS = {
    # TODO: Add further operations
    0: lambda C: Zero(),
    1: lambda C: Skip(),
    2: lambda C: Conv1x1(C),
    3: lambda C: Conv3x3(C),
    4: lambda C: AvgPool3x3(),
}


@dataclass
class Architecture:
    """
    Represents a candidate neural architecture in the NAS search space.

    An architecture is encoded as a genotype (genes), where each gene
    corresponds to one edge in the cell DAG and specifies which operation
    is placed on that edge.

    The cell contains 6 edges: 0 -> 1, 0 -> 2, 0 -> 3, 1 -> 2, 1 -> 3, ...
    Each gene is an integer representing one the available operations:
    0: Zeroize, 1: Skip connection, 2: 1x1 conv, 3: 3x3 conv, 4: 3x3 avg. pool
    """
    genes: np.ndarray
    fitness: Optional[float] = None

    @staticmethod
    def random():
        """
        Creates a randomly sampled architecture.

        Returns:
            Architecture:
                A new architecture with randomly selected operations for
                each edge in the cell.
        """
        return Architecture(
            genes=np.random.randint(NUM_OPS, size=NUM_EDGES)
        )

class Cell(nn.Module):
    """
    A searchable neural cell represented as a directed acyclic graph (DAG)

    The cell contains four nodes:
        Node 0: input node
        Node 1
        Node 2
        Node 3: output node
    Every pair of nodes has an edge

    Each edge contains exactly one operation selected by the architecture genotype.

    During the forward pass, every node aggregates the outputs from all previous nodes by summation.

    Parameters
    ----------
    genes : np.ndarray
        Integer representation of the architecture
    channels : int
        Number of channels used by all operations.
    """
    def __init__(self, genes: np.ndarray, channels: int):
        super().__init__()
        self.ops = nn.ModuleDict()

        for i, (u, v) in enumerate(EDGE_LIST):
            self.ops[f"{u}->{v}"] = OPS[genes[i]](channels)

    def forward(self, x: torch.Tensor):
        """
        Executes the cell computation graph.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map.

        Returns
        -------
        torch.Tensor
            Output feature map from node 3.
        """
        states = {0: x}
        for node in [1, 2, 3]:
            outputs = []
            for prev in range(node):
                key = f"{prev}->{node}"
                outputs.append(self.ops[key](states[prev]))
            states[node] = F.relu(sum(outputs))

        return states[3]
    
class CellStack(nn.Module):
    """
    Represents one stage of the NAS-Bench-201 macro skeleton.

    A stage consists of multiple copies of the same searched cell.
    Each cell has the same architecture but independent learnable weights.

    Parameters
    ----------
    architecture : Architecture
        The searched cell architecture
    channels : int
        Number of feature channels maintained inside each cell.
    num_cells : int
        Number of repeated cells in this stage    
    """
    def __init__(self, architecture: Architecture, channels: int, num_cells: int):
        super().__init__()

        self.cells = nn.Sequential(
            *[
                Cell(architecture.genes, channels)
                for _ in range(num_cells)
            ]
        )
    
    def forward(self, x: torch.Tensor):
        """
        Applies all cells sequentially.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map
        
        Returns
        -------
        torch.Tensor
            Output feature map after all repeated cells
        """
        return self.cells(x)
    
class ResBlock(nn.Module):
    """
    Residual downsampling block used between NAS stages.

    This block reduces the spatial resolution by a factor of 2 and increases the number of channels.
    
    The block contains:
    Main path:
        Conv3x3(stride=2)
        BatchNorm
        ReLU
        Conv3x3
        BatchNorm
    
    Shortcut path:
        AveragePool2x2(stride=2)
        Conv1x1
        BatchNorm
    
    The two paths are added together.

    Parameters
    ----------
    in_channels : int
        Number of input feature channels.
    out_channels : int
        Number of output feature channels.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.main = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels)
        )


        self.shortcut = nn.Sequential(
            # ceil_mode so odd input sizes (e.g. 27x18) round up like the
            # stride-2 conv in the main path does - otherwise the two paths
            # come out one pixel apart and the addition crashes
            nn.AvgPool2d(
                kernel_size=2,
                stride=2,
                ceil_mode=True
            ),

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels)
        )


    def forward(self, x: torch.Tensor):
        """
        Applies residual transformation.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map
        
        Returns
        -------
        torch.Tensor
            Downsampled feature map
        """
        return torch.relu(
            self.main(x) + self.shortcut(x)
        )

class Network(nn.Module):
    """
    Complete neural network model used for architecture evaluation.
    The macro-skeleton follows NAS-Bench-201:
    Input ->
    3x3 Conv + BatchNorm -> 
    Cell x N (16 channels) -> 
    Residual reduction block -> 
    Cell x N (32 channels) ->
    Residual reduction block ->
    Cell x N (64 channels) ->
    Global Average Pooling ->
    Linear classifier

    The architecture search only modifies the internal cell structure.
    The macro skeleton remains fixed.

    Parameters
    ----------
    architecture : Architecture
        the architecture of each Cell
    num_classes : int
        number of classes
    num_cells : int, defaults to 5
        Number of stacked Cells per Cell layer
    input_channels : int, defaults to 3
        image vector (3 = rgb) (1 = greyscale)
    """
    def __init__(self, 
        architecture: Architecture, #TODO: instead of only one cell architecture could do 3 different ones
        num_classes: int, 
        num_cells: int = 5, 
        input_channels: int = 3,
    ):
        super().__init__()
        C = 16

        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels,
                C,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(C)
        )

        self.stage1 = CellStack(
            architecture,
            C,
            num_cells
        )

        self.reduce1 = ResBlock(
            C,
            C*2
        )

        self.stage2 = CellStack(
            architecture,
            C*2,
            num_cells
        )

        self.reduce2 = ResBlock(
            C*2,
            C*4
        )

        self.stage3 = CellStack(
            architecture,
            C*4,
            num_cells
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Linear(
            C*4,
            num_classes
        )

    def forward(self, x: torch.Tensor):
        """
        Performs a forward pass through the complete network

        Parameters
        ----------
        x : torch.Tensor
            Input image batch with shape:
            (batch_size, channels, height, width)

        Returns
        -------
        torch.Tensor
            Classification logits with shape:
            (batch_size, num_classes)
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.reduce1(x)
        x = self.stage2(x)
        x = self.reduce2(x)
        x = self.stage3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
if __name__ == "__main__":
    arch = Architecture.random()

    model = Network(
        arch,
        num_classes=10
    )

    x = torch.randn(
        8,
        3,
        32,
        32
    )

    out = model(x)

    print(out.shape)