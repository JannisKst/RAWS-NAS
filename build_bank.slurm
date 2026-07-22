#!/bin/bash
#SBATCH --job-name=memory_bank
#SBATCH --array=0-10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/bank_%A_%a.out
#SBATCH --error=logs/bank_%A_%a.err


module load cuda

source ~/miniconda3/etc/profile.d/conda.sh
conda activate nas


DATASETS=(
    Sudoku
    GameOfLife
    Gutenberg
    Language
    Chesseract
    AddNIST
    MultNIST
    Voxel
    GeoClassing
    CIFARTile
    Myofibre
)


DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}


echo "================================"
echo "Building memory bank entry:"
echo $DATASET
echo "GPU:"
nvidia-smi
echo "================================"


python tools/build_memory_bank.py \
    --datasets-dir datasets \
    --budget-hours 3 \
    --top-k 10 \
    --device cuda \
    --out partial_banks/$DATASET