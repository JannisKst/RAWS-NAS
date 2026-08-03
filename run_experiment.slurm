#!/bin/bash
#SBATCH --job-name=experiments
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=07:30:00
#SBATCH --array=0-71
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --exclude=ai-n011

module load CUDA/12.6.0

source $(conda info --base)/etc/profile.d/conda.sh
conda activate nas

cd submission


# ============================================================
# Generate experiment configurations
# ============================================================

experiments=()

datasets=("cifar10" "fashion_mnist" "svhn")
seeds=(0 1 2)


# ============================================================
# Main experiment
# ============================================================
# 3 datasets * 4 strategies * 3 seeds = 36

for seed in "${seeds[@]}"; do
    for strategy in task2vec simple random random_bank; do
        for dataset in "${datasets[@]}"; do
            experiments+=(
                "$dataset $strategy weighted 5 5 $seed main"
            )
        done
    done
done


# ============================================================
# Ablation 1: Architecture selection
# ============================================================
# weighted is already covered by main experiment
#
# 3 datasets * 2 selections * 3 seeds = 18

for dataset in "${datasets[@]}"; do
    for selection in random top; do
        for seed in "${seeds[@]}"; do
            experiments+=(
                "$dataset task2vec $selection 5 5 $seed selection_ablation"
            )
        done
    done
done


# ============================================================
# Ablation 2: Neighbour / architecture split
# ============================================================
# (5,5) is already covered by main experiment
#
# 3 datasets * 2 configurations * 3 seeds = 18

for dataset in "${datasets[@]}"; do
    for config in "8 3" "3 8"; do
        for seed in "${seeds[@]}"; do

            read neighbours archs <<< "$config"

            experiments+=(
                "$dataset task2vec weighted $neighbours $archs $seed neighbour_ablation"
            )
        done
    done
done


# ============================================================
# Select experiment
# ============================================================

experiment=${experiments[$SLURM_ARRAY_TASK_ID]}

read dataset strategy selection neighbours archs seed experiment_type <<< "$experiment"


echo "================================="
echo "Running experiment:"
echo "Type:              $experiment_type"
echo "Dataset:           $dataset"
echo "Strategy:          $strategy"
echo "Selection:         $selection"
echo "Neighbours:        $neighbours"
echo "Architectures:     $archs"
echo "Seed:              $seed"
echo "================================="


# ============================================================
# Run NAS
# ============================================================

python run_experiment.py \
    --dataset "$dataset" \
    --strategy "$strategy" \
    --selection "$selection" \
    --num-neighbours "$neighbours" \
    --archs-per-neighbour "$archs" \
    --seed "$seed" \
    --time_limit_in_hours 6 \
    --output results \
    --max_evaluations 250 \
    --log