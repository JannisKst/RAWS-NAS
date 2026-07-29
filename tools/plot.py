"""
Stored Information

The result files contain three main components:

1. Configuration (config)

Information about how the NAS run was configured.

Field	                Description
-------------------------------------------------------------------------------
dataset	                Dataset used for the experiment
warmstart_strategy	    Warm-starting method (task2vec, simple, random, random_bank)
architecture_selection	Method for selecting retrieved architectures (weighted, random, top)
num_neighbours	        Number of similar datasets retrieved
archs_per_neighbour	    Number of architectures sampled from each neighbour
population_size	        Evolution population size
sample_size	            Tournament sample size
seed	                Random seed

2. Evaluations (evaluations)

Contains information about every architecture evaluation.
Each row corresponds to one evaluated architecture.

Field	                Description
-------------------------------------------------------------------------------
genes	                Architecture representation
fitness	                Validation accuracy obtained when evaluating this architecture.
best_fitness	        Running best validation accuracy after this evaluation.
generation	            Evolution generation
absolute_time	        Time since search start
time	                Evaluation duration
initial_population	    Whether architecture was part of warm-start population
cached	                Whether the architecture fitness was obtained from the cache instead of being trained again.

3. Final Result (result)

Contains the final outcome of the NAS run.

Field	                Description
-------------------------------------------------------------------------------
best_fitness	        Best validation accuracy achieved
best_genes	            Architecture with best fitness
num_evaluations	        Total number of evaluated architectures
elapsed_time	        Total search time

Experiments

- In all experiments the population size stays constant at 30
- Each experiment was run for 4 hours (So number of iterations can vary between runs)
- Each experiment was repeated over 3 random seeds (0, 1, 2) + 3 datasets (svhn, fashion_mnist, cifar10)

Main: Evaluate Different initial population building methods:
- task2vec, simple: Embed dataset using embedding method-> Retrieve top k=5 neighbours -> From each take n=5 architectures + r=5 random architectures
- random_bank: Load memory bank and retrieve 25 architectures + 5 random architectures
- random: Get 30 random architectures

Ablation 1: Evaluate different architecture ranking/retrieval methods:
- The memory bank always returns the top 20 architectures from the k=5 neighbours, for building the initial population we only want to keep n=5
So this experiment focuses on how we retrieve the 5 architectures from the 20 possible:
    - weighted: Compute weights based on fitness on computation dataset on each retrieved architecture and use those to sample semi-random architectures
        - The idea is that architectures that are estimated to be better have a greater chance to be chosen, 
        while architectures that are estimated to be worse have a smaller chance.
    - random: Just choose 5 random architecturs from the 20.
    - top: Choose the top 5 architectures based on estimated fitness.

Ablation 2: Evaluate different numbers of retrieved neighbours and architectures per neighbour under a fixed population size of p=30
- The idea is to investigate whether the search profits from more exploration (many neighbours with fewer architectures per neighbours)
or whether the search profits from more exploitation (few neighbours with more architecture per neighbour)
    - Combinations were: (3, 8), (5, 5), (8, 3) (neighbours, archs_per_neighbour)

Possible Plots

- Best-so-far fitness over the number of architecture evaluations:
    - Shows how quickly different methods discover good architectures.
    - Evaluation count should preferably exclude cached evaluations, as cached architectures do not require additional model training.
    - Compare methods by averaging over seeds and showing variance.
- What I think could be nice would be violin plots over initial populations that show how well the retrieved architectures are
    - Comparing this to random could show some interesting things I believe
"""

from pathlib import Path
import numpy as np
import pandas as pd


def load_run(path):
    """
    Load a single NAS experiment result.
    """

    data = np.load(path, allow_pickle=True)

    config = data["config"][0]
    result = data["result"][0]
    evaluations = data["evaluations"].tolist()

    rows = []

    for evaluation in evaluations:
        row = {}

        # experiment configuration
        row.update(config)

        # evaluation information
        row.update(evaluation)

        # final result information
        row["final_best_fitness"] = result["best_fitness"]
        row["num_evaluations"] = result["num_evaluations"]

        rows.append(row)

    return pd.DataFrame(rows)


def load_results(folder):
    """
    Load all experiment runs from a folder.
    """

    files = list(Path(folder).glob("*.npz"))

    dfs = []

    for file in files:
        print(f"Loading {file}")

        df = load_run(file)

        # keep filename for debugging
        df["file"] = file.name

        dfs.append(df)

    if not dfs:
        raise ValueError("No result files found")

    return pd.concat(
        dfs,
        ignore_index=True
    )

def analyze_per_run(results):
    """
    Compare warm-start methods for each dataset/seed combination.
    """

    main = results[
        (results["warmstart_strategy"].isin(
            ["task2vec", "simple", "random", "random_bank"]
        ))
    ].copy()


    for dataset in sorted(main["dataset"].unique()):
        for seed in sorted(main["seed"].unique()):

            run = main[
                (main["dataset"] == dataset) &
                (main["seed"] == seed)
            ]

            if len(run) == 0:
                continue

            print("\n" + "=" * 80)
            print(f"Dataset: {dataset}, Seed: {seed}")
            print("=" * 80)

            # Initial population
            initial = run[
                run["initial_population"] == True
            ]

            initial_stats = (
                initial
                .groupby("warmstart_strategy")["fitness"]
                .agg(["mean", "std"])
                .reset_index()
            )

            print("\nInitial population fitness:")
            print(initial_stats.to_string(index=False))


            # Final performance
            final = (
                run
                .groupby("file")
                .first()
                .reset_index()
            )

            final_stats = (
                final
                .groupby("warmstart_strategy")["final_best_fitness"]
                .agg(["mean", "std"])
                .reset_index()
            )

            print("\nFinal best fitness:")
            print(final_stats.to_string(index=False))

if __name__ == "__main__":
    results = load_results("submission/results")

    print(f"Loaded {len(results)} runs\n")

    """for file, df in results.groupby("file"):
        print("=" * 50)
        print("File:", file)
        print("Dataset:", df["dataset"].iloc[0])
        print("Strategy:", df["warmstart_strategy"].iloc[0])
        print("Seed:", df["seed"].iloc[0])
        print("Final best fitness:", df["final_best_fitness"].iloc[0])
        print("Evaluations:", df["num_evaluations"].iloc[0])

        cache_hits = df["cached"].sum()          # True counts as 1
        cache_rate = df["cached"].mean()         # Fraction of evaluations that were cached

        print("Cache hits:", cache_hits)
        print(f"Cache rate: {100*cache_rate:.1f}%")

        print(
            "Mean eval time:",
            df["time"].mean(),
            "seconds"
        )

        print(
            "Median eval time:",
            df["time"].median(),
            "seconds"
        )"""

    analyze_per_run(results)