#!/usr/bin/env python3
"""Plot NAS warm-start / architecture-selection search results.

Reads the ``*.npz`` result files produced by ``run_experiment.py`` (both the
time-budgeted runs in ``submission/results`` and the evaluation-budgeted runs
in ``submission/results/v2``) and renders comparison plots.

Runs were parallelised across cluster nodes with very different compute
speed, so wall-clock time is not a fair x-axis across seeds/strategies for a
fixed *time* budget — the number of evaluations is.

Usage
-----
    python tools/plot_results.py                          # process submission/results/
    python tools/plot_results.py --results_dir path/to/v2  # process a single directory
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

STRATEGY_ORDER = [
    "task2vec_weighted",
    "task2vec_top",
    "task2vec_random",
    "random_weighted",
    "random_bank_weighted",
    "simple_weighted",
]
STRATEGY_LABELS = {
    "task2vec_weighted": "Task2Vec (weighted)",
    "task2vec_top": "Task2Vec (top-k)",
    "task2vec_random": "Task2Vec (random pick)",
    "random_weighted": "Random neighbours",
    "random_bank_weighted": "Random bank",
    "simple_weighted": "Simple embedding",
}
STRATEGY_COLORS = {
    "task2vec_weighted": "#2a78d6",
    "task2vec_top": "#eb6834",
    "task2vec_random": "#1baf7a",
    "random_weighted": "#eda100",
    "random_bank_weighted": "#e87ba4",
    "simple_weighted": "#008300",
}


MAIN_STRATEGIES = [s for s in STRATEGY_ORDER
                    if s in {"task2vec_weighted", "random_weighted", "random_bank_weighted", "simple_weighted"}]
ABLATION_SELECTION_STRATEGIES = [s for s in STRATEGY_ORDER
                                  if s in {"task2vec_weighted", "task2vec_top", "task2vec_random"}]

DATASET_ORDER = ["cifar10", "fashion_mnist", "svhn"]
DATASET_TITLES = {
    "cifar10": "CIFAR-10",
    "fashion_mnist": "Fashion-MNIST",
    "svhn": "SVHN",
}

FNAME_RE = re.compile(
    r"^(?P<dataset>cifar10|fashion_mnist|svhn)_"
    r"(?P<strategy>.+)_n(?P<n>\d+)_a(?P<a>\d+)_r(?P<r>\d+)_"
    r"(?P<budget>t[\d.]+|eval\d+)_seed(?P<seed>\d+)\.npz$"
)


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(alpha=0.6, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK)


def save_plot(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {path}")


def parse_run(path: Path) -> Optional[dict]:
    m = FNAME_RE.match(path.name)
    if not m:
        return None
    gd = m.groupdict()
    return {
        "path": path,
        "dataset": gd["dataset"],
        "strategy": gd["strategy"],
        "n": int(gd["n"]),
        "a": int(gd["a"]),
        "r": int(gd["r"]),
        "budget": gd["budget"],
        "seed": int(gd["seed"]),
    }


def load_run(run: dict) -> dict:
    d = np.load(run["path"], allow_pickle=True)
    evaluations = d["evaluations"]
    best_fitness = np.array([e["best_fitness"] for e in evaluations], dtype=float)
    fitness = np.array([e["fitness"] for e in evaluations], dtype=float)
    abs_time = np.array([e["absolute_time"] for e in evaluations], dtype=float)
    cached = np.array([e["cached"] for e in evaluations], dtype=bool)
    initial_pop_mask = np.array([e["initial_population"] for e in evaluations], dtype=bool)
    n_evals = np.arange(1, len(best_fitness) + 1)

    # Cache hits are free (no model training) — the fair "search cost" axis
    # counts only the real (non-cached) evaluations
    real_mask = ~cached
    best_fitness_real = best_fitness[real_mask]
    n_real_evals = np.arange(1, len(best_fitness_real) + 1)

    run = dict(run)
    run.update(
        n_evals=n_evals,
        best_fitness=best_fitness,
        abs_time=abs_time,
        cache_rate=cached.mean() if len(cached) else 0.0,
        n_real_evals=n_real_evals,
        best_fitness_real=best_fitness_real,
        initial_pop_fitness=fitness[initial_pop_mask],
        config=d["config"][0],
        result=d["result"][0],
    )
    return run


def discover_runs(results_dir: Path) -> List[dict]:
    runs = []
    for p in sorted(results_dir.glob("*.npz")):
        parsed = parse_run(p)
        if parsed is None:
            print(f"  (skipping unrecognised filename: {p.name})")
            continue
        runs.append(load_run(parsed))
    return runs


def main_budget_tag(runs: List[dict]) -> str:
    """Most common budget tag among the default (n=5, a=5) configs."""
    tags = [r["budget"] for r in runs if r["n"] == 5 and r["a"] == 5]
    return max(set(tags), key=tags.count)


def forward_fill_stack(curves: List[np.ndarray]) -> np.ndarray:
    """Stack curves of unequal length, holding each one's last value forward.

    Valid here because ``best_fitness`` is a running max: a seed that
    stopped early simply hadn't improved on its last value yet.
    """
    max_len = max(len(c) for c in curves)
    out = np.empty((len(curves), max_len))
    for i, c in enumerate(curves):
        out[i, : len(c)] = c
        out[i, len(c):] = c[-1]
    return out


def aggregate_by_evals(group: List[dict], y_key: str = "best_fitness") -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    stacked = forward_fill_stack([r[y_key] for r in group])
    x = np.arange(1, stacked.shape[1] + 1)
    return x, stacked.mean(axis=0), stacked.std(axis=0), len(group)


def group_by(runs: List[dict], *keys: str) -> Dict[Tuple, List[dict]]:
    groups: Dict[Tuple, List[dict]] = {}
    for r in runs:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    return groups


def shade_curve(ax: plt.Axes, x: np.ndarray, mean: np.ndarray, std: np.ndarray,
                 label: str, color: str) -> None:
    ax.plot(x, mean, label=label, color=color, linewidth=2)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)


def plot_strategy_comparison(runs: List[dict], budget: str, output_dir: Path,
                              budget_label: str, y_key: str = "best_fitness",
                              x_key: str = "n_evals", x_label: str = "Number of evaluations",
                              filename: str = "strategy_curve_main.png",
                              caption: str = "(mean ± std across seeds, x-axis = evaluations, not wall-clock time)",
                              strategies: List[str] = MAIN_STRATEGIES,
                              group_title: str = "Warm-start strategy",
                              skip_initial_population: bool = True) -> None:
    """Search-progress curve. The initial population (the first
    ``population_size`` evaluations) is dropped by default, since its
    quality is already shown separately by ``plot_initial_population_quality``
    — including it here would just repeat that comparison as a flat run-in.
    """
    default_runs = [r for r in runs if r["n"] == 5 and r["a"] == 5 and r["budget"] == budget]
    groups = group_by(default_runs, "dataset", "strategy")

    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.5), sharey=False)
    for ax, dataset in zip(axes, DATASET_ORDER):
        for strategy in strategies:
            key = (dataset, strategy)
            if key not in groups:
                continue
            x, mean, std, n_seeds = aggregate_by_evals(groups[key], y_key=y_key)
            if skip_initial_population:
                population_size = int(groups[key][0]["config"]["population_size"])
                keep = x >= population_size
                x, mean, std = x[keep], mean[keep], std[keep]
            shade_curve(ax, x, mean, std, STRATEGY_LABELS[strategy], STRATEGY_COLORS[strategy])
        ax.set_title(f"{DATASET_TITLES[dataset]}", fontsize=11, fontweight="bold")
        ax.set_xlabel(x_label)
        _style_axes(ax)
    axes[0].set_ylabel("Best fitness (accuracy)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(strategies),
               bbox_to_anchor=(0.5, 1.08), frameon=False, fontsize=9)
    fig.suptitle(
        f"{group_title} comparison — {budget_label}\n{caption}",
        y=1.16, fontsize=10, color=INK_SECONDARY,
    )
    save_plot(fig, output_dir / filename)


def plot_final_bars(runs: List[dict], budget: str, output_dir: Path, budget_label: str,
                     strategies: List[str] = MAIN_STRATEGIES, group_title: str = "Warm-start strategy",
                     filename: str = "final_accuracy_main.png") -> None:
    """Dot + errorbar per strategy, not a zero-baseline bar chart: final
    accuracies sit within a narrow band (e.g. 0.69-0.71), which a bar chart
    would hide — dots don't imply a baseline, so the y-axis can zoom in.
    """
    default_runs = [r for r in runs if r["n"] == 5 and r["a"] == 5 and r["budget"] == budget]
    groups = group_by(default_runs, "dataset", "strategy")

    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.5), sharey=False)
    for ax, dataset in zip(axes, DATASET_ORDER):
        for i, strategy in enumerate(strategies):
            key = (dataset, strategy)
            if key not in groups:
                continue
            finals = np.array([r["best_fitness"][-1] for r in groups[key]])
            ax.errorbar(i, finals.mean(), yerr=finals.std(), fmt="o", markersize=8,
                        capsize=4, color=STRATEGY_COLORS[strategy], elinewidth=1.5,
                        label=STRATEGY_LABELS[strategy])
        ax.set_title(DATASET_TITLES[dataset], fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels([STRATEGY_LABELS[s] for s in strategies], rotation=35, ha="right")
        ax.set_xlim(-0.6, len(strategies) - 0.4)
        _style_axes(ax)
    axes[0].set_ylabel("Final best fitness (accuracy)")
    fig.suptitle(f"Final search result by {group_title.lower()} — {budget_label}\n"
                 "(mean ± std across seeds; y-axis zoomed — not a zero baseline)",
                 y=1.1, fontsize=10, color=INK_SECONDARY)
    plt.tight_layout()
    save_plot(fig, output_dir / filename)


def plot_initial_population_quality(runs: List[dict], budget: str, output_dir: Path, budget_label: str,
                                     strategies: List[str] = MAIN_STRATEGIES,
                                     group_title: str = "Warm-start strategy",
                                     filename: str = "initial_population_main.png") -> None:
    """Pools every initial-population architecture's raw fitness (not best-so-far)
    across all seeds of a (dataset, strategy) group into one mean/std, showing
    whether retrieved architectures beat random before any search happens.
    """
    default_runs = [r for r in runs if r["n"] == 5 and r["a"] == 5 and r["budget"] == budget]
    groups = group_by(default_runs, "dataset", "strategy")

    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.5), sharey=False)
    for ax, dataset in zip(axes, DATASET_ORDER):
        for i, strategy in enumerate(strategies):
            key = (dataset, strategy)
            if key not in groups or not any(len(r["initial_pop_fitness"]) for r in groups[key]):
                continue
            pooled = np.concatenate([r["initial_pop_fitness"] for r in groups[key]])
            ax.errorbar(i, pooled.mean(), yerr=pooled.std(), fmt="o", markersize=8,
                        capsize=4, color=STRATEGY_COLORS[strategy], elinewidth=1.5,
                        label=STRATEGY_LABELS[strategy])
        ax.set_title(DATASET_TITLES[dataset], fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels([STRATEGY_LABELS[s] for s in strategies], rotation=35, ha="right")
        ax.set_xlim(-0.6, len(strategies) - 0.4)
        _style_axes(ax)
    axes[0].set_ylabel("Initial-population fitness (accuracy)")
    fig.suptitle(
        f"Retrieved initial-population quality by {group_title.lower()} — {budget_label}\n"
        "(mean ± std over every initial-population architecture, pooled across seeds, before any search)",
        y=1.1, fontsize=10, color=INK_SECONDARY,
    )
    plt.tight_layout()
    save_plot(fig, output_dir / filename)


def plot_time_budget_ablation(runs: List[dict], output_dir: Path,
                               strategy: str = "task2vec_weighted") -> None:
    """Time-budget ablation. Applies to results/ only (time-budgeted runs) —
    the same ablation for the evaluation-budgeted runs in v2/ has no time axis.
    """
    budgets = sorted({r["budget"] for r in runs if r["budget"].startswith("t")},
                      key=lambda b: float(b[1:]))
    if len(budgets) < 2:
        return
    colors = plt.cm.plasma(np.linspace(0.15, 0.75, len(budgets)))

    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.5))
    for ax, dataset in zip(axes, DATASET_ORDER):
        for budget, color in zip(budgets, colors):
            group = [r for r in runs if r["dataset"] == dataset and r["strategy"] == strategy
                     and r["n"] == 5 and r["a"] == 5 and r["budget"] == budget]
            if not group:
                continue
            x, mean, std, n_seeds = aggregate_by_evals(group)
            hours = float(budget[1:])
            shade_curve(ax, x, mean, std, f"{hours:g}h budget", color)
        ax.set_title(DATASET_TITLES[dataset], fontsize=11, fontweight="bold")
        ax.set_xlabel("Number of evaluations")
        _style_axes(ax)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("Best fitness (accuracy)")
    fig.suptitle(
        f"Effect of time budget on search progress — {STRATEGY_LABELS[strategy]}\n"
        "A shorter time budget also means far fewer evaluations reached.",
        y=1.08, fontsize=10, color=INK_SECONDARY,
    )
    save_plot(fig, output_dir / "time_budget_ablation.png")


def plot_neighbour_config_ablation(runs: List[dict], output_dir: Path,
                                    dataset: str = "cifar10",
                                    strategy: str = "task2vec_weighted",
                                    budget: str = "t4.0") -> None:
    configs = sorted({(r["n"], r["a"]) for r in runs
                      if r["dataset"] == dataset and r["strategy"] == strategy and r["budget"] == budget})
    if len(configs) < 2:
        return
    colors = plt.cm.cividis(np.linspace(0.15, 0.75, len(configs)))

    fig, ax = plt.subplots(figsize=(7, 5))
    for (n, a), color in zip(configs, colors):
        group = [r for r in runs if r["dataset"] == dataset and r["strategy"] == strategy
                 and r["budget"] == budget and r["n"] == n and r["a"] == a]
        x, mean, std, n_seeds = aggregate_by_evals(group)
        shade_curve(ax, x, mean, std, f"n={n} neighbours, a={a} archs/neighbour", color)
    ax.set_xlabel("Number of evaluations")
    ax.set_ylabel("Best fitness (accuracy)")
    ax.set_title(f"Neighbour-count vs. archs-per-neighbour — {DATASET_TITLES[dataset]}, "
                 f"{STRATEGY_LABELS[strategy]}", fontsize=10, fontweight="bold")
    _style_axes(ax)
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    save_plot(fig, output_dir / "neighbour_config_ablation.png")


def process_dir(results_dir: Path) -> None:
    print(f"\n=== {results_dir} ===")
    runs = discover_runs(results_dir)
    if not runs:
        print("  no result files found, skipping")
        return

    budget = main_budget_tag(runs)
    budget_label = f"{float(budget[1:]):g}h time budget" if budget.startswith("t") \
        else f"{budget[4:]} evaluation budget"
    print(f"  {len(runs)} runs loaded, main budget tag = {budget!r} ({budget_label})")

    cache_rates = np.array([r["cache_rate"] for r in runs])
    print(f"  cached-evaluation share: mean={cache_rates.mean():.1%}, "
          f"min={cache_rates.min():.1%}, max={cache_rates.max():.1%} "
          f"(cache hits are free - they inflate the raw 'evaluations' axis; "
          f"see *_real_evals.png)")

    output_dir = results_dir / "plots"

    # All-strategies overview (all 6 lines together) — kept alongside the
    # split main/ablation views below.
    plot_strategy_comparison(
        runs, budget, output_dir, budget_label, strategies=STRATEGY_ORDER,
        group_title="Warm-start / architecture-selection",
        y_key="best_fitness_real", x_key="n_real_evals",
        x_label="Number of real (non-cached) evaluations",
        filename="strategy_comparison_by_dataset_real_evals.png",
        caption="(mean ± std across seeds; cache hits and the initial population excluded — "
                "x-axis starts after warm-start, counting only real model trainings)",
    )
    plot_final_bars(
        runs, budget, output_dir, budget_label, strategies=STRATEGY_ORDER,
        group_title="Warm-start / architecture-selection",
        filename="strategy_comparison_final_bars.png",
    )
    plot_initial_population_quality(
        runs, budget, output_dir, budget_label, strategies=STRATEGY_ORDER,
        group_title="Warm-start / architecture-selection",
        filename="initial_population_all_strategies.png",
    )

    groups = [
        (MAIN_STRATEGIES, "Warm-start strategy", "main"),
        (ABLATION_SELECTION_STRATEGIES, "Architecture-selection method", "ablation_selection"),
    ]
    for strategies, group_title, suffix in groups:
        plot_strategy_comparison(
            runs, budget, output_dir, budget_label, strategies=strategies, group_title=group_title,
            y_key="best_fitness_real", x_key="n_real_evals",
            x_label="Number of evaluations",
            filename=f"strategy_curve_{suffix}_real_evals.png",
            caption="(mean ± std across seeds; cache hits and the initial population excluded — "
                "x-axis starts after warm-start, counting only real model trainings)",
        )
        plot_final_bars(runs, budget, output_dir, budget_label, strategies=strategies, group_title=group_title,
                         filename=f"final_accuracy_{suffix}.png")
        plot_initial_population_quality(runs, budget, output_dir, budget_label, strategies=strategies,
                                         group_title=group_title, filename=f"initial_population_{suffix}.png")

    if budget.startswith("t"):
        plot_time_budget_ablation(runs, output_dir)
        plot_neighbour_config_ablation(runs, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot NAS search results")
    parser.add_argument(
        "--results_dir", default=None,
        help="Specific results directory to process (default: this dir and v2/ subdir)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if args.results_dir:
        dirs = [Path(args.results_dir).resolve()]
    else:
        dirs = [repo_root / "submission" / "results"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
    })

    for d in dirs:
        process_dir(d)

    print("\nDone.")


if __name__ == "__main__":
    main()
