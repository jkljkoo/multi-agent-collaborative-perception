"""Run a reproducible occlusion-ratio ablation experiment.

This entry point keeps the original single-occlusion experiment untouched.
For every occlusion ratio it writes a standalone ``metrics.csv`` with one
row per trial, method, and communication budget.  The same trial seed
sequence is used for every occlusion ratio and budget, enabling paired
comparisons across conditions.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.run_experiment import run_one


METHODS = [
    "single_agent",
    "full_sharing",
    "random_topk",
    "confidence_topk",
]

DISPLAY_NAMES = {
    "single_agent": "Single-Agent",
    "full_sharing": "Full-Sharing",
    "random_topk": "Random-TopK",
    "confidence_topk": "Confidence-TopK",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Occlusion-ratio ablation for cooperative perception."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument(
        "--keep-ratios",
        type=float,
        nargs="+",
        default=[0.1, 0.3, 0.5, 0.8],
    )
    parser.add_argument(
        "--occlusion-ratios",
        type=float,
        nargs="+",
        default=[0.1, 0.3, 0.5],
    )
    parser.add_argument("--out-dir", default="results_occlusion_ablation")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> tuple[list[float], list[float]]:
    if args.trials < 1:
        raise ValueError("--trials must be >= 1.")
    if args.size < 1:
        raise ValueError("--size must be >= 1.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    keep_ratios = sorted(args.keep_ratios)
    occlusion_ratios = sorted(args.occlusion_ratios)
    for name, values, lower, upper in (
        ("keep ratios", keep_ratios, 0.0, 1.0),
        ("occlusion ratios", occlusion_ratios, 0.0, 1.0),
    ):
        if not values:
            raise ValueError(f"At least one {name[:-1]} is required.")
        if any(not lower < value <= upper for value in values) and name == "keep ratios":
            raise ValueError("All keep ratios must be in (0, 1].")
        if any(not lower <= value <= upper for value in values) and name == "occlusion ratios":
            raise ValueError("All occlusion ratios must be in [0, 1].")
        if len(set(values)) != len(values):
            raise ValueError(f"{name.capitalize()} must not contain duplicates.")
    return keep_ratios, occlusion_ratios


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[float, float, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["occlusion_ratio"], row["keep_ratio"], row["method"])].append(row)

    summary_rows = []
    for (occlusion_ratio, keep_ratio, method), group in sorted(grouped.items()):
        n = len(group)
        mean_mse = sum(row["mse_to_ground_truth"] for row in group) / n
        mse_std = math.sqrt(
            sum((row["mse_to_ground_truth"] - mean_mse) ** 2 for row in group)
            / n
        )
        summary_rows.append({
            "occlusion_ratio": occlusion_ratio,
            "keep_ratio": keep_ratio,
            "method": method,
            "trials": n,
            "mean_mse_to_ground_truth": mean_mse,
            "std_mse_to_ground_truth": mse_std,
            "mean_communication_ratio": (
                sum(row["communication_ratio"] for row in group) / n
            ),
        })
    return summary_rows


def plot_metric(
    summary_rows: list[dict],
    keep_ratios: list[float],
    occlusion_ratios: list[float],
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    n_budgets = len(keep_ratios)
    ncols = min(4, n_budgets)
    nrows = math.ceil(n_budgets / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows), sharex=True)

    if nrows == 1 and ncols == 1:
        grid = [[axes]]
    elif nrows == 1:
        grid = [list(axes)]
    elif ncols == 1:
        grid = [[axis] for axis in axes]
    else:
        grid = axes

    flat_axes = [axis for row in grid for axis in row]

    lookup = {
        (row["occlusion_ratio"], row["keep_ratio"], row["method"]): row
        for row in summary_rows
    }
    for axis, keep_ratio in zip(flat_axes, keep_ratios):
        for method in METHODS:
            values = [
                lookup[(occlusion, keep_ratio, method)][metric]
                for occlusion in occlusion_ratios
            ]
            axis.plot(
                [ratio * 100 for ratio in occlusion_ratios],
                values,
                marker="o",
                linewidth=2,
                label=DISPLAY_NAMES[method],
            )
        axis.set_title(f"Communication budget: {keep_ratio:.0%}")
        axis.set_xticks([ratio * 100 for ratio in occlusion_ratios])
        axis.grid(True, alpha=0.3)

    for axis in flat_axes[n_budgets:]:
        axis.set_visible(False)

    for i in range(nrows):
        grid[i][0].set_ylabel(ylabel)
    for j in range(ncols):
        grid[nrows - 1][j].set_xlabel("Occlusion ratio (%)")

    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.suptitle(title, y=0.995)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def verify_rows(
    rows: list[dict],
    trials: int,
    keep_ratios: list[float],
    occlusion_ratios: list[float],
) -> None:
    expected = trials * len(keep_ratios) * len(occlusion_ratios) * len(METHODS)
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} rows, wrote {len(rows)}.")
    for row in rows:
        if not all(math.isfinite(float(row[key])) for key in (
            "mse_to_ground_truth", "communication_ratio",
        )):
            raise RuntimeError(f"Non-finite metric found: {row}")
        if not 0.0 <= row["communication_ratio"] <= 1.0:
            raise RuntimeError(f"Invalid communication ratio: {row}")
        expected_ratio = {
            "single_agent": 0.0,
            "full_sharing": 1.0,
        }.get(row["method"])
        if expected_ratio is not None and row["communication_ratio"] != expected_ratio:
            raise RuntimeError(f"Unexpected baseline communication ratio: {row}")


def main() -> None:
    args = parse_args()
    keep_ratios, occlusion_ratios = validate_args(args)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    print("=" * 60)
    print("PyTorch Cooperative Perception: Occlusion Ablation")
    print("=" * 60)
    print(f"Device: {args.device}")
    print(f"Trials per condition: {args.trials}")
    print(f"Communication budgets: {keep_ratios}")
    print(f"Occlusion ratios: {occlusion_ratios}")
    print(f"Seed schedule: {args.seed} through {args.seed + args.trials - 1}")

    for occlusion_ratio in occlusion_ratios:
        rows_for_occlusion: list[dict] = []
        print(f"\nRunning occlusion ratio: {occlusion_ratio:.0%}")
        for keep_ratio in keep_ratios:
            print(f"  Communication budget: {keep_ratio:.0%}")
            for trial in range(args.trials):
                seed = args.seed + trial
                metrics, _ = run_one(
                    seed=seed,
                    keep_ratio=keep_ratio,
                    size=args.size,
                    occlusion_ratio=occlusion_ratio,
                    device=args.device,
                )
                for method, values in metrics.items():
                    row = {
                        "trial": trial,
                        "seed": seed,
                        "method": method,
                        "mse_to_ground_truth": values["mse_to_ground_truth"],
                        "communication_ratio": values["communication_ratio"],
                        "keep_ratio": keep_ratio,
                        "occlusion_ratio": occlusion_ratio,
                    }
                    rows_for_occlusion.append(row)
                    all_rows.append(row)
            print(f"    Progress: {args.trials}/{args.trials}")

        per_occlusion_dir = output_dir / f"occlusion_{occlusion_ratio:.0%}"
        per_occlusion_dir.mkdir(exist_ok=True)
        write_csv(
            per_occlusion_dir / "metrics.csv",
            rows_for_occlusion,
            list(rows_for_occlusion[0]),
        )

    verify_rows(all_rows, args.trials, keep_ratios, occlusion_ratios)
    summary_rows = summarize(all_rows)
    write_csv(output_dir / "metrics_all.csv", all_rows, list(all_rows[0]))
    write_csv(output_dir / "summary_metrics.csv", summary_rows, list(summary_rows[0]))
    plot_metric(
        summary_rows, keep_ratios, occlusion_ratios,
        "mean_mse_to_ground_truth", "Mean squared error",
        "MSE by Occlusion Ratio and Communication Budget",
        output_dir / "mse_by_occlusion_and_budget.png",
    )
    plot_metric(
        summary_rows, keep_ratios, occlusion_ratios,
        "mean_communication_ratio", "Mean communication ratio",
        "Actual Communication Ratio by Occlusion and Budget",
        output_dir / "communication_by_occlusion_and_budget.png",
    )

    print("\nExperiment completed and verified.")
    print(f"Total records: {len(all_rows)}")
    print(f"Combined raw CSV: {output_dir / 'metrics_all.csv'}")
    print(f"Summary CSV: {output_dir / 'summary_metrics.csv'}")


if __name__ == "__main__":
    main()
