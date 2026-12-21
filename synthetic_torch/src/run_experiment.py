
"""Run the PyTorch synthetic cooperative-perception experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.data import gaussian_map, make_agents
from src.fusion import (
    confidence_topk,
    full_sharing,
    random_topk,
    single_agent,
)
from src.metrics import communication_ratio, mse_to_ground_truth


def run_one(
    seed: int,
    keep_ratio: float,
    size: int = 48,
    occlusion_ratio: float = 0.3,
    device: str | torch.device = "cpu",
) -> tuple[dict, dict]:
    """
    Run one trial with four cooperative-perception methods.

    All methods use the same ground truth and agent observations.
    Random-TopK and Confidence-TopK use the same communication budget.
    """

    device = torch.device(device)

    generator = torch.Generator(device=device).manual_seed(seed)

    # 1. Generate synthetic ground truth and agent observations.
    truth = gaussian_map(size, generator, device=device)

    agent_a, agent_b = make_agents(
        truth,
        generator,
        occlusion_ratio,
    )

    # 2. Single-agent baseline.
    single = single_agent(agent_a)

    # 3. Full-sharing baseline.
    full = full_sharing(agent_a, agent_b)

    # 4. Random-TopK.
    random_result, random_mask = random_topk(
        agent_a,
        agent_b,
        keep_ratio,
        generator=generator,
    )

    # 5. Confidence-TopK.
    confidence_result, confidence_mask = confidence_topk(
        agent_a,
        agent_b,
        keep_ratio,
    )

    # 6. Collect all four methods.
    methods = {
        "single_agent": (
            single,
            0.0,
        ),
        "full_sharing": (
            full,
            1.0,
        ),
        "random_topk": (
            random_result,
            communication_ratio(random_mask),
        ),
        "confidence_topk": (
            confidence_result,
            communication_ratio(confidence_mask),
        ),
    }

    # 7. Calculate evaluation metrics.
    metrics = {
        name: {
            "mse_to_ground_truth": mse_to_ground_truth(
                prediction,
                truth,
            ),
            "communication_ratio": comm_ratio,
        }
        for name, (prediction, comm_ratio) in methods.items()
    }

    # 8. Save example feature maps.
    maps = {
        "truth": truth,
        "agent_a": agent_a,
        "agent_b": agent_b,
        "full_sharing": full,
        "random_topk": random_result,
        "confidence_topk": confidence_result,
        "random_mask": random_mask,
        "confidence_mask": confidence_mask,
    }

    return metrics, maps


def to_numpy(tensor: torch.Tensor):
    """Move a tensor to CPU only when preparing a Matplotlib image."""
    return tensor.detach().cpu().numpy()


def calculate_means(
    all_rows: list[dict],
    keep_ratios: list[float],
    methods: list[str],
) -> dict:
    """Calculate mean metrics for each method and communication budget."""

    means = {}

    for keep_ratio in keep_ratios:

        means[keep_ratio] = {}

        for method in methods:

            selected_rows = [
                row
                for row in all_rows
                if row["keep_ratio"] == keep_ratio
                and row["method"] == method
            ]

            means[keep_ratio][method] = {
                metric: sum(
                    row[metric] for row in selected_rows
                ) / len(selected_rows)
                for metric in (
                    "mse_to_ground_truth",
                    "communication_ratio",
                )
            }

    return means


def plot_mse(
    means: dict,
    keep_ratios: list[float],
    methods: list[str],
    output_dir: Path,
) -> Path:
    """Plot MSE versus communication budget."""

    fig, ax = plt.subplots(figsize=(9, 5))

    for method in methods:

        values = [
            means[r][method]["mse_to_ground_truth"]
            for r in keep_ratios
        ]

        ax.plot(
            [r * 100 for r in keep_ratios],
            values,
            marker="o",
            linewidth=2,
            label=method,
        )

    ax.set_title("MSE versus Communication Budget")
    ax.set_xlabel("Communication Budget (%)")
    ax.set_ylabel("Mean Squared Error")

    ax.set_xticks([r * 100 for r in keep_ratios])
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    output_path = output_dir / "mse_vs_budget.png"

    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    return output_path


def plot_communication(
    means: dict,
    keep_ratios: list[float],
    methods: list[str],
    output_dir: Path,
) -> Path:
    """Plot actual communication ratio versus communication budget."""

    fig, ax = plt.subplots(figsize=(9, 5))

    for method in methods:

        values = [
            means[r][method]["communication_ratio"] * 100
            for r in keep_ratios
        ]

        ax.plot(
            [r * 100 for r in keep_ratios],
            values,
            marker="o",
            linewidth=2,
            label=method,
        )

    ax.set_title("Actual Communication Ratio")
    ax.set_xlabel("Communication Budget (%)")
    ax.set_ylabel("Actual Communication Ratio (%)")

    ax.set_xticks([r * 100 for r in keep_ratios])
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    output_path = output_dir / "communication_vs_budget.png"

    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    return output_path


def plot_example_maps(
    example_maps: dict,
    output_dir: Path,
) -> Path:
    """Plot example feature maps and transmitted spatial masks."""

    display_items = [
        ("Ground Truth", example_maps["truth"]),
        ("Agent A Local View", example_maps["agent_a"]),
        ("Agent B Local View", example_maps["agent_b"]),
        ("Full Sharing", example_maps["full_sharing"]),
        ("Random TopK", example_maps["random_topk"]),
        ("Confidence TopK", example_maps["confidence_topk"]),
        (
            "Random Mask",
            example_maps["random_mask"].to(torch.float32),
        ),
        (
            "Confidence Mask",
            example_maps["confidence_mask"].to(torch.float32),
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13, 7))

    for axis, (title, tensor) in zip(
        axes.flat,
        display_items,
    ):
        axis.imshow(
            to_numpy(tensor),
            cmap="viridis",
        )

        axis.set_title(title)
        axis.axis("off")

    fig.tight_layout()

    output_path = output_dir / "example_maps.png"

    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    return output_path


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "PyTorch synthetic cooperative-perception experiment "
            "with four methods and multiple communication budgets."
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    # Support multiple communication budgets.
    parser.add_argument(
        "--keep-ratios",
        type=float,
        nargs="+",
        default=None,
        help="Communication budgets, e.g. 0.1 0.3 0.5 0.8",
    )

    # Keep compatibility with the old single-budget command.
    parser.add_argument(
        "--keep-ratio",
        type=float,
        default=None,
        help="Legacy argument for a single communication budget.",
    )

    parser.add_argument(
        "--occlusion-ratio",
        type=float,
        default=0.3,
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--size",
        type=int,
        default=48,
    )

    parser.add_argument(
        "--out-dir",
        default="results",
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
    )

    args = parser.parse_args()

    # Determine communication budgets.
    if args.keep_ratio is not None and args.keep_ratios is not None:
        parser.error(
            "Use either --keep-ratio or --keep-ratios, not both."
        )

    if args.keep_ratio is not None:
        keep_ratios = [args.keep_ratio]

    elif args.keep_ratios is not None:
        keep_ratios = args.keep_ratios

    else:
        keep_ratios = [0.1, 0.3, 0.5, 0.8]

    # Validate arguments.
    if not keep_ratios:
        raise ValueError("At least one keep ratio is required.")

    if any(
        not 0.0 < ratio <= 1.0
        for ratio in keep_ratios
    ):
        raise ValueError(
            "All keep ratios must be in (0, 1]."
        )

    if len(set(keep_ratios)) != len(keep_ratios):
        raise ValueError(
            "Keep ratios must not contain duplicates."
        )

    if args.trials < 1:
        raise ValueError("--trials must be >= 1.")

    if args.size < 1:
        raise ValueError("--size must be >= 1.")

    if not 0.0 <= args.occlusion_ratio <= 1.0:
        raise ValueError(
            "--occlusion-ratio must be in [0, 1]."
        )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable."
        )

    # Sort budgets for clearer plots and output.
    keep_ratios = sorted(keep_ratios)

    output_dir = Path(args.out_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    methods = [
        "single_agent",
        "full_sharing",
        "random_topk",
        "confidence_topk",
    ]

    all_rows = []
    example_maps = None

    # ==========================================
    # Run experiments under all communication budgets.
    # ==========================================

    print("=" * 60)
    print("PyTorch Cooperative Perception Experiment")
    print("=" * 60)

    print(f"Device: {args.device}")
    print(f"Trials per budget: {args.trials}")
    print(f"Communication budgets: {keep_ratios}")
    print(f"Occlusion ratio: {args.occlusion_ratio}")
    print(f"Feature map size: {args.size} x {args.size}")

    for keep_ratio in keep_ratios:

        print(
            f"\nRunning communication budget: "
            f"{keep_ratio:.0%}"
        )

        for trial in range(args.trials):

            seed = args.seed + trial

            metrics, maps = run_one(
                seed=seed,
                keep_ratio=keep_ratio,
                size=args.size,
                occlusion_ratio=args.occlusion_ratio,
                device=args.device,
            )

            # Save one representative example.
            if example_maps is None:
                example_maps = maps

            # Save all method-level results.
            for method, values in metrics.items():

                all_rows.append({
                    "trial": trial,
                    "method": method,
                    "mse_to_ground_truth":
                        values["mse_to_ground_truth"],
                    "communication_ratio":
                        values["communication_ratio"],
                    "keep_ratio": keep_ratio,
                    "seed": seed,
                    "occlusion_ratio": args.occlusion_ratio,
                })

            if (trial + 1) % 20 == 0 or trial + 1 == args.trials:
                print(
                    f"  Progress: {trial + 1}/{args.trials}"
                )

    # ==========================================
    # Save raw experimental data.
    # ==========================================

    csv_path = output_dir / "metrics.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(all_rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # ==========================================
    # Calculate mean metrics.
    # ==========================================

    means = calculate_means(
        all_rows,
        keep_ratios,
        methods,
    )

    # ==========================================
    # Generate figures.
    # ==========================================

    mse_path = plot_mse(
        means,
        keep_ratios,
        methods,
        output_dir,
    )

    comm_path = plot_communication(
        means,
        keep_ratios,
        methods,
        output_dir,
    )

    maps_path = plot_example_maps(
        example_maps,
        output_dir,
    )

    # ==========================================
    # Print final results.
    # ==========================================

    print("\n" + "=" * 60)
    print("Experiment completed!")
    print("=" * 60)

    print("\nSaved files:")
    print(f"CSV: {csv_path}")
    print(f"MSE plot: {mse_path}")
    print(f"Communication plot: {comm_path}")
    print(f"Feature maps: {maps_path}")

    print("\nMean metrics across trials:")

    for keep_ratio in keep_ratios:

        print(
            f"\nCommunication budget: {keep_ratio:.0%}"
        )

        print("-" * 75)

        print(
            f"{'Method':20s}"
            f"{'MSE':>18s}"
            f"{'Communication':>22s}"
        )

        for method in methods:

            result = means[keep_ratio][method]

            print(
                f"{method:20s}"
                f"{result['mse_to_ground_truth']:18.6f}"
                f"{result['communication_ratio']:21.3f}"
            )

    print("\nTotal experiment records:", len(all_rows))

    print("\nAll results have been saved successfully.")


if __name__ == "__main__":
    main()
