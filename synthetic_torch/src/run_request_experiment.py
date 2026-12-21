"""Request-aware spatial confidence with tunable strength alpha.

    confidence = normalize(|B|) * (1 - alpha * normalize(|A|))

alpha = 0   -> plain |B|            (Confidence-TopK)
alpha = 1   -> pure request map     (Where2comm R = 1 - C)
alpha in between trades off "repair what A lacks" against "cover uniformly".

Run:
    python -m src.run_request_experiment --trials 100 --alphas 0.3 0.5 1.0
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from src.data import gaussian_map, make_agents
from src.fusion import (
    confidence_topk,
    full_sharing,
    fuse_with_mask,
    random_topk,
    single_agent,
    topk_mask,
)
from src.metrics import communication_ratio, mse_to_ground_truth

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE_LABELS = {
    "single_agent": "Single-Agent",
    "full_sharing": "Full-Sharing",
    "random_topk": "Random-TopK",
    "confidence_topk": "Confidence-TopK (|B|)",
}
BASE_COLORS = {
    "single_agent": "#949494",
    "full_sharing": "#5A5A5A",
    "random_topk": "#4C78A8",
    "confidence_topk": "#E4572E",
}
ALPHA_COLORS = {0.3: "#7B1FA2", 0.5: "#2E7D32", 1.0: "#00695C"}

OCC_NAMES = {0.1: "轻遮挡 10%", 0.3: "中遮挡 30%", 0.5: "重遮挡 50%"}


def request_confidence(
    agent_a: torch.Tensor,
    agent_b: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    eps = 1e-8
    a = agent_a.abs()
    b = agent_b.abs()
    a_n = a / (a.max() + eps)
    b_n = b / (b.max() + eps)
    return b_n * (1.0 - alpha * a_n)


def request_topk(
    agent_a: torch.Tensor,
    agent_b: torch.Tensor,
    keep_ratio: float,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    confidence = request_confidence(agent_a, agent_b, alpha)
    mask = topk_mask(confidence, keep_ratio)
    return fuse_with_mask(agent_a, agent_b, mask), mask


def run_one(
    seed: int,
    keep_ratio: float,
    size: int,
    occlusion_ratio: float,
    alphas: list[float],
    device: torch.device,
) -> dict:
    generator = torch.Generator(device=device).manual_seed(seed)

    truth = gaussian_map(size, generator, device=device)
    agent_a, agent_b = make_agents(truth, generator, occlusion_ratio)

    random_result, random_mask = random_topk(
        agent_a, agent_b, keep_ratio, generator=generator
    )
    confidence_result, confidence_mask = confidence_topk(
        agent_a, agent_b, keep_ratio
    )

    preds: dict[str, tuple[torch.Tensor, float]] = {
        "single_agent": (single_agent(agent_a), 0.0),
        "full_sharing": (full_sharing(agent_a, agent_b), 1.0),
        "random_topk": (random_result, communication_ratio(random_mask)),
        "confidence_topk": (
            confidence_result,
            communication_ratio(confidence_mask),
        ),
    }

    for alpha in alphas:
        fused, mask = request_topk(agent_a, agent_b, keep_ratio, alpha)
        preds[f"request_a{alpha:g}"] = (fused, communication_ratio(mask))

    return {
        name: {
            "mse_to_ground_truth": mse_to_ground_truth(pred, truth),
            "communication_ratio": comm,
        }
        for name, (pred, comm) in preds.items()
    }


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    try:
        w_p = float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        w_p = float("nan")
    return {
        "mean_diff": mean,
        "ci_low": mean - t_crit * se,
        "ci_high": mean + t_crit * se,
        "cohens_d": mean / sd if sd > 0 else float("nan"),
        "win_rate": float((diff < 0).mean()),
        "t_p": float(stats.ttest_rel(a, b).pvalue),
        "wilcoxon_p": w_p,
    }


def method_label(name: str) -> str:
    if name in BASE_LABELS:
        return BASE_LABELS[name]
    alpha = name.replace("request_a", "")
    return f"Request α={alpha}"


def method_color(name: str) -> str:
    if name in BASE_COLORS:
        return BASE_COLORS[name]
    alpha = float(name.replace("request_a", ""))
    return ALPHA_COLORS.get(alpha, "#00695C")


def plot_mse(
    rows: list[dict],
    keep_ratios: list[float],
    occlusion_ratios: list[float],
    methods: list[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), sharey=True)
    for ax, occ in zip(axes, occlusion_ratios):
        for method in methods:
            means = [
                float(np.mean([
                    r["mse_to_ground_truth"]
                    for r in rows
                    if r["method"] == method
                    and np.isclose(r["occlusion_ratio"], occ)
                    and np.isclose(r["keep_ratio"], keep)
                ]))
                for keep in keep_ratios
            ]
            xs = [k * 100 for k in keep_ratios]
            if method in ("single_agent", "full_sharing"):
                ax.axhline(
                    means[0],
                    color=method_color(method),
                    linestyle=":" if method == "single_agent" else "--",
                    linewidth=1.4,
                    label=method_label(method),
                )
            else:
                ax.plot(
                    xs,
                    means,
                    marker="o",
                    markersize=5,
                    linewidth=2,
                    color=method_color(method),
                    label=method_label(method),
                )
        ax.set_title(OCC_NAMES[occ], fontweight="bold")
        ax.set_xlabel("通信预算 (%)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("MSE（对真值特征图）")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "α 折中扫描：confidence = |B|·(1 − α·|A|)，100 trials",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_alpha_gap(
    summary: list[dict],
    alphas: list[float],
    out_path: Path,
) -> None:
    """Gap vs Confidence for each alpha, split by occlusion."""
    occ_levels = sorted({s["occlusion_ratio"] for s in summary})
    fig, axes = plt.subplots(1, len(occ_levels), figsize=(16, 4.5), sharey=True)
    if len(occ_levels) == 1:
        axes = [axes]
    for ax, occ in zip(axes, occ_levels):
        for alpha in alphas:
            name = f"request_a{alpha:g}"
            sub = [
                s for s in summary
                if np.isclose(s["occlusion_ratio"], occ)
                and s["method"] == name
                and s["pair"] == "vs confidence_topk"
            ]
            sub.sort(key=lambda s: s["keep_ratio"])
            xs = [s["keep_ratio"] * 100 for s in sub]
            ys = [s["mean_diff"] * 1e3 for s in sub]
            lo = [s["mean_diff"] * 1e3 - s["ci_low"] * 1e3 for s in sub]
            hi = [s["ci_high"] * 1e3 - s["mean_diff"] * 1e3 for s in sub]
            ax.errorbar(
                xs, ys, yerr=np.vstack([lo, hi]),
                marker="o", markersize=5, capsize=3, linewidth=1.8,
                color=method_color(name), label=f"α={alpha:g}",
            )
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(OCC_NAMES[occ], fontweight="bold")
        ax.set_xlabel("通信预算 (%)")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel(r"配对 MSE 差值 Request − Confidence ($\times10^{-3}$)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "α 相对 |B| 基线的净收益（负值 = Request 更优）",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument(
        "--alphas", type=float, nargs="+", default=[0.3, 0.5, 1.0]
    )
    parser.add_argument(
        "--keep-ratios", type=float, nargs="+",
        default=[0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8],
    )
    parser.add_argument(
        "--occlusion-ratios", type=float, nargs="+", default=[0.1, 0.3, 0.5]
    )
    parser.add_argument("--out-dir", default="results_request_alpha")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    keep_ratios = sorted(args.keep_ratios)
    occlusion_ratios = sorted(args.occlusion_ratios)
    alphas = sorted(args.alphas)

    methods = [
        "single_agent", "full_sharing", "random_topk", "confidence_topk",
    ] + [f"request_a{a:g}" for a in alphas]

    rows: list[dict] = []

    print("=" * 72)
    print("Alpha sweep: confidence = |B|*(1 - alpha*|A|)")
    print("=" * 72)
    print(f"device={args.device} trials={args.trials} alphas={alphas}")

    for occ in occlusion_ratios:
        print(f"\n[occlusion {occ:.0%}]")
        for keep in keep_ratios:
            for trial in range(args.trials):
                metrics = run_one(
                    args.seed + trial, keep, args.size, occ, alphas, device
                )
                for method, values in metrics.items():
                    rows.append({
                        "occlusion_ratio": occ,
                        "keep_ratio": keep,
                        "trial": trial,
                        "seed": args.seed + trial,
                        "method": method,
                        "mse_to_ground_truth": values["mse_to_ground_truth"],
                        "communication_ratio": values["communication_ratio"],
                    })
            print(f"  budget {keep:>4.0%} done")

    csv_path = out_dir / "metrics_alpha.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: list[dict] = []
    for occ in occlusion_ratios:
        for keep in keep_ratios:
            cells = {
                m: np.array([
                    r["mse_to_ground_truth"]
                    for r in rows
                    if r["method"] == m
                    and np.isclose(r["occlusion_ratio"], occ)
                    and np.isclose(r["keep_ratio"], keep)
                ])
                for m in methods
            }
            for alpha in alphas:
                name = f"request_a{alpha:g}"
                for base in ("confidence_topk", "random_topk"):
                    st = paired_stats(cells[name], cells[base])
                    summary.append({
                        "occlusion_ratio": occ,
                        "keep_ratio": keep,
                        "alpha": alpha,
                        "method": name,
                        "pair": f"vs {base}",
                        "n_trials": len(cells[name]),
                        "mean_mse": float(cells[name].mean()),
                        "mean_mse_base": float(cells[base].mean()),
                        "mean_diff": st["mean_diff"],
                        "ci_low": st["ci_low"],
                        "ci_high": st["ci_high"],
                        "cohens_d": st["cohens_d"],
                        "win_rate": st["win_rate"],
                        "relative_gain_pct": 100.0
                        * (cells[base].mean() - cells[name].mean())
                        / cells[base].mean(),
                        "t_p": st["t_p"],
                        "wilcoxon_p": st["wilcoxon_p"],
                    })

    sum_path = out_dir / "summary_alpha.csv"
    with sum_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    plot_mse(
        rows, keep_ratios, occlusion_ratios, methods,
        out_dir / "fig_alpha_mse.png",
    )
    plot_alpha_gap(summary, alphas, out_dir / "fig_alpha_gap.png")

    for tag in ("vs confidence_topk", "vs random_topk"):
        print("\n" + "=" * 78)
        print(f"{tag}  (MSE x1e-3, negative = Request better)")
        print("=" * 78)
        head = (
            f"{'occ':>5} {'budget':>7} {'alpha':>6} {'req':>8}"
            f" {'base':>8} {'diff':>8} {'95%CI':>17} {'d':>7} {'win':>6} {'p':>9}"
        )
        print(head)
        print("-" * len(head))
        for occ in occlusion_ratios:
            for keep in keep_ratios:
                for alpha in alphas:
                    s = next(
                        x for x in summary
                        if np.isclose(x["occlusion_ratio"], occ)
                        and np.isclose(x["keep_ratio"], keep)
                        and np.isclose(x["alpha"], alpha)
                        and x["pair"] == tag
                    )
                    print(
                        f"{occ:>5.0%} {keep:>7.0%} {alpha:>6.1f} "
                        f"{s['mean_mse']*1e3:>8.2f} {s['mean_mse_base']*1e3:>8.2f} "
                        f"{s['mean_diff']*1e3:>+8.2f} "
                        f"[{s['ci_low']*1e3:>+6.2f},{s['ci_high']*1e3:>+6.2f}] "
                        f"{s['cohens_d']:>+7.2f} {s['win_rate']:>5.0%} {s['t_p']:>9.1e}"
                    )

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {sum_path}")


if __name__ == "__main__":
    main()
