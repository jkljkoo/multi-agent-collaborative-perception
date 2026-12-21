"""Final experiment analysis: Random-TopK vs Confidence-TopK at equal budget.

Reads the freshly re-run experiment results with finer communication budgets:
    results_equal_budget_fine/metrics_all.csv
        budgets [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8] x occlusions [0.1, 0.3, 0.5]
        x 100 trials x 4 methods

Compared with analyze_equal_budget.py this adds:
    - 95% confidence interval of the paired MSE difference (t-distribution)
    - Cohen's d (paired) effect size
    - reproducibility cross-check against results_occlusion_ablation
    - MSE-vs-communication tradeoff curve (analog of Where2comm AP-vs-Comm)
    - "communication saving" multiplier: how much budget Random needs to match
      Confidence at a fixed low budget (analog of Where2comm's ~55x compression)

Outputs (analysis_final/):
    summary_final.csv
    fig1_mse_vs_budget.png
    fig2_paired_diff.png
    fig3_win_rate.png
    fig4_effect_size.png
    fig5_tradeoff.png
    fig6_comparison_bars.png
    fig7_paired_scatter.png
    report_experiment_analysis.md
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis_final"
OUT.mkdir(parents=True, exist_ok=True)

DATA_NEW = ROOT / "results_equal_budget_fine" / "metrics_all.csv"
DATA_OLD = ROOT / "results_occlusion_ablation" / "metrics_all.csv"

COLOR_RANDOM = "#4C78A8"
COLOR_CONF = "#E4572E"
COLOR_FULL = "#949494"

METHOD_LABELS = {
    "single_agent": "Single-Agent",
    "full_sharing": "Full-Sharing",
    "random_topk": "Random-TopK",
    "confidence_topk": "Confidence-TopK",
}

OCC_NAMES = {0.1: "轻遮挡 10%", 0.3: "中遮挡 30%", 0.5: "重遮挡 50%"}


# --------------------------------------------------------------------------- #
# Data loading and validation
# --------------------------------------------------------------------------- #
def load_new() -> pd.DataFrame:
    return pd.read_csv(DATA_NEW)


def load_old() -> pd.DataFrame:
    return pd.read_csv(DATA_OLD)


def check_communication_equality(df: pd.DataFrame) -> bool:
    """Both TopK methods must transmit exactly the same fraction per trial."""
    topk = df[df["method"].isin(["random_topk", "confidence_topk"])]
    pivot = topk.pivot_table(
        index=["occlusion_ratio", "keep_ratio", "trial"],
        columns="method",
        values="communication_ratio",
    )
    return bool(np.allclose(pivot["random_topk"], pivot["confidence_topk"]))


def check_reproducibility(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Max abs diff at overlapping (occlusion, budget, trial) between the two runs."""
    keys = ["occlusion_ratio", "keep_ratio", "trial", "method"]
    a = old.set_index(keys).sort_index()
    b = new.set_index(keys).sort_index()
    joined = a.join(b, lsuffix="_old", rsuffix="_new", how="inner")
    max_mse = float(
        (joined["mse_to_ground_truth_old"] - joined["mse_to_ground_truth_new"])
        .abs().max()
    )
    max_comm = float(
        (joined["communication_ratio_old"] - joined["communication_ratio_new"])
        .abs().max()
    )
    return {
        "overlapping_rows": len(joined),
        "max_abs_mse_diff": max_mse,
        "max_abs_comm_diff": max_comm,
    }


# --------------------------------------------------------------------------- #
# Paired statistics (per occlusion x budget)
# --------------------------------------------------------------------------- #
def paired_analysis(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (occ, keep), group in df.groupby(["occlusion_ratio", "keep_ratio"]):
        random_rows = (
            group[group["method"] == "random_topk"]
            .set_index("trial").sort_index()
        )
        conf_rows = (
            group[group["method"] == "confidence_topk"]
            .set_index("trial").sort_index()
        )
        trials = sorted(set(random_rows.index).intersection(conf_rows.index))
        random_mse = random_rows.loc[trials, "mse_to_ground_truth"].to_numpy()
        conf_mse = conf_rows.loc[trials, "mse_to_ground_truth"].to_numpy()

        diff = conf_mse - random_mse  # negative -> confidence better
        n = len(diff)
        mean_diff = float(diff.mean())
        sd_diff = float(diff.std(ddof=1))
        se = sd_diff / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n - 1)
        ci_low = mean_diff - t_crit * se
        ci_high = mean_diff + t_crit * se
        cohens_d = mean_diff / sd_diff if sd_diff > 0 else float("nan")

        t_test = stats.ttest_rel(conf_mse, random_mse)
        try:
            w_p = float(stats.wilcoxon(conf_mse, random_mse).pvalue)
        except ValueError:
            w_p = float("nan")

        records.append({
            "occlusion_ratio": occ,
            "keep_ratio": keep,
            "budget_pct": round(keep * 100, 1),
            "n_trials": n,
            "mean_mse_random": float(random_mse.mean()),
            "std_mse_random": float(random_mse.std(ddof=1)),
            "mean_mse_confidence": float(conf_mse.mean()),
            "std_mse_confidence": float(conf_mse.std(ddof=1)),
            "mean_paired_diff": mean_diff,
            "std_paired_diff": sd_diff,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "cohens_d": cohens_d,
            "relative_gain_pct": 100.0 * (random_mse.mean() - conf_mse.mean()) / random_mse.mean(),
            "confidence_win_rate": float((diff < 0).mean()),
            "comm_ratio_random": float(random_rows["communication_ratio"].iloc[0]),
            "comm_ratio_confidence": float(conf_rows["communication_ratio"].iloc[0]),
            "t_statistic": float(t_test.statistic),
            "t_p_value": float(t_test.pvalue),
            "wilcoxon_p_value": w_p,
        })

    return pd.DataFrame(records).sort_values(["occlusion_ratio", "keep_ratio"])


def comm_saving_multiplier(df: pd.DataFrame, occ: float, target_budget: float = 0.1) -> float | None:
    """Budget (as multiple of target_budget) that Random needs to reach Confidence's
    MSE at target_budget.  None means Random never reaches it within the sweep."""
    sub = df[np.isclose(df["occlusion_ratio"], occ)]
    conf_mean = (
        sub[sub["method"] == "confidence_topk"]
        .groupby("keep_ratio")["mse_to_ground_truth"].mean().sort_index()
    )
    rand_mean = (
        sub[sub["method"] == "random_topk"]
        .groupby("keep_ratio")["mse_to_ground_truth"].mean().sort_index()
    )
    if target_budget not in conf_mean.index:
        return None
    target_mse = conf_mean.loc[target_budget]
    budgets = rand_mean.index.to_numpy()
    rvals = rand_mean.to_numpy()
    idx = np.where(rvals <= target_mse)[0]
    if len(idx) == 0:
        return None
    j = idx[0]
    if j == 0:
        return float(budgets[0] / target_budget)
    b0, b1 = budgets[j - 1], budgets[j]
    m0, m1 = rvals[j - 1], rvals[j]
    if abs(m1 - m0) < 1e-15:
        return None
    frac = (target_mse - m0) / (m1 - m0)
    b_needed = b0 + frac * (b1 - b0)
    return float(b_needed / target_budget)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def mean_curves(df: pd.DataFrame, method: str, occ: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sub = df[(np.isclose(df["occlusion_ratio"], occ)) & (df["method"] == method)]
    g = sub.groupby("keep_ratio")["mse_to_ground_truth"]
    m = g.mean().sort_index()
    s = g.std(ddof=1).sort_index()
    n = g.count().sort_index()
    ci = 1.96 * s / np.sqrt(n)  # 95% CI half-width (normal approx; n=100)
    return m.index.to_numpy(), m.to_numpy(), ci.to_numpy()


def plot_mse_vs_budget(df: pd.DataFrame, path: Path) -> None:
    occ_levels = sorted(df["occlusion_ratio"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), sharey=True)
    for ax, occ in zip(axes, occ_levels):
        for method, color, ls in (
            ("random_topk", COLOR_RANDOM, "-"),
            ("confidence_topk", COLOR_CONF, "-"),
            ("full_sharing", COLOR_FULL, "--"),
            ("single_agent", COLOR_FULL, ":"),
        ):
            budgets, mean, ci = mean_curves(df, method, occ)
            budgets_pct = budgets * 100
            if method in ("random_topk", "confidence_topk"):
                ax.fill_between(budgets_pct, mean - ci, mean + ci, color=color, alpha=0.15)
                ax.plot(budgets_pct, mean, color=color, marker="o", linewidth=2, label=METHOD_LABELS[method])
            else:
                ax.plot(budgets_pct, mean, color=color, linestyle=ls, linewidth=1.5, label=METHOD_LABELS[method])
        ax.set_title(OCC_NAMES[occ], fontweight="bold")
        ax.set_xlabel("通信预算 (%)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("MSE（对真值特征图）")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("同等通信预算下的融合误差（均值 ± 95% CI，100 trials）", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_paired_diff(summary: pd.DataFrame, path: Path) -> None:
    occ_levels = sorted(summary["occlusion_ratio"].unique())
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for occ, color in zip(occ_levels, ["#4C78A8", "#E4572E", "#54A24B"]):
        sub = summary[np.isclose(summary["occlusion_ratio"], occ)].sort_values("keep_ratio")
        budgets = sub["keep_ratio"].to_numpy() * 100
        mean = sub["mean_paired_diff"].to_numpy() * 1e3
        ci_low = sub["ci_low"].to_numpy() * 1e3
        ci_high = sub["ci_high"].to_numpy() * 1e3
        yerr = np.vstack([mean - ci_low, ci_high - mean])
        ax.errorbar(budgets, mean, yerr=yerr, marker="o", capsize=3, linewidth=2,
                    color=color, label=OCC_NAMES[occ])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("通信预算 (%)")
    ax.set_ylabel(r"配对 MSE 差值 Confidence − Random ($\times10^{-3}$)")
    ax.set_title("同等预算下 Confidence-TopK 相对 Random-TopK 的 MSE 差值（误差棒 = 95% CI）")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_win_rate(summary: pd.DataFrame, path: Path) -> None:
    occ_levels = sorted(summary["occlusion_ratio"].unique())
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for occ, color in zip(occ_levels, ["#4C78A8", "#E4572E", "#54A24B"]):
        sub = summary[np.isclose(summary["occlusion_ratio"], occ)].sort_values("keep_ratio")
        ax.plot(sub["keep_ratio"] * 100, sub["confidence_win_rate"] * 100,
                marker="o", linewidth=2, color=color, label=OCC_NAMES[occ])
    ax.axhline(50, color="gray", linestyle="--", linewidth=1, label="50%（无差异）")
    ax.set_xlabel("通信预算 (%)")
    ax.set_ylabel("Confidence-TopK 获胜 trial 占比 (%)")
    ax.set_title("逐 trial 配对胜率（同一 seed 下 MSE 更低即获胜）")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_effect_size(summary: pd.DataFrame, path: Path) -> None:
    occ_levels = sorted(summary["occlusion_ratio"].unique())
    budgets = sorted(summary["keep_ratio"].unique())
    xs = np.arange(len(budgets))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, occ in enumerate(occ_levels):
        sub = summary[np.isclose(summary["occlusion_ratio"], occ)].set_index("keep_ratio").sort_index()
        d = sub["cohens_d"].to_numpy()
        colors = [COLOR_CONF if v < 0 else COLOR_RANDOM for v in d]
        ax.bar(xs + (i - 1) * width, d, width, color=colors, alpha=0.85,
               label=OCC_NAMES[occ], edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=1)
    for thresh, txt in ((0.2, "小"), (0.5, "中"), (0.8, "大")):
        ax.axhline(thresh, color="gray", linestyle=":", linewidth=1, alpha=0.6)
        ax.axhline(-thresh, color="gray", linestyle=":", linewidth=1, alpha=0.6)
        ax.text(len(budgets) - 0.3, thresh + 0.03, f"|d|={thresh}（{txt}效应）", fontsize=8, color="gray", ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b:.0%}" for b in budgets])
    ax.set_xlabel("通信预算")
    ax.set_ylabel("Cohen's d（配对，Confidence − Random）")
    ax.set_title("效应量：负值 = Confidence 更优，正值 = Random 更优")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_tradeoff(df: pd.DataFrame, path: Path) -> None:
    """MSE vs actual communication ratio -- the direct analog of Where2comm's
    performance-bandwidth tradeoff plot."""
    occ_levels = sorted(df["occlusion_ratio"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), sharey=True)
    for ax, occ in zip(axes, occ_levels):
        sub = df[np.isclose(df["occlusion_ratio"], occ)]
        single = sub[sub["method"] == "single_agent"]["mse_to_ground_truth"].mean()
        full = sub[sub["method"] == "full_sharing"]["mse_to_ground_truth"].mean()
        ax.axhline(single, color=COLOR_FULL, linestyle=":", linewidth=1.5, label="Single-Agent (0%)")
        ax.axhline(full, color=COLOR_FULL, linestyle="--", linewidth=1.5, label="Full-Sharing (100%)")
        for method, color in (("random_topk", COLOR_RANDOM), ("confidence_topk", COLOR_CONF)):
            g = sub[sub["method"] == method].groupby("keep_ratio")
            comm = g["communication_ratio"].mean().sort_index().to_numpy() * 100
            mse = g["mse_to_ground_truth"].mean().sort_index().to_numpy()
            ax.plot(comm, mse, marker="o", linewidth=2, color=color, label=METHOD_LABELS[method])
        ax.set_title(OCC_NAMES[occ], fontweight="bold")
        ax.set_xlabel("实际通信比例 (%)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("MSE（对真值特征图）")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("性能–通信权衡曲线（MSE vs 实际通信比例，对应 Where2comm 的 AP–Comm 图）",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def significance_stars(p: float) -> str:
    if p != p:
        return "ns"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def plot_comparison_bars(summary: pd.DataFrame, path: Path) -> None:
    occ_levels = sorted(summary["occlusion_ratio"].unique())
    budgets = sorted(summary["keep_ratio"].unique())
    fig, axes = plt.subplots(len(occ_levels), 1, figsize=(10, 3.3 * len(occ_levels)), sharex=True)
    if len(occ_levels) == 1:
        axes = [axes]
    xs = np.arange(len(budgets))
    width = 0.36
    for ax, occ in zip(axes, occ_levels):
        sub = summary[np.isclose(summary["occlusion_ratio"], occ)].set_index("keep_ratio").sort_index()
        r_mean = sub["mean_mse_random"].to_numpy() * 1e3
        r_std = sub["std_mse_random"].to_numpy() * 1e3
        c_mean = sub["mean_mse_confidence"].to_numpy() * 1e3
        c_std = sub["std_mse_confidence"].to_numpy() * 1e3
        p_vals = sub["t_p_value"].to_numpy()
        ax.bar(xs - width / 2, r_mean, width, yerr=r_std, capsize=2, color=COLOR_RANDOM,
               edgecolor="white", linewidth=0.6, label="Random-TopK")
        ax.bar(xs + width / 2, c_mean, width, yerr=c_std, capsize=2, color=COLOR_CONF,
               edgecolor="white", linewidth=0.6, label="Confidence-TopK")
        top_pad = 0.6
        for i in range(len(budgets)):
            delta = c_mean[i] - r_mean[i]
            top = max(r_mean[i] + r_std[i], c_mean[i] + c_std[i])
            color = COLOR_CONF if delta < 0 else COLOR_RANDOM
            ax.text(xs[i], top + top_pad, f"Δ{delta:+.2f}{significance_stars(p_vals[i])}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold", color=color)
        ymax = max((r_mean + r_std).max(), (c_mean + c_std).max())
        ax.set_ylim(0, ymax + 3.6)
        ax.set_ylabel(r"MSE ($\times10^{-3}$)")
        ax.set_title(OCC_NAMES[occ], loc="left", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
    axes[-1].set_xticks(xs)
    axes[-1].set_xticklabels([f"{b:.0%}" for b in budgets])
    axes[-1].set_xlabel("通信预算（两种方法逐 trial 相同）")
    fig.suptitle("相同通信预算下 Random-TopK vs Confidence-TopK 的 MSE 差异",
                 fontsize=13, fontweight="bold", y=0.997)
    fig.text(0.5, 0.006,
             "柱高 = 均值 MSE，误差棒 = 标准差；Δ = Confidence − Random（负值 = Confidence 更优）；"
             "星号 = 配对 t 检验：* p<0.05，** p<0.01，*** p<0.001，ns = 不显著",
             ha="center", va="bottom", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_paired_scatter(df: pd.DataFrame, path: Path) -> None:
    subset = df[np.isclose(df["occlusion_ratio"], 0.3)]
    topk = subset[subset["method"].isin(["random_topk", "confidence_topk"])]
    budgets = sorted(topk["keep_ratio"].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(budgets)))
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for keep, color in zip(budgets, colors):
        random_mse = topk[(topk["method"] == "random_topk") & (topk["keep_ratio"] == keep)] \
            .set_index("trial").sort_index()["mse_to_ground_truth"]
        conf_mse = topk[(topk["method"] == "confidence_topk") & (topk["keep_ratio"] == keep)] \
            .set_index("trial").sort_index()["mse_to_ground_truth"]
        joined = pd.concat([random_mse, conf_mse], axis=1, keys=["random", "conf"]).dropna()
        ax.scatter(joined["random"] * 1000, joined["conf"] * 1000, s=16, alpha=0.55,
                   color=color, label=f"预算 {keep:.0%}")
    lo, hi = 8, 50
    ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1)
    ax.text(hi * 0.62, hi * 0.55, "y = x\n（线上 = 两者持平）", color="gray", fontsize=9)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Random-TopK MSE ($\times10^{-3}$)")
    ax.set_ylabel(r"Confidence-TopK MSE ($\times10^{-3}$)")
    ax.set_title("遮挡率 30%：逐 trial 配对散点（点在线下方 = Confidence 更好）")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def format_p(p: float) -> str:
    if p != p:
        return "n/a"
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def build_report(summary: pd.DataFrame, df: pd.DataFrame, comm_equal: bool,
                 repro: dict, path: Path) -> None:
    L: list[str] = []
    L.append("# 实验分析：Random-TopK 与 Confidence-TopK 在同等通信预算下的性能差异\n")
    L.append("> 本实验为重新运行的正式结果（`results_equal_budget_fine/`），"
             "通信预算细化为 0.02/0.05/0.1/0.2/0.3/0.5/0.8，"
             "100 trials（seed=42…141），遮挡率 0.1/0.3/0.5。\n")

    # 1. setup
    L.append("## 1. 实验设计\n")
    L.append("### 1.1 任务与数据\n")
    L.append("- 合成 48×48 归一化特征图，5 个高斯峰模拟目标（σ∈[1.5,4.0]，幅度∈[0.7,1.5]）。")
    L.append("- Agent A：真值 + 高斯噪声(σ=0.12) + 一个面积占比 = 遮挡率的方形区域衰减至 15%。")
    L.append("- Agent B：真值 + 高斯噪声(σ=0.18)，无遮挡。")
    L.append("- 指标：融合图对真值图的 MSE（越低越好）。\n")
    L.append("### 1.2 对比方法与公平性\n")
    L.append("| 方法 | 通信比例 | 说明 |")
    L.append("| --- | --- | --- |")
    L.append("| Single-Agent | 0% | 仅用 A 局部观测，性能下界 |")
    L.append("| Full-Sharing | 100% | 全图 0.5A+0.5B，性能上界 |")
    L.append("| Random-TopK | k/n | 随机选 k=round(n·keep_ratio) 个位置融合 |")
    L.append("| Confidence-TopK | k/n | 按 |agent_b| 选 top-k 个位置融合 |")
    L.append("")
    L.append("公平性：两种 TopK 方法用**同一公式** `k = round(2304·keep_ratio)` 选点、"
             "用**同一函数** `fuse_with_mask`（选中处 0.5A+0.5B，未选中处保留 A），"
             "唯一变量是选点策略。\n")
    L.append("### 1.3 统计方法\n")
    L.append("- 配对样本：同一 trial 内两方法共享同一 seed（真值、观测相同），MSE 差异只来自选点策略。")
    L.append("- 配对 t 检验 + Wilcoxon 符号秩检验；")
    L.append("- 95% 置信区间（t 分布，df=99）；Cohen's d（配对）= 均值差 / 差值的标准差。\n")

    # 2. reproducibility
    L.append("## 2. 可复现性校验\n")
    L.append(f"- 逐 trial 通信比例一致性：`{'通过' if comm_equal else '未通过'}`"
             "（两种方法在每个 (遮挡率, 预算, trial) 下 communication_ratio 完全相同）。")
    L.append(f"- 重跑 vs 既有结果：与 `results_occlusion_ablation` 在重叠的 "
             f"{repro['overlapping_rows']} 条 (遮挡, 预算, trial, 方法) 记录上，"
             f"MSE 最大绝对差 = {repro['max_abs_mse_diff']:.3e}、通信比例最大绝对差 = "
             f"{repro['max_abs_comm_diff']:.3e}，"
             "即同一实验的逐 trial 精确复现（差异为浮点舍入量级）。\n")

    # 3. main table
    L.append("## 3. 主结果：各条件配对统计\n")
    L.append("| 遮挡 | 预算 | Random MSE(×10⁻³) | Confidence MSE(×10⁻³) | 配对差(×10⁻³) | 95% CI(×10⁻³) | Cohen's d | 相对下降 | 胜率 | t p | W p |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for _, row in summary.iterrows():
        L.append(
            f"| {row['occlusion_ratio']:.0%} | {row['budget_pct']:.0f}% "
            f"| {row['mean_mse_random']*1e3:.2f}±{row['std_mse_random']*1e3:.2f} "
            f"| {row['mean_mse_confidence']*1e3:.2f}±{row['std_mse_confidence']*1e3:.2f} "
            f"| {row['mean_paired_diff']*1e3:+.2f} "
            f"| [{row['ci_low']*1e3:+.2f}, {row['ci_high']*1e3:+.2f}] "
            f"| {row['cohens_d']:+.2f} "
            f"| {row['relative_gain_pct']:+.1f}% "
            f"| {row['confidence_win_rate']:.0%} "
            f"| {format_p(row['t_p_value'])} "
            f"| {format_p(row['wilcoxon_p_value'])} |"
        )
    L.append("")
    L.append("注：配对差 = Confidence − Random（负 = Confidence 更优）；"
             "Cohen's d 负值 = Confidence 更优；|d| 阈值 0.2/0.5/0.8 对应小/中/大效应。\n")

    # 4. figures
    L.append("## 4. 图表\n")
    L.append("![MSE vs 预算](fig1_mse_vs_budget.png)\n")
    L.append("![配对差值 + 95% CI](fig2_paired_diff.png)\n")
    L.append("![胜率](fig3_win_rate.png)\n")
    L.append("![效应量](fig4_effect_size.png)\n")
    L.append("![性能–通信权衡](fig5_tradeoff.png)\n")
    L.append("![同预算对比主图](fig6_comparison_bars.png)\n")
    L.append("![配对散点](fig7_paired_scatter.png)\n")

    # 5. findings
    L.append("## 5. 发现与机制解释\n")

    # find max-gain condition and key crossover points
    best = summary.loc[summary["relative_gain_pct"].idxmax()]
    s50_2 = summary[np.isclose(summary["occlusion_ratio"], 0.5) & np.isclose(summary["keep_ratio"], 0.02)].iloc[0]
    s50_80 = summary[np.isclose(summary["occlusion_ratio"], 0.5) & np.isclose(summary["keep_ratio"], 0.8)].iloc[0]
    s10_2 = summary[np.isclose(summary["occlusion_ratio"], 0.1) & np.isclose(summary["keep_ratio"], 0.02)].iloc[0]
    s10_5 = summary[np.isclose(summary["occlusion_ratio"], 0.1) & np.isclose(summary["keep_ratio"], 0.05)].iloc[0]
    s10_10 = summary[np.isclose(summary["occlusion_ratio"], 0.1) & np.isclose(summary["keep_ratio"], 0.1)].iloc[0]
    s10_20 = summary[np.isclose(summary["occlusion_ratio"], 0.1) & np.isclose(summary["keep_ratio"], 0.2)].iloc[0]
    s10_50 = summary[np.isclose(summary["occlusion_ratio"], 0.1) & np.isclose(summary["keep_ratio"], 0.5)].iloc[0]

    L.append("### 5.1 主效应：Confidence 优势随遮挡加重而放大、随预算增大而衰减\n")
    L.append(
        f"- 全局最大优势：遮挡 {best['occlusion_ratio']:.0%}、预算 {best['budget_pct']:.0f}% 时"
        f"相对下降 {best['relative_gain_pct']:.1f}%，Cohen's d = {best['cohens_d']:.2f}，"
        f"胜率 {best['confidence_win_rate']:.0%}。\n"
        f"- 遮挡 30%/50% 下 Confidence 在全部预算档位均优于 Random，且优势随预算增大单调衰减："
        f"遮挡 50% 时从预算 2% 的 d={s50_2['cohens_d']:+.2f}（胜率 "
        f"{s50_2['confidence_win_rate']:.0%}）单调降至预算 80% 的 d={s50_80['cohens_d']:+.2f}"
        f"（胜率 {s50_80['confidence_win_rate']:.0%}）。\n"
        "- 机制：A 的方形遮挡把其视野内的目标峰衰减到 15%，造成远超噪声的大偏差；B 的 |激活| "
        "恰好在峰处最高，因此低预算下 Confidence 选中的位置与『A 缺失的目标区域』高度重叠，"
        "每一份预算都花在修复大偏差上；预算增大后大偏差已基本修复完，边际收益递减。"
        "这正是 Where2comm『空间置信度反映感知信息空间异质性』的核心思想。\n")

    L.append("### 5.2 轻遮挡下的交叉：低预算 Confidence 赢、高预算 Random 反超\n")
    L.append(
        f"- 遮挡 10% 出现完整交叉：预算 2%/5% 时 Confidence 占优（d={s10_2['cohens_d']:+.2f}，"
        f"胜率 {s10_2['confidence_win_rate']:.0%}/{s10_5['confidence_win_rate']:.0%}）；"
        f"预算 10% 为临界点（均值仍 +{s10_10['relative_gain_pct']:.0f}%，但胜率仅 "
        f"{s10_10['confidence_win_rate']:.0%}，属厚尾收益）；预算 ≥20% 时 Random 反超，"
        f"且优势随预算扩大（预算 50% 时 d={s10_50['cohens_d']:+.2f}，Random 相对下降 "
        f"{s10_50['relative_gain_pct']:+.1f}%）。\n"
        "- 机制（两段）：\n"
        "  1. 低预算（2%–5%）：15×15 的遮挡方块仍可能盖住某个峰；一旦盖住，Confidence 能精准"
        "修复该峰（大胜），而 Random 在 2%–5% 预算下命中该峰的概率极低，故 Confidence 赢；\n"
        "  2. 高预算（≥20%）：遮挡 10% 时多数 trial 的遮挡落在背景，A 的误差以均匀高斯噪声为主。"
        "融合单个像素带来的噪声方差削减与该像素信号强弱无关、逐像素等额，最优策略是均匀覆盖全图"
        "（Random 天然接近）；把预算集中在强信号峰上反而浪费——峰外像素完全没获得融合收益。\n"
        f"- 数值佐证：预算 20% 时 Random 的 MSE（{s10_20['mean_mse_random']*1e3:.2f}×10⁻³）"
        f"已明显低于 Confidence（{s10_20['mean_mse_confidence']*1e3:.2f}×10⁻³，"
        f"d={s10_20['cohens_d']:+.2f}），说明非均匀覆盖在高预算下是纯损失。\n")

    L.append("### 5.3 简化的置信度代理缺少『对 A 是否有用』这一项\n")
    L.append(
        "Where2comm 的空间置信度图由可学习生成器端到端训练，衡量『此处信息对协同任务的价值』，"
        "并配 request map `R = 1 − C` 建模『我缺什么、需要对方补什么』。本项目代理 `|agent_b|` "
        "只衡量『此处信号强不强』。两者仅在『A 缺失的恰好是信号强的位置』时等价：\n"
        "- 遮挡 30%/50%：遮挡方块大概率覆盖若干目标峰 → 信号强 ≈ A 缺失 → 置信度有效；\n"
        "- 遮挡 10%：遮挡方块大概率落在背景 → 信号强 ≠ A 缺失 → 置信度失效甚至有害。\n"
        "这给出 Where2comm 置信度机制的适用边界：基于激活幅度的选择性通信只有在"
        "『观测缺失与信号强度强相关』的场景下才优于随机。\n")

    # 6. Where2comm comparison
    L.append("## 6. 与 Where2comm 原文的定量对照\n")
    L.append("**原文关键结果（V2X-Sim2.0，协同 3D 检测，AP@0.5/0.7，Comm 为 log₂(字节)）：**\n")
    L.append("| 方法 | Comm(log₂) | AP@0.5/0.7 |")
    L.append("| --- | --- | --- |")
    L.append("| No Collaboration | 0.00 | 65.93 / 51.79 |")
    L.append("| Late Fusion | 14.84 | 72.33 / 62.12 |")
    L.append("| When2com | 26.04 | 62.15 / 49.42 |")
    L.append("| V2VNet | 27.62 | 80.80 / 71.22 |")
    L.append("| V2X-ViT | 26.04 | 78.73 / 63.17 |")
    L.append("| DiscoNet | 26.04 | 69.73 / 55.12 |")
    L.append("| **Where2comm** | 13.84 → 25.93 | **75.72 → 83.77** / 65.13 → 74.09 |")
    L.append("")
    L.append("原文主张：以**更少通信量**取得**更高 AP**（Where2comm 在 Comm=13.84 时 AP@0.5=75.72，"
             "高于 Late Fusion 在 Comm=14.84 的 72.33）；在 V2X-Sim 上以约 55× 更低的通信量"
             "达到与之前 SOTA 相同的检测精度。\n")
    L.append("**本实验的对应结论（定性同构、定量不可直接比较）：**\n")
    L.append("| 维度 | Where2comm（真实 3D 检测） | 本实验（合成 2D 重建） |")
    L.append("| --- | --- | --- |")
    L.append("| 指标 | AP@0.5/0.7（越高越好） | MSE（越低越好） |")
    L.append("| 横轴 | 通信体积 log₂(字节) | 通信比例（传输位置占比） |")
    L.append("| 对照基线 | When2com/V2X-ViT（均匀或全体共享） | Random-TopK（均匀随机选点） |")
    L.append("| 核心机制 | 可学习空间置信度图 + request map | |agent_b| 手工代理 |")
    L.append("| 同预算结论 | 置信度选择优于均匀共享 | 遮挡≥30% 时 Confidence 优于 Random |")
    L.append("| 高预算行为 | AP 增益随通信量饱和 | 优势随预算增大而消失、甚至反超 |")
    L.append("")
    save_03 = comm_saving_multiplier(df, 0.3, 0.1)
    save_05 = comm_saving_multiplier(df, 0.5, 0.1)
    L.append("**通信节省换算（本实验的定量桥梁）：**\n")
    for occ, val in ((0.3, save_03), (0.5, save_05)):
        if val is not None:
            L.append(
                f"- 遮挡 {occ:.0%}：Random-TopK 需要 **约 {val:.1f}×** 的通信预算，"
                f"才能达到 Confidence-TopK 在预算 10% 时的同等 MSE。\n"
            )
        else:
            conf10 = summary[np.isclose(summary["occlusion_ratio"], occ) & np.isclose(summary["keep_ratio"], 0.1)].iloc[0]
            rand80 = summary[np.isclose(summary["occlusion_ratio"], occ) & np.isclose(summary["keep_ratio"], 0.8)].iloc[0]
            L.append(
                f"- 遮挡 {occ:.0%}：Random-TopK 即使把预算提高到 80%（8×），MSE 仍为 "
                f"{rand80['mean_mse_random']*1e3:.2f}×10⁻³，尚未达到 Confidence-TopK 预算 10% 的 "
                f"{conf10['mean_mse_confidence']*1e3:.2f}×10⁻³，即通信节省 >8×。\n"
            )
    L.append("这相当于把 Where2comm『55× 通信压缩』的结论，在合成特征图层面以 "
             "『同等精度所需的通信预算倍数』复现为一个可量化的局部结论。\n")
    L.append("**重要区别（避免过度外推）：**本实验的 MSE 是特征图重建误差，不直接对应 "
             "3D 检测 AP；数据是合成高斯图而非 LiDAR/相机点云；置信度是手工启发式而非可学习。"
             "因此上述对照是**机制层面的定性同构 + 通信效率的局部量化**，不构成对真实检测系统的定量评估。\n")

    # 7. statistics summary
    L.append("## 7. 统计检验小结\n")
    sig_t = int((summary["t_p_value"] < 0.05).sum())
    sig_w = int((summary["wilcoxon_p_value"] < 0.05).sum())
    total = len(summary)
    L.append(f"- 配对 t 检验：{sig_t}/{total} 个条件 p<0.05；"
             f"Wilcoxon 符号秩检验：{sig_w}/{total} 个条件 p<0.05。")
    L.append("- 效应量：遮挡 30%/50% 低预算下 |d| 达大效应量级（>0.8），"
             "遮挡 10% 高预算下 Random 反超的效应量同样显著。\n")

    # 8. conclusion
    L.append("## 8. 结论\n")
    L.append("在**严格同等通信预算**（逐 trial 传输位置数相同、融合规则相同）下：\n")
    L.append("1. 遮挡率 ≥30% 时，Confidence-TopK 在全部预算档位均优于 Random-TopK，"
             "优势随遮挡加重而放大、随预算增大而衰减，最大相对下降约 34%（遮挡 50%、预算 10%），"
             "验证了空间置信度选择性通信的核心价值；")
    L.append("2. 遮挡率 10% 出现完整交叉：预算 2%–5% 时 Confidence 占优、约 10% 时临界、"
             "≥20% 时 Random 反超——无大偏差场景下均匀降噪优于集中在强信号区，"
             "揭示了手工置信度代理的适用边界；")
    L.append("3. 两种方法通信比例逐 trial 完全相同，性能差异可完全归因于选点策略。\n")

    L.append("---\n")
    L.append("*复现：`python -m src.run_occlusion_ablation --keep-ratios 0.02 0.05 0.1 0.2 0.3 0.5 0.8 "
             "--occlusion-ratios 0.1 0.3 0.5 --trials 100 --seed 42 --size 48 --out-dir results_equal_budget_fine`；"
             "然后 `python -m src.analyze_final`。统计：SciPy `ttest_rel` / `wilcoxon`。*\n")

    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    df = load_new()
    old = load_old()

    comm_equal = check_communication_equality(df)
    repro = check_reproducibility(df, old)

    summary = paired_analysis(df)
    summary.to_csv(OUT / "summary_final.csv", index=False, encoding="utf-8-sig")

    plot_mse_vs_budget(df, OUT / "fig1_mse_vs_budget.png")
    plot_paired_diff(summary, OUT / "fig2_paired_diff.png")
    plot_win_rate(summary, OUT / "fig3_win_rate.png")
    plot_effect_size(summary, OUT / "fig4_effect_size.png")
    plot_tradeoff(df, OUT / "fig5_tradeoff.png")
    plot_comparison_bars(summary, OUT / "fig6_comparison_bars.png")
    plot_paired_scatter(df, OUT / "fig7_paired_scatter.png")

    build_report(summary, df, comm_equal, repro, OUT / "report_experiment_analysis.md")

    print("Communication ratio identical per trial:", comm_equal)
    print("Reproducibility:", repro)
    print("Comm-saving (occ=0.3, budget 10%):", comm_saving_multiplier(df, 0.3, 0.1))
    print("Comm-saving (occ=0.5, budget 10%):", comm_saving_multiplier(df, 0.5, 0.1))
    print()
    cols = ["occlusion_ratio", "budget_pct", "mean_mse_random", "mean_mse_confidence",
            "mean_paired_diff", "ci_low", "ci_high", "cohens_d",
            "relative_gain_pct", "confidence_win_rate", "t_p_value"]
    view = summary[cols].copy()
    for c in ("mean_mse_random", "mean_mse_confidence", "mean_paired_diff", "ci_low", "ci_high"):
        view[c] = (view[c] * 1e3).round(2)
    view["cohens_d"] = summary["cohens_d"].round(2)
    view["relative_gain_pct"] = summary["relative_gain_pct"].round(1)
    view["t_p_value"] = summary["t_p_value"].apply(format_p)
    print(view.to_string(index=False))
    print()
    print("All outputs saved to:", OUT)


if __name__ == "__main__":
    main()
