"""Verify the example_maps heatmap against the fusion / topk code logic.

Reconstructs the exact 8-panel example map produced by ``plot_example_maps``
(seed=42, keep_ratio=0.1, occlusion=0.3, size=48) and asserts that every panel
obeys the code's stated logic:

  - full_sharing  == 0.5*A + 0.5*B
  - selective fusion: unselected locations keep A, selected locations == full
  - random mask    == randperm(n)[:k]
  - confidence mask == topk(|B|, k)
  - both masks transmit exactly k = round(n * keep_ratio) locations
  - agent_a reproduces ``make_agents`` (noise + occlusion square) exactly

The device defaults to CUDA when available (matching ``run_experiment.py``),
because the PyCharm run used the CUDA RNG stream.

Outputs (results_heatmap_check/):
  - verify_report.md               check-by-check results + per-panel summary
  - example_maps.png               re-rendered heatmap for side-by-side viewing
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import torch

from src.data import gaussian_map, make_agents
from src.run_experiment import plot_example_maps, run_one

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results_heatmap_check"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    seed, keep_ratio, size, occ = 42, 0.1, 48, 0.3
    n = size * size
    k = round(n * keep_ratio)  # 230
    device = "cuda" if torch.cuda.is_available() else "cpu"

    metrics, maps = run_one(
        seed=seed,
        keep_ratio=keep_ratio,
        size=size,
        occlusion_ratio=occ,
        device=device,
    )

    truth = maps["truth"]
    A = maps["agent_a"]
    B = maps["agent_b"]
    full = maps["full_sharing"]
    rres = maps["random_topk"]
    cres = maps["confidence_topk"]
    rmask = maps["random_mask"]
    cmask = maps["confidence_mask"]

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # --- 1. full sharing is the arithmetic mean of the two agents ----------
    check(
        "full_sharing == 0.5*A + 0.5*B",
        torch.allclose(full, 0.5 * A + 0.5 * B),
        f"max abs diff = {(full - (0.5 * A + 0.5 * B)).abs().max().item():.2e}",
    )

    # --- 2. selective fusion: keep A where unselected, full where selected --
    check(
        "random fused keeps A outside mask",
        torch.allclose(rres[~rmask], A[~rmask]),
    )
    check(
        "random fused == full inside mask",
        torch.allclose(rres[rmask], full[rmask]),
    )
    check(
        "confidence fused keeps A outside mask",
        torch.allclose(cres[~cmask], A[~cmask]),
    )
    check(
        "confidence fused == full inside mask",
        torch.allclose(cres[cmask], full[cmask]),
    )

    # --- 3. mask sizes: both transmit exactly k locations ------------------
    check(
        "random mask has k selected",
        int(rmask.sum()) == k,
        f"sum={int(rmask.sum())}, k={k}",
    )
    check(
        "confidence mask has k selected",
        int(cmask.sum()) == k,
        f"sum={int(cmask.sum())}, k={k}",
    )

    # --- 4. confidence mask == topk(|B|) -----------------------------------
    flat_b = torch.abs(B).reshape(-1)
    topk_idx = torch.topk(flat_b, k, largest=True).indices
    expected_c = torch.zeros(n, dtype=torch.bool, device=device)
    expected_c[topk_idx] = True
    check(
        "confidence mask == topk(|agent_b|)",
        torch.equal(cmask.reshape(-1), expected_c),
    )

    # --- 5. random mask == randperm(n)[:k] (same generator stream) ---------
    gen = torch.Generator(device=device).manual_seed(seed)
    _t = gaussian_map(size, gen, device=device)
    _a, _b = make_agents(_t, gen, occ)
    perm = torch.randperm(n, generator=gen, device=device)
    expected_r = torch.zeros(n, dtype=torch.bool, device=device)
    expected_r[perm[:k]] = True
    check(
        "random mask == randperm(n)[:k]",
        torch.equal(rmask.reshape(-1), expected_r),
    )

    # --- 6. confidence concentrates on high |B| ----------------------------
    conf_b_mean = flat_b[cmask.reshape(-1)].mean().item()
    all_b_mean = flat_b.mean().item()
    check(
        "confidence selects high-activation |B|",
        conf_b_mean > all_b_mean,
        f"selected |B| mean={conf_b_mean:.4f} > global={all_b_mean:.4f}",
    )

    # --- 7. agent_a reproduces make_agents (noise + occlusion square) ------
    gen2 = torch.Generator(device=device).manual_seed(seed)
    t2 = gaussian_map(size, gen2, device=device)
    a_raw = t2 + 0.12 * torch.randn(
        t2.shape, generator=gen2, dtype=t2.dtype, device=t2.device
    )
    _ = t2 + 0.18 * torch.randn(
        t2.shape, generator=gen2, dtype=t2.dtype, device=t2.device
    )  # agent_b noise (discarded)
    area = size * size * occ
    side = max(2, min(int(area ** 0.5), size - 1, size - 1))
    x0 = int(torch.randint(0, size - side, (1,), generator=gen2, device=t2.device).item())
    y0 = int(torch.randint(0, size - side, (1,), generator=gen2, device=t2.device).item())
    expected_a = a_raw.clone()
    expected_a[y0:y0 + side, x0:x0 + side] *= 0.15
    check(
        "agent_a == truth + noise, occlusion square *= 0.15",
        torch.equal(expected_a, A),
        f"occlusion square at (x0={x0}, y0={y0}), side={side}",
    )

    # --- 8. communication ratio --------------------------------------------
    check(
        "communication_ratio == k / n",
        math.isclose(
            metrics["confidence_topk"]["communication_ratio"], k / n, abs_tol=1e-6
        ),
        f"ratio={metrics['confidence_topk']['communication_ratio']:.6f}, k/n={k / n:.6f}",
    )

    # --- per-panel summary --------------------------------------------------
    panel_order = [
        ("Ground Truth", truth),
        ("Agent A Local View", A),
        ("Agent B Local View", B),
        ("Full Sharing", full),
        ("Random TopK", rres),
        ("Confidence TopK", cres),
        ("Random Mask", rmask.to(torch.float32)),
        ("Confidence Mask", cmask.to(torch.float32)),
    ]

    # --- render the heatmap again for side-by-side viewing -----------------
    plot_example_maps(maps, OUT)

    # --- report -------------------------------------------------------------
    all_pass = all(ok for _, ok, _ in checks)
    lines = []
    lines.append("# 热力图逻辑校验报告\n")
    lines.append(f"复现条件：seed={seed}, keep_ratio={keep_ratio}（预算 10%）, "
                 f"occlusion={occ}, size={size}×{size}, 设备={device}\n")
    lines.append(f"结论：**{'全部通过 ✅' if all_pass else '存在失败 ❌'}**"
                 f"（{sum(ok for _, ok, _ in checks)}/{len(checks)}）\n")

    lines.append("## 断言结果\n")
    lines.append("| # | 检查项 | 结果 | 说明 |")
    lines.append("| --- | --- | --- | --- |")
    for i, (name, ok, detail) in enumerate(checks, 1):
        lines.append(f"| {i} | {name} | {'✅' if ok else '❌'} | {detail} |")
    lines.append("")

    lines.append("## 各面板数值摘要（与图逐面板对应）\n")
    lines.append("| 面板 | shape | min | max | mean |")
    lines.append("| --- | --- | --- | --- | --- |")
    for name, tensor in panel_order:
        t = tensor.to(torch.float32)
        lines.append(
            f"| {name} | {tuple(tensor.shape)} | {t.min().item():.4f} "
            f"| {t.max().item():.4f} | {t.mean().item():.4f} |"
        )
    lines.append("")

    lines.append("## 面板与代码逻辑的对应关系\n")
    lines.append("| 面板 | 代码来源 | 应符合的视觉特征 |")
    lines.append("| --- | --- | --- |")
    lines.append("| Ground Truth | `gaussian_map` | 5 个高斯峰，背景≈0，峰值≈1 |")
    lines.append("| Agent A Local View | `make_agents` → A | 真值+噪声，**有一块方形暗区**（遮挡，值≈15%）|")
    lines.append("| Agent B Local View | `make_agents` → B | 真值+更大噪声（σ=0.18），**无遮挡、更完整** |")
    lines.append("| Full Sharing | `full_sharing` | 0.5A+0.5B，遮挡区被 B 部分补回 |")
    lines.append("| Random TopK | `fuse_with_mask`(random) | 大部分=A，10% 位置=full（随机散点）|")
    lines.append("| Confidence TopK | `fuse_with_mask`(conf) | 大部分=A，10% 位置=full（集中在峰）|")
    lines.append("| Random Mask | 布尔→0/1 | 均匀随机分布的 10% 亮点 |")
    lines.append("| Confidence Mask | 布尔→0/1 | **集中在 |B| 峰值附近的 10% 亮点** |")
    lines.append("")
    lines.append("> 注意：`example_maps.png` 展示的是**预算 10%（keep_ratio=0.1）** 的第一次 trial，"
                 "故两张 mask 都只有 10% 亮点，看起来稀疏属正常；随机与置信度的差别正在于"
                 "亮点的空间分布：随机均匀散布，置信度聚团于目标峰。\n")

    (OUT / "verify_report.md").write_text("\n".join(lines), encoding="utf-8")

    # --- console ------------------------------------------------------------
    print(f"复现条件: seed={seed}, keep_ratio={keep_ratio}, occlusion={occ}, size={size}, device={device}")
    print(f"k = {k}, n = {n}, communication ratio = {k / n:.6f}\n")
    for i, (name, ok, detail) in enumerate(checks, 1):
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {i}. {name}" + (f"  ({detail})" if detail else ""))
    print(f"\n{'ALL PASS ✅' if all_pass else 'SOME FAILED ❌'}  {sum(ok for _, ok, _ in checks)}/{len(checks)}")
    print(f"\n报告: {OUT / 'verify_report.md'}")
    print(f"重绘热力图: {OUT / 'example_maps.png'}")


if __name__ == "__main__":
    main()
