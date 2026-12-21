# synthetic_torch —— 正式实现

PyTorch 版本的合成协同感知实验。合成数据规模很小（48×48），**CPU 即可在秒级完成 100 trials**，CUDA 只是可选加速。

## 环境

已验证：conda 环境 `coop-torch`，Python 3.9，torch 2.11.0（CUDA 12.3）。

```bash
conda activate coop-torch
# 或使用任意已装 torch / numpy / pandas / scipy / matplotlib 的 Python 3.9+ 环境
```

依赖：`torch numpy pandas scipy matplotlib`。

## 代码结构

| 文件 | 作用 |
|---|---|
| `src/data.py` | `gaussian_map`（5 个高斯峰，归一化到 max=1）、`make_agents`（A：σ0.12 噪声 + 方形遮挡；B：σ0.18 噪声） |
| `src/fusion.py` | `single_agent` / `full_sharing` / `topk_mask` / `fuse_with_mask` / `confidence_topk` / `random_topk` |
| `src/metrics.py` | `mse_to_ground_truth`、`communication_ratio` |
| `src/run_experiment.py` | 四方法对比，支持多预算 |
| `src/run_occlusion_ablation.py` | 预算 × 遮挡率二维消融 |
| `src/run_request_experiment.py` | Request-TopK 与 α 折中扫描（新增） |
| `src/analyze_final.py` | 配对统计（t 检验 / Wilcoxon / Cohen's d / 95% CI）+ 7 张图 + 自动报告 |
| `src/verify_heatmap.py` | 热力图逐面板校验 |
| `tests/test_fusion.py` | 12 个单元测试：融合规则、掩码规模、边界、随机可复现、CPU/GPU 一致性 |
| `tests/test_numpy_torch_parity.py` | NumPy 与 PyTorch 实现的一致性校验 |

## 运行

```bash
cd synthetic_torch

# 1) 四方法对比
python -m src.run_experiment --trials 100 --size 48 \
    --keep-ratios 0.1 0.3 0.5 0.8 --out-dir results_four_methods

# 2) 正式实验（论文引用的那组）
python -m src.run_occlusion_ablation \
    --keep-ratios 0.02 0.05 0.1 0.2 0.3 0.5 0.8 \
    --occlusion-ratios 0.1 0.3 0.5 \
    --trials 100 --seed 42 --size 48 --out-dir results_equal_budget_fine

# 3) Request-aware + α 扫描
python -m src.run_request_experiment --trials 100 --size 48 \
    --alphas 0.3 0.5 1.0 --out-dir results_request_alpha

# 4) 统计分析与出图
python -m src.analyze_final

# 5) 单元测试
python -m unittest discover -s tests -v
```

## 结果目录

| 目录 | 内容 | 规模 |
|---|---|---|
| `results_four_methods*/` | 四方法、单预算档的早期试跑 | 小 |
| `results_equal_budget_fine/` | **正式主结果**：4 方法 × 7 预算 × 3 遮挡 × 100 trials | 8400 行 |
| `results_occlusion_ablation/` | 遮挡消融（与上者重叠，用于复现性交叉校验） | 8400 行 |
| `results_request_aware/` | 五方法（含 Request-TopK α=1） | 8400 行 |
| `results_request_alpha/` | α=0.3/0.5/1.0 三档 | 12600 行 |
| `analysis_final/` | 配对统计汇总 + 7 张图 + `report_experiment_analysis.md` | — |

## 关键约定

- 同一 trial 内所有方法**共享同一真值与观测**（同 seed），因此方法是天然配对样本。
- Random-TopK 与 Confidence-TopK 使用**完全相同**的 `k = max(1, min(n, round(n×keep_ratio)))` 与 `fuse_with_mask`，唯一变量是选点策略。
- `communication_ratio` 由实际掩码统计得出（`mask.float().mean()`），不是命令行传入的 `keep_ratio`。
- `run_occlusion_ablation` 与 `results_occlusion_ablation` 的重叠记录可用于验证逐 trial 可复现性（MSE 最大绝对差应在浮点舍入量级）。
