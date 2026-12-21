# 多智能体协同感知：基于空间置信度与 Top-K 稀疏通信的简化算法

课程大作业。借鉴 **Where2comm**（*Communication-Efficient Collaborative Perception via Spatial Confidence Maps*, NeurIPS 2022）"只传输空间稀疏、但感知关键的区域"的思想，在合成特征图上实现并验证一套选择性通信算法。

> **定位**：Where2comm 思想启发的**简化协同感知算法设计与验证**，不是原论文的完整复现，也不是真实自动驾驶检测器。
> 真实数据（DAIR-V2X）上的复现尝试见 `reproduce_where2comm/`。

## 目录结构

```text
multi_agent_vision_course_project/
├── README.md                    # 本文件：项目总览
├── design_and_limitations.md    # 技术方案 + 与 Where2comm 的差异分析
├── requirements.txt
├── synthetic_torch/             # ★ 正式实现（PyTorch）
│   ├── src/                     # 数据生成、融合方法、指标、实验、分析
│   ├── tests/                   # 单元测试（融合规则、掩码、CPU/GPU 一致性）
│   ├── results_equal_budget_fine/   # 4 方法 × 7 预算 × 3 遮挡 × 100 trials（正式主结果）
│   ├── results_occlusion_ablation/  # 遮挡消融（与主结果交叉校验）
│   ├── results_request_aware/       # 加入 Request-TopK（α=1）
│   ├── results_request_alpha/       # α = 0.3 / 0.5 / 1.0 折中扫描
│   └── analysis_final/              # 统计检验 + 7 张图 + 自动报告
└── reproduce_where2comm/        # 真实 DAIR-V2X 复现的记录与脚本
```

**正式结果只看 `synthetic_torch/`。** 本仓库仅保留正式实现与结果，不含 `archive/`（早期 NumPy 原型）、`output/`（报告流水线中间产物）与 `report/`（提交的报告 docx）。

## 快速开始

环境：Python 3.9+，PyTorch（CPU 即可，CUDA 可选）。已验证环境为 conda `coop-torch`（torch 2.11，CUDA 12）。

```bash
cd synthetic_torch

# 四方法对比（Single / Full / Random-TopK / Confidence-TopK）
python -m src.run_experiment --trials 100 --size 48 \
    --keep-ratios 0.1 0.3 0.5 0.8 --out-dir results_four_methods

# 正式实验：更细的预算 + 三种遮挡
python -m src.run_occlusion_ablation \
    --keep-ratios 0.02 0.05 0.1 0.2 0.3 0.5 0.8 \
    --occlusion-ratios 0.1 0.3 0.5 \
    --trials 100 --seed 42 --size 48 --out-dir results_equal_budget_fine

# Request-aware 改进 + α 折中扫描
python -m src.run_request_experiment --trials 100 --size 48 \
    --alphas 0.3 0.5 1.0 --out-dir results_request_alpha

# 统计分析与出图
python -m src.analyze_final

# 单元测试
python -m unittest discover -s tests -v
```

## 算法一句话

`confidence = normalize(|B|) × (1 − α·normalize(|A|))`，按置信度选 Top-K 个空间位置传输，选中处 `0.5A + 0.5B` 融合，未选中处保留 A。

- α=0：退化为 `|B|`（只看发送方信号强度）
- α=1：纯 request map（对应 Where2comm 的 `R = 1 − C`，只看"A 缺什么"）

## 主要结论

1. 严格同等通信预算下，遮挡 ≥30% 时 Confidence-TopK 全面优于 Random-TopK，最大相对下降 **33.9%**（遮挡 50%、预算 10%，Cohen's d = −2.11，胜率 100%）。
2. 遮挡 10% 时出现交叉：低预算 Confidence 占优、高预算 Random 反超——因为 `|B|` 不建模"A 缺什么"。
3. 引入 request 项（α>0）可修复低预算下的错配，但高预算仍不如均匀覆盖：MSE 指标下逐像素降噪等价，均匀覆盖才是最优。这说明**任务指标决定了选择性通信的天花板**。
4. 最优 α 随预算变化（低预算 α→1，高预算 α→0），提示"预算自适应 α"是可行方向。

详见 `synthetic_torch/analysis_final/report_experiment_analysis.md` 与 `design_and_limitations.md`。
