# Where2comm 真实数据复现记录（DAIR-V2X-C）

> 本目录记录大作业「加分线」：在真实 DAIR-V2X-C 数据上跑通 Where2comm 官方代码，验证论文核心的**通信率–精度权衡**。
> 状态：**已跑通**（2026-12-11）。定位是"关键到位"的机制验证，不是逐表复现。

## 1. 结果

数据：DAIR-V2X-C 车路协同 val 子集 **1789 帧**（train/val 同源，见第 5 节限制）。
模型：官方 `point_pillar_where2comm`，`dair_where2comm_max_multiscale_resnet.yaml`，训练 7 epoch。

| 配置 | AP@0.3 | AP@0.5 | AP@0.7 | comm_rate |
|---|---|---|---|---|
| 全融合（无通信预算） | 0.7132 | **0.6676** | 0.4914 | — |
| comm_thre = 0.05 | 0.6690 | 0.6201 | 0.4493 | 1.61% |
| comm_thre = 0.10 | 0.6669 | 0.6146 | 0.4455 | 0.649% |
| comm_thre = 0.30 | 0.6302 | 0.5779 | 0.4260 | 0.174% |

三条结论：

1. **通信效率成立**：只传 1.61% 的空间区域，AP@0.5 保留全融合的 **92.9%**；压到 0.174% 仍保留 86.6%。
2. **阈值–通信率–精度严格单调**：阈值↑ → 通信率↓ → AP↓，与论文曲线形状一致。
3. **绝对指标不可直接对比论文**：论文 DAIR-V2X 上 AP@0.5 ≈ 0.61，本复现 0.6676 甚至更高，但训练/验证同源（见第 5 节），存在乐观偏差。

## 2. 实际环境（与官方 INSTALL 的差异）

官方要求 Python 3.7 + torch 1.10.1+cu111 + CUDA 11.2 + **spconv 1.2.1**。实际搭建时 spconv 全程编译失败，最终绕过。

| 项 | 官方 | 实际 |
|---|---|---|
| 环境路径 | conda env | `/mnt/proj/envs/where2comm`（持久化目录） |
| Python | 3.7 | 3.7.20 |
| PyTorch | 1.10.1+cu111 | **1.8.1+cu111** |
| CUDA | 11.2 | 11.5（`CUDA_HOME=/usr`） |
| 编译器 | 默认 | `CC=gcc-9`、`CXX=g++-9`、`CUDAHOSTCXX=/usr/bin/g++-9` |
| spconv | 1.2.1 | **未安装**，`SpVoxelPreprocessor` 改纯 NumPy |
| GPU | T4 16GB | T4 16GB（HAMI 虚拟化） |

5 个 C++ 扩展已编译通过：`box_overlaps`、`iou3d_nms_cuda`、`roiaware_pool3d_cuda`、`pointnet2_stack_cuda`、`pointnet2_batch_cuda`。

## 3. 三处工程替代（影响可比性，报告中必须说明）

1. **spconv → NumPy 体素化**
   官方 `SpVoxelPreprocessor` 用 spconv 1.2.1 的 `VoxelGenerator`（CPU）。spconv 2.x 删除了该接口，1.2.1 源码编译连续失败（cuDNN 缺失、cudnn 9 带入 CUDA 12 污染、GCC 11 的 `parameter packs not expanded`、`libpthread.a` 静态链接冲突等）。
   最终用纯 NumPy 重写 `opencood/data_utils/pre_processor/sp_voxel_preprocessor.py`：按 `cav_lidar_range` 过滤 → floor 到体素索引 → 稳定排序 → `max_voxel` 截断，输出 `voxel_features / voxel_coords / voxel_num_points`。
   **差异**：体素内点采样与排序细节与官方不完全等价。

2. **pypcd → 自写 PCD 解析器**
   `pypcd 0.1.1` 是 Python 2 代码（`import cStringIO`），Python 3.7 无法导入；`pypcd4` 要求 Python ≥3.8.2，装不上。
   最终在 `opencood/utils/pcd_utils.py` 末尾追加纯 Python 解析器，支持 `binary / binary_compressed / ascii`，`binary_compressed` 用已编译的 `python-lzf` 解压。
   **关键发现**：DAIR-V2X 的 PCD 是 **5 字段**，不是常见的 4 字段：

   ```
   FIELDS x y z intensity timestamp
   SIZE   4 4 4 1         8
   TYPE   F F F U         F
   ```

   每点 21 字节，`intensity` 为 **uint8**（0–255，代码里 `/256` 归一化），`timestamp` 为 float64。dtype 必须按 header 的 `SIZE` 动态生成（`U1`→uint8、`F8`→float64），写死 4×float32 会导致 intensity 读到垃圾值。
   校验：64895 点，XYZ 范围正常，intensity ∈ [0.0039, 0.9922]。

3. **mmcv 未安装 → DCN 可选导入**
   `dcn_net.py` 无条件 `from mmcv.ops import DeformConv2dPack`，但 yaml 中 `dcn` 被注释掉、实际不实例化。改为 `try/except` 并置 `DCN = None`。

## 4. 训练与推理的实际配置

| 参数 | 官方 yaml | 实际 | 原因 |
|---|---|---|---|
| batch_size | 6 | **2** | batch=6 触发 `HAMI-core cuMemoryAllocate failed`（显存配额） |
| epoches | 30 | **7** | 时间成本；1 epoch 时 AP@0.5 仅 0.14，7 epoch 后达 0.6676 |
| num_workers | 8 | **0** | `/dev/shm` 仅 64MB，多 worker 传体素数据触发 `Bus error` |
| pin_memory | True | False | 同上 |
| train.json | 4811 帧 | **val.json（1789 帧）** | 上传的是 val 精简集，无 train.json |

其他必修的兼容性补丁：

- `train.py` 末尾硬编码 `/GPFS/...` 的自动 inference → `run_test = False`
- `torch.concat` 是 torch≥1.10 API，环境为 1.8.1 → 全局替换为 `torch.cat`
- `--fusion_method no` 不可用：`IntermediateFusionDatasetDAIR` 未实现 `post_process_no_fusion`
- checkpoint 目录的 `config.yaml` 含 numpy YAML tag，`yaml.safe_load` 会失败，需文本插入

## 5. 限制（写进报告，别回避）

1. **训练/验证同源**：训练与评估都用 `val.json` 的 1789 帧，AP 存在乐观偏差，不可与论文表格直接比较。论文是 4811 训练 + 1789 验证。
2. **体素化实现替代**：NumPy 版与官方 spconv 版不等价，可能带来细微差异。
3. **训练轮次不足**：7 epoch vs 官方 30，且 batch 仅为官方 1/3。
4. **数据规模不足**：仅 val 子集，未使用 4811 帧训练集。

## 6. 复现命令（HPC 上）

```bash
# 环境
source /opt/conda/etc/profile.d/conda.sh
conda activate /mnt/proj/envs/where2comm
cd /mnt/proj/Where2comm

# 数据加载自检（应输出 DATASET_OK 1789）
python /mnt/proj/check_data.py

# 训练（checkpoint 目录按实际替换）
python -u opencood/tools/train.py \
    -y opencood/hypes_yaml/dair-v2x/dair_where2comm_max_multiscale_resnet.yaml \
    --model_dir <checkpoint目录>

# 推理（带通信率）
python -u opencood/tools/inference.py \
    --model_dir <checkpoint目录> \
    --fusion_method intermediate_with_comm \
    --comm_thre 0.05 --save_vis_n 0
```

结果写入 `<checkpoint目录>/result.txt`，格式 `Epoch | AP@0.3 | AP@0.5 | AP@0.7 | comm_rate | comm_thre`。

## 7. 踩坑清单（按出现顺序）

1. 新终端默认 `sh`，`source` 不可用 → 先 `bash`
2. conda 官方源被墙 → 配清华 TUNA；`-c conda-forge` 会绕过镜像，需写完整 URL
3. `cudatoolkit-dev` 失败、nvcc GLIBC 报错 → apt 装 `nvidia-cuda-toolkit`（CUDA 11.5）
4. cmake 版本过高 → `cmake==3.20.2`
5. spconv 编译：缺 cuDNN → cudnn 9 带入 CUDA 12 污染 → GCC 11 报错 → `libtinfo.so` 缺失 → nvlink `libpthread.a` 冲突，最终放弃
6. `python setup.py develop` 触发 numba/opencv 降级 → 改用 `pip install -e . --no-deps`
7. `import numba` / `import cv2` segfault → 重装 `numba==0.56.4`、`llvmlite==0.39.1`、`opencv-python==4.5.5.64`
8. 平台重启后 apt 层重置 → `libGL.so.1` 缺失，重装 `libgl1 libglib2.0-0`
9. 扩展验证报 `libc10.so` 找不到 → 验证前必须先 `import torch`
10. `box_overlaps.pyx doesn't match any files` → 必须从仓库根目录跑 `setup.py`，不能在 `opencood/utils/` 内
11. DataLoader `Bus error` → `/dev/shm` 64MB，`num_workers=0`
12. `torch.concat` 不存在 → 改 `torch.cat`
13. `config.yaml` 含 numpy tag → 不能 `yaml.safe_load`，改文本插入

## 8. 与合成实验的衔接

- `synthetic_torch/`：**机制验证**——控制变量下证明"空间置信度选择优于随机选择"及其适用边界。
- 本目录：**系统验证**——在真实 LiDAR 数据上确认"少量通信即可保持检测精度"。

两者互相印证：合成实验发现"只有观测缺失与信号强度强相关时，置信度选择才优于随机"，正对应真实场景中"感知信息空间异质性"是 Where2comm 有效的先决条件。
