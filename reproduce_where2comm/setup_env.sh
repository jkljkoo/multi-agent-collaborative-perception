#!/usr/bin/env bash
# Where2comm 环境一键搭建脚本（Linux，江苏师范大学算力平台）
# 用法：bash setup_env.sh
set -e

echo "=============================================="
echo " Step 1/4  创建 conda 环境 (python3.7 + CUDA11.2)"
echo "=============================================="
conda create -n where2comm python=3.7 cmake=3.22.1 cudatoolkit=11.2 cudatoolkit-dev=11.2 -y
# 兼容不同平台的 conda 激活方式
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate where2comm
conda install -y cudnn -c conda-forge
conda install -y boost

echo "=============================================="
echo " Step 2/4  安装 PyTorch 1.10.1 (cu111)"
echo "=============================================="
pip install torch==1.10.1+cu111 torchvision==0.11.2+cu111 torchaudio==0.10.1 \
    -f https://download.pytorch.org/whl/torch_stable.html

echo "=============================================="
echo " Step 3/4  编译安装 spconv 1.2.1 (勿用 2.x!)"
echo "=============================================="
# 导出 CUDA 路径，避免编译时找不到 nvcc
export CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"

if [ ! -d spconv ]; then
    git clone https://github.com/traveller59/spconv.git
fi
cd spconv
git checkout v1.2.1
git submodule update --init --recursive
python setup.py bdist_wheel
pip install ./dist/spconv-1.2.1-*.whl
cd ..

echo "=============================================="
echo " Step 4/4  安装 Where2comm (OpenCOOD)"
echo "=============================================="
if [ ! -d Where2comm ]; then
    git clone https://github.com/MediaBrain-SJTU/Where2comm.git
fi
cd Where2comm
pip install -r requirements.txt
python setup.py develop
python opencood/utils/setup.py build_ext --inplace
python opencood/pcdet_utils/setup.py build_ext --inplace
cd ..

echo "=============================================="
echo " 验证安装"
echo "=============================================="
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import spconv; print('spconv', spconv.__version__)"

echo "=============================================="
echo " 环境搭建完成！下一步：下载数据 + 改 config 路径 + 训练"
echo " 详见 README.md"
echo "=============================================="
