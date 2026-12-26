#!/bin/bash
# 一键搭建 nvcc 编译工具链（TRT-LLM torch 后端 JIT 编译所需）
# 前置：~/miniconda3 已存在（见 REPRO.md 第 1 步）
set -e
CONDA=/home/oliver/miniconda3/bin/conda
NV13=/home/oliver/nvcc13
CH=/home/oliver/trt-project/cuda-home

echo '=== 1) 接受通道条款（新版 conda 门禁） ==='
$CONDA tos accept --override-channels --channel defaults 2>&1 | tail -1 || true
$CONDA tos accept --override-channels --channel https://conda.anaconda.org/nvidia 2>&1 | tail -1 || true

echo '=== 2) 独立环境安装完整 nvcc 13.0（含 gcc 依赖） ==='
if [ ! -e $NV13/bin/nvcc ]; then
  $CONDA create -p $NV13 -c nvidia -c defaults cuda-nvcc=13.0 -y
fi

echo '=== 3) 安装 cuRAND 头文件（采样 kernel 需要） ==='
$CONDA install -p $NV13 -c nvidia libcurand-dev -y 2>&1 | tail -1 \
  || $CONDA install -p $NV13 -c defaults libcurand-dev -y 2>&1 | tail -1

echo '=== 4) 构建 cuda-home 窗口（nvcc13 工具链 + WSL 驱动库） ==='
rm -rf $CH
mkdir -p $CH/bin
ln -sfn $NV13/bin/nvcc $CH/bin/nvcc
for f in $NV13/targets/x86_64-linux/bin/* $NV13/nvvm/bin/*; do
  ln -sfn "$f" "$CH/bin/$(basename "$f")"
done
ln -sfn $NV13/targets/x86_64-linux/include $CH/include
ln -sfn $NV13/nvvm $CH/nvvm
# lib64 为实际链接目录（flashinfer 用 -L$CUDA_HOME/lib64）
mkdir -p $CH/lib64
ln -sfn /usr/lib/wsl/lib/libcuda.so $CH/lib64/libcuda.so
ln -sfn /usr/lib/wsl/lib/libcuda.so.1 $CH/lib64/libcuda.so.1
# libcudart 来自 torch 依赖带入的 cu13 运行库
CUDART=$(find /home/oliver/miniconda3/envs/trtllm/lib/python3.12/site-packages/nvidia -name 'libcudart.so.13' | head -1)
ln -sfn "$CUDART" $CH/lib64/libcudart.so
ln -sfn "$CUDART" $CH/lib64/libcudart.so.13

echo '=== 5) 持久化到 ~/.bashrc（幂等） ==='
grep -q 'CUDA_HOME' ~/.bashrc || cat >> ~/.bashrc <<'EOF'
export CUDA_HOME=~/trt-project/cuda-home
export PATH=$CUDA_HOME/bin:~/miniconda3/envs/trtllm/bin:$PATH
EOF

echo '=== 6) 验证 ==='
$CH/bin/nvcc --version | tail -2
ls $CH/include/cuda_runtime.h $CH/include/curand.h $CH/lib64/libcuda.so $CH/lib64/libcudart.so
echo 'TOOLCHAIN OK — 重新打开终端或 source ~/.bashrc 后生效'
