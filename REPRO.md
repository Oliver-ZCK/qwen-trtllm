# 环境复现指南（REPRO）

从零复现本项目环境的完整步骤。所有命令在 WSL2 Ubuntu 中执行。
> 本指南每一步都经过实机验证（2026-12），含避坑要点；原理性踩坑分析见 docs/pitfalls.md。

## 0. 前置条件

- Windows 10/11 + NVIDIA GPU（≥8GB 显存推荐）+ 最新 Windows NVIDIA 驱动
- WSL2（`wsl --install`；注意老版 wsl.exe 对新发行版名支持不全，升级到 Store 版 WSL）
- 磁盘 ≥60GB（环境 ~14GB + BF16 权重 15GB + FP8 产物 8.7GB）

## 1. conda 环境

```bash
# Miniconda（清华镜像）
wget https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3

# 命名环境（TRT-LLM 1.3.0 轮子最高支持 cp312，系统的 3.13/3.14 不行）
~/miniconda3/bin/conda create -n trtllm python=3.12 -y \
  --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
```

## 2. TensorRT-LLM + 依赖

```bash
~/miniconda3/envs/trtllm/bin/pip install --upgrade pip \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

# 关键：PyPI 上的 tensorrt-llm 是占位包，真轮子在 pypi.nvidia.com
~/miniconda3/envs/trtllm/bin/pip install tensorrt-llm \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://pypi.nvidia.com/
```

## 3. 系统级依赖（pip 装不了的）

```bash
# MPI 运行库（TRT-LLM import 时必需，单卡也要）
sudo apt-get install -y libopenmpi-dev openmpi-bin
# ninja（JIT 编译调度器）
~/miniconda3/envs/trtllm/bin/pip install ninja
```

## 4. nvcc 编译链（独立 conda 环境，不污染主环境）

TRT-LLM torch 后端首次推理时，flashinfer 会 JIT 编译采样 kernel，需要完整 nvcc。
注意：pip 包 `nvidia-cuda-nvcc-cu12` 只含 ptxas（无 nvcc 主程序），不能用；
PyPI 上也没有完整 nvcc 的 cu13 轮子 → 走 conda NVIDIA 官方频道：

```bash
# 新版 conda 需先接受通道条款
~/miniconda3/bin/conda tos accept --override-channels --channel defaults
~/miniconda3/bin/conda tos accept --override-channels \
  --channel https://conda.anaconda.org/nvidia

# 独立环境（cuda-nvcc 依赖 gcc_linux-64，在 defaults 频道，所以不能只留 nvidia）
~/miniconda3/bin/conda create -p ~/nvcc13 -c nvidia -c defaults cuda-nvcc=13.0 -y
```

然后把工具链"窗口化"到项目目录（flashinfer 通过 CUDA_HOME 找编译器，
它链接用 `lib64` 子目录、包含 `libcuda.so`（WSL 驱动直通层提供）——细节见
`scripts/setup/build_toolchain.sh`，一键完成全部符号链接）：

```bash
bash scripts/setup/build_toolchain.sh
```

并在 shell 配置（如 ~/.bashrc）中持久化：

```bash
export CUDA_HOME=~/trt-project/cuda-home
export PATH=~/trt-project/cuda-home/bin:~/miniconda3/envs/trtllm/bin:$PATH
```

> 为什么不把 nvcc 装进 trtllm 环境：conda 求解器会因 pip 安装的 python↔pip 依赖
> 在单通道下无法满足而拒绝求解；独立环境绕开此冲突。详见 docs/pitfalls.md 坑 9。

## 5. 下载模型权重（国内用 ModelScope）

```bash
~/miniconda3/envs/trtllm/bin/pip install modelscope
~/miniconda3/envs/trtllm/bin/modelscope download \
  --model Qwen/Qwen2.5-7B-Instruct --local_dir ~/models/qwen2.5-7b-instruct
```

## 6. 验证清单

```bash
export CUDA_HOME=~/trt-project/cuda-home
export PATH=$CUDA_HOME/bin:~/miniconda3/envs/trtllm/bin:$PATH

python -c "import tensorrt_llm; print(tensorrt_llm.__version__)"   # 1.3.0
nvidia-smi                                                          # GPU 直通正常
nvcc --version                                                      # 13.0.x
python scripts/smoke_test_fp8.py                                    # 首次运行含 JIT 编译，约 3-8 分钟
```

## 7. 常见问题速查

| 症状 | 原因 | 解法 |
|---|---|---|
| `Impossible to fit in any sequence in kvCache` | 权重+KV 池超出显存 | 降 `max_seq_len` / 减小 `free_gpu_memory_fraction` / 用量化模型 |
| `No module named tensorrt_llm.commands.build` | TRT-LLM 1.x 无引擎编译（PyTorch-first） | 直接 `trtllm-serve serve <HF目录>`，无需转换 |
| CLI 报 `AssertionError: cuda_home is not None` | 未设 CUDA_HOME | 见第 4 步的 export |
| `No such file or directory: 'ninja'` | 子进程 PATH 不含环境 bin | 用激活后的环境跑，或 runner 脚本显式设置 PATH |
| conda install 报 RattlerUnsatisfiable | 单通道缺依赖（如 gcc_linux-64） | 补 defaults 通道，或建独立环境绕开 |
| pip 装 tensorrt-llm 后 import 失败 | 装到了空占位包 | 加 `--extra-index-url https://pypi.nvidia.com/` 重装 |
| `No such file or directory: 'ninja'`（首次推理） | JIT 编译调度器缺失 | `pip install ninja` |
| JIT 编译报 `cuda_runtime.h / curand.h: not found` | CUDA 头文件不全 | `bash scripts/setup/build_toolchain.sh` 一键补齐 |
| 链接报 `cannot find -lcuda` | WSL 驱动库不在链接路径 | build_toolchain.sh 已含 lib64→/usr/lib/wsl/lib 链接 |
| nohup 后台任务无声死亡 | WSL 会话断开后虚拟机 ~8s 关机 | 长任务保持客户端连接（勿脱离） |
| conda install 要求 `conda tos accept` | 新版 conda 通道条款门禁 | 按提示执行 tos accept，或 --override-channels 绕开 |
| CPU 密集任务（量化/编译）莫名被杀（exit 137） | WSL 内存默认只有宿主一半 | `C:\Users\Oliver\.wslconfig` 设 `memory=24GB` 后 `wsl --shutdown` |
| 放置过夜的后台任务早上全部消失 | 机器睡眠会挂起 WSL 虚拟机 | 电源保活进程（SetThreadExecutionState）或关闭睡眠 |
| 数据集下载卡死（如 MMLU 原始源站） | HF 镜像有出口限流；部分数据集绕过镜像直连原始源 | 换数据源（ModelScope）或错峰重试 |
