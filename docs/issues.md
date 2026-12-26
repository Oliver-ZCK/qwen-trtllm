# 关键问题与解决

部署过程中遇到的核心技术问题，按"问题 → 根因分析 → 解法"整理。
日常操作类琐事（缺包、路径、工具版本）已归入 [REPRO.md](../REPRO.md) 的问题速查表。

---

## 1. BF16 7B 无法装入 16GB 显存（核心问题）

**现象**：加载 Qwen2.5-7B（BF16）时报
`AssertionError: Impossible to fit in any sequence in kvCache`。

**根因分析**：KV cache 预分配池的预算公式为

```
池预算 = free_gpu_memory_fraction × 总显存 − 已占用显存
```

BF16 权重 14.2GB 加载后仅剩 ~700MB 可用。而单序列 KV 需求随上下文线性增长：

```
每 token KV = 2(K+V) × 层数(28) × KV头(4) × 头维(128) × 2B ≈ 57KB/token
默认 32K 上下文 → 单序列 1.87GB ≫ 剩余显存
```

**收敛过程**（六次实验，每次排除一个假设）：默认配置 → 砍上下文至 4096
（单序列需求降至 234MB）→ KV 池比例 5%→50%→95% 扫描 → 全部失败，
证实池预算恒为负数，BF16 7B 在该卡上数学无解。完整证据链见
[phase_a.md](../results/phase_a.md)。

**解法**：FP8 量化（权重 14.2GB → 8.2GB），剩余显存升至 ~8GB，问题消失。

**结论**：在消费级显卡上部署 7B 级模型，**量化不是优化手段，而是运行前提**。
部署工程师的显存预算算术（权重 + 激活 + KV 池 + 上下文开销）应成为肌肉记忆。

## 2. TRT-LLM 1.x 架构转向：PyTorch-first，无引擎编译

**现象**：按 0.x 教程寻找 `trtllm-build` 命令，不存在。

**根因**：TRT-LLM 1.x 转向 PyTorch-first 架构——模型直接从 HF checkpoint 目录
运行，优化在运行时完成（torch.compile + JIT kernel），引擎编译退居 legacy 路径。

**影响与解法**：直接 `trtllm-serve serve <HF目录>` 或 llmapi Python API 加载；
量化通过 ModelOpt 产出带 `hf_quant_config.json` 的量化 checkpoint，服务方式不变。

**教训**：大版本升级会改变工作流范式。网上教程存在版本滞后，以实装版本的
CLI（`--help`）和自带示例为准，并锁定版本记录（见 REPRO.md）。

## 3. wheel ABI 约束与 NVIDIA 双源分发结构

**现象**：Python 3.14 环境装 tensorrt-llm 报 `Didn't find wheel`；装完 import 失败。

**根因**：①TRT-LLM 轮子含针对特定 CPython 版本编译的二进制（cp310/cp312），
3.14 的 ABI 不匹配；②PyPI 上的 tensorrt-llm 是占位包，真身托管在
pypi.nvidia.com，需 `--extra-index-url` 双源安装。

**解法**：conda 建 Python 3.12 环境 + 双源安装。

**教训**：①wheel 是编译产物，"支持哪个 Python 版本"由上游构建矩阵决定，
系统自带 Python 太新时需要独立解释器（venv 只隔离包，不换解释器）；
②NVIDIA 系包的"PyPI 占位 + nvidia 源真身"是常见分发模式。

## 4. 首次推理暴露完整 JIT 工具链需求

**现象**：`import tensorrt_llm` 通过，但首次 `generate()` 时 flashinfer
现场 JIT 编译采样 kernel，依次缺 ninja、nvcc、CUDA 头文件（cuda_runtime.h、
curand.h）、驱动库（libcuda），五连失败。

**根因分析**：torch 后端的推理 kernel 是运行时编译的，编译链每一环都有独立来源：
ninja（pip）、nvcc 完整版（pip 包只含 ptxas，需 conda NVIDIA 频道的 cuda-nvcc
并解决其对 gcc 依赖）、CUDA 头文件（运行库轮子不带，随 nvcc 环境安装）、
libcuda（WSL 场景由 Windows 驱动直通层 `/usr/lib/wsl/lib/` 提供）。

**解法**：nvcc 装入独立 conda 环境（与主环境隔离，避免求解器冲突），
通过符号链接"窗口"目录暴露给 CUDA_HOME；驱动库单独链接。已固化为一键脚本
`scripts/setup/build_toolchain.sh`。

**教训**：**环境验证通过（import OK）≠ 推理可用**。JIT 编译型框架的首次真实
推理才会暴露完整工具链需求——部署验收必须包含一次端到端真实推理。

## 5. 系统库与 Python 包的分层边界

**现象**：`import tensorrt_llm` 报 `cannot load MPI library`。

**根因**：TRT-LLM 架构自带多卡并行（MPI 通信层），pip 的 mpi4py 是编译产物，
MPI 运行库本体是系统 C 库，pip 无法提供。

**解法**：`apt install libopenmpi-dev openmpi-bin`。

**教训**：部署环境的依赖分布在三层——Python 包（pip）、解释器版本（conda）、
系统 C 库（apt）。排查依赖问题时先定位"它住在哪一层"。
