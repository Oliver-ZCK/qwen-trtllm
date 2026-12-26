# qwen-trtllm

基于 **TensorRT-LLM** 的 Qwen2.5-7B 量化部署与推理优化。

> 本项目与 [yolo26-rk3588](https://github.com/Oliver-ZCK/yolo26-rk3588)（YOLO26n 部署 RK3588 NPU）构成姊妹篇：
> 同一套方法论（量化标尺 + 真机口径 + 把优化实测到顶），跨越 CV/LLM 与国产 NPU/NVIDIA GPU 两个维度。

## 核心结论（Phase A 实测）

**Qwen2.5-7B 的 BF16 权重（14.2GB）无法在 16GB 消费级显卡上运行**——权重加载后剩余显存
不足以容纳任何长度的 KV cache（证据链见 [results/phase_a.md](results/phase_a.md)）。
在本项目的目标硬件（RTX 4070 Ti Super 16GB）上，**量化不是优化手段，而是运行前提**。

## 首批结果

| 项 | 值 |
|---|---|
| 模型 | Qwen2.5-7B-Instruct（ModelOpt FP8 PTQ，24 条合成文本校准 223s） |
| 权重体积 | BF16 14.9GB → **FP8 8.2GB**（-45%） |
| 单流生成速度 | **63.8 tok/s**（冒烟首测：19 tokens / 0.30s，batch=1） |
| 速度分析 | 63.8 ≈ 显存带宽理论上限（504GB/s ÷ 8.2GB ≈ 61 tok/s），解码阶段已贴带宽极限 |
| 量化产物 | HF 格式 + `hf_quant_config.json`，TRT-LLM 直接加载 |

> 冒烟首测为单条 prompt 的非正式数据；严谨压测（trtllm-bench，多并发梯度）随 Phase B/C 更新。

## 快速开始

```bash
# 环境：WSL2 + Ubuntu + conda（完整搭建步骤见 REPRO.md）
conda activate trtllm

# 1. FP8 量化（CPU 上校准，避开显存墙，约 5 分钟）
python scripts/quantize_fp8.py

# 2. 推理冒烟测试
python scripts/smoke_test_fp8.py

# 3. 终端交互聊天
python scripts/chat.py
```

## 量化阶梯（路线图）

| 档位 | 配置 | 状态 |
|---|---|---|
| FP8 | `mtq.FP8_DEFAULT_CFG` | ✅ 已完成（本仓库当前基线） |
| W4A16 | `mtq.INT4_AWQ_CFG` | 🔜 Phase B |
| INT8 | `mtq.INT8_SMOOTHQUANT_CFG` | 🔜 Phase B |
| 并发压测 | `trtllm-bench` | 🔜 Phase C |

## 文档导航

- [REPRO.md](REPRO.md) —— 环境搭建完整复现指南
- [docs/issues.md](docs/issues.md) —— 关键问题与解决（显存预算算术、PyTorch-first 架构转向、JIT 工具链完整性）
- [results/phase_a.md](results/phase_a.md) —— Phase A 完整数据与证据链

## 环境栈

| 组件 | 版本 | 说明 |
|---|---|---|
| TensorRT-LLM | 1.3.0（PyTorch-first 架构） | pip，需 pypi.nvidia.com 额外源 |
| Python | 3.12.16（conda 环境） | TRT-LLM 轮子不支持 3.13+ |
| nvcc | 13.0.88（独立 conda 环境） | flashinfer JIT 编译用 |
| GPU | RTX 4070 Ti Super 16GB | WSL2 直通 |

## 许可证与致谢

- Qwen2.5-7B-Instruct：Apache 2.0（阿里云）
- TensorRT-LLM / ModelOpt：NVIDIA
- 量化校准数据：24 条合成中英文短文本（见 `scripts/quantize_fp8.py`）
