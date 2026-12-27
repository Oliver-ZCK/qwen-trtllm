# qwen-trtllm

基于 **TensorRT-LLM 1.3.0**（PyTorch-first 后端）的 Qwen2.5-7B 量化部署与推理优化：
四档量化阶梯、双框架兼容性实测、并发扩展性压测。

> 姊妹篇 [yolo26-rk3588](https://github.com/Oliver-ZCK/yolo26-rk3588)：同一套方法论
> （量化标尺 + 真机口径 + 把优化实测到顶），跨越 CV/LLM 与国产 NPU/NVIDIA GPU。

## 核心结论

1. **BF16 7B 无法在 16GB 消费卡运行**——权重加载后 KV cache 无立足之地
   （六次配置实验证据链）。**量化不是优化手段，是运行前提**。
2. **INT8 weight-only 是甜点档**：71.0 tok/s（超 FP8 的 63.8）、MMLU 三档最高
   （70.20%）、校准仅 4 秒——被多数人选 FP8 的惯性低估。
3. **W4A16 的取舍实证**：速度 3.0×、MMLU 仅 -0.7pp，但长输出重复循环——
   INT4 的损伤集中在长程生成稳定性，不在知识推理。
4. **INT8-SQ 被 TRT-LLM 与 vLLM 同时拒绝**（量化 5 秒成功，部署双杀）——
   能量化 ≠ 能部署。
5. **并发扩展无饱和**：16 并发吞吐 12.6×、P50 延迟仅 +25%、边际效率 91%。
6. **并发下"体积即吞吐"**：并发 8 三档对照——W4A16 657 / FP8 520 / INT8-WO
   467 tok/s，排序完全由权重体积决定，实测全贴带宽理论上限（93%~106%）。
   INT8-WO 输 FP8 约 10%：INT8 权重反量化回 FP16 GEMM，吃不到 FP8
   tensor core 的低精度算力——量化选型要看"权重格式 × 计算路径"两维。

## 量化阶梯

| 档位 | 产物体积 | 校准（GPU） | 单流速度 | vs 基线 | MMLU | 质量 | TRT-LLM |
|---|---|---|---|---|---|---|---|
| **BF16 基线**（transformers，未优化参照） | 14.9 GB | — | 36.5 tok/s（三轮 ±0.5%） | 1× | 参照 | ✅ | — |
| FP8（权重+激活，E4M3） | 8.2 GB | **4.8 s**（GPU） | 63.8 / 59.4 tok/s | 1.75× | 68.40% | ✅ | ✅ |
| **INT8 weight-only** | 8.7 GB | **4 s**（GPU） | **71.0 tok/s** 🏆 | **1.94×** | **70.20%** | ✅ 连贯 | ✅ |
| **W4A16 (AWQ)** | 5.7 GB | 826 s（GPU，搜索缩放） | **109.5 tok/s** ⚡ | **3.0×** | 67.70% | ⚠️ 长输出重复循环 | ✅ |
| INT8 SmoothQuant | 8.7 GB | 5 s（GPU） | — | — | ❌ 双 runtime 拒绝加载 | — |

**带宽模型两层验证**（解码速度 ≈ 显存带宽 ÷ 权重体积）：

```
BF16：504 GB/s ÷ 14.9 GB ≈ 34 理论 → 实测 36.5 ✓
FP8： 504 GB/s ÷ 8.2 GB  ≈ 61 理论 → 实测 63.8 ✓
W4A16：504 ÷ 3.5         ≈ 144 理论 → 实测 109.5（76%，INT4 反量化开销）
```

两层均贴理论曲线：**速度瓶颈是权重体积（带宽需求），减体积 = 提速度**——
量化部署的核心逻辑链被实测验证。完整口径说明与输出样本对照见
[results/phase_b.md](results/phase_b.md)。

## 并发扩展（Phase C，trtllm-bench，500 请求）

| 并发 | 输出吞吐 | 单用户速度 | P50 延迟 | P99 |
|---|---|---|---|---|
| 1 | 75.1 tok/s | 75.1 | 1718 ms | 2737 ms |
| 8 | 519.7 tok/s（6.9×） | 65.4（-13%） | 1966 ms | 3148 ms |
| 16 | **948.3 tok/s**（12.6×） | 59.9（-20%） | 2151 ms | 3495 ms |

- **batching 边际效率 86%→91%，无饱和**：continuous batching 调度健康，
  单卡 7B FP8 的并发甜点至少在 16 以上
- **8 倍并发只付 14% 延迟代价换 6.9 倍吞吐**——continuous batching 价值的
  直接实证
- 单用户速度摊薄规律：75.1 → 65.4 → 59.9（-20%）——交互式场景低并发保体验、
  API 服务高并发保吞吐

**三档并发对照（并发 8，同一压测集，见 [phase_c.md](results/phase_c.md) 第 4 节）**：

| 档位 | 权重体积 | 输出吞吐 | 实测/带宽理论 |
|---|---|---|---|
| W4A16 | 5.7 GB | **657.4 tok/s** | 93% |
| FP8 | 8.2 GB | 519.7 tok/s | 106% |
| INT8-WO | 8.7 GB | 467.4 tok/s | 101% |

并发下吞吐 ∝ 1/权重体积（FP8 行为 trtllm-bench 口径，另两档 llmapi 口径）。

## 服务化验证（trtllm-serve）

OpenAI 兼容 API 起服务成功（FP8），标准客户端 3 请求：50.5 / 57.0 / 66.0 tok/s
（首请求预热爬升后稳定 ~66，接近 llmapi 直连口径），输出连贯。
API 服务层相对 llmapi 直连的额外开销 ~10%。

## 快速开始

```bash
conda activate trtllm

# 1. FP8 量化（GPU 校准约 5 秒；CPU 校准 223 秒亦可）
python scripts/quantize_fp8.py

# 2. 推理冒烟测试
python scripts/smoke_test_fp8.py

# 3. 终端交互聊天
python scripts/chat.py

# 4. MMLU 评测（ModelScope 数据 + 2000 题分层抽样）
python scripts/eval_mmlu.py
```

## 已知限制

- **W4A16 长输出重复循环**：INT4 典型退化，损伤集中 在长程生成稳定性
  （MMLU 仅 -0.7pp）；单轮问答场景不受影响
- **量化档绝对 PPL 未采信**：TRT-LLM 引擎 prompt_logprobs 打分存在
  未定位的口径问题（四轮诊断存档 ppl_v2.log），精度结论以 MMLU 为准
- **INT8-SQ / INT8-WO 的 vLLM 加载**：ModelOpt 导出格式与 vLLM 0.36
  ModelOpt loader 白名单不对应——格式兼容性需查目标 runtime 并实测

## 文档导航

- [REPRO.md](REPRO.md) —— 环境搭建完整复现指南（含速查表）
- [docs/issues.md](docs/issues.md) —— 关键技术问题与解决（六项）
- [results/phase_a.md](results/phase_a.md) —— 环境搭建证据链与 BF16 显存墙
- [results/phase_b.md](results/phase_b.md) —— 量化阶梯完整数据、MMLU、兼容性矩阵、PPL 限制
- [results/phase_c.md](results/phase_c.md) —— 并发压测、服务化验证、功耗数据

## 环境栈

| 组件 | 版本 | 说明 |
|---|---|---|
| TensorRT-LLM | 1.3.0（PyTorch-first） | pip，需 pypi.nvidia.com 额外源 |
| Python | 3.12.16（conda） | TRT-LLM 轮子不支持 3.13+ |
| nvcc | 13.0.88（独立环境 ~/nvcc13） | flashinfer JIT 编译用 |
| vLLM | 0.36.0（独立环境） | 框架对比用 |
| ModelOpt | 0.49.0 | 量化（FP8/AWQ/INT8-WO/SQ） |
| GPU | RTX 4070 Ti Super 16GB | WSL2 直通 |

## 许可证与致谢

- Qwen2.5-7B-Instruct：Apache 2.0（阿里云）
- TensorRT-LLM / ModelOpt：NVIDIA
- vLLM：Apache 2.0
- MMLU 数据：ModelScope opencompass/mmlu
- 量化校准数据：24 条合成中英文短文本（见 `scripts/quantize_fp8.py`）
