# qwen-trtllm

基于 **TensorRT-LLM 1.3.0**（PyTorch-first 后端）的 Qwen2.5-7B 量化部署与推理优化：
四档量化阶梯、双框架兼容性实测、并发扩展性压测。

> 姊妹篇 [yolo26-rk3588](https://github.com/Oliver-ZCK/yolo26-rk3588)：同一套方法论
> （量化标尺 + 真机口径 + 把优化实测到顶），跨越 CV/LLM 与国产 NPU/NVIDIA GPU。

## 核心结论

1. **BF16 7B 无法在 16GB 消费卡运行**——权重加载后 KV cache 无立足之地
   （六次配置实验证据链）。**量化不是优化手段，是运行前提**。
2. **INT8 weight-only 是甜点档**：MMLU 全量 14042 题三档最高（70.36%）、
   单流速度与 FP8 同口径相当（长输出满额复核 72.5 vs 74.8 tok/s，FP8 快 ~3%；
   63.8 为短输出冒烟口径，固定开销稀释、系统性低估，见 issues 第 8 条）、
   校准仅 4 秒——精度与工程性立足，被多数人选 FP8 的惯性低估。
3. **W4A16 的取舍实证**：速度 3.0×、MMLU 仅 -1.8pp（全量口径 vs FP8），
   但长输出重复循环——INT4 的损伤集中在长程生成稳定性，不在知识推理。
4. **INT8-SQ 被 TRT-LLM 与 vLLM 同时拒绝**（量化 5 秒成功，部署双杀）——
   能量化 ≠ 能部署。
5. **并发扩展无饱和**：16 并发吞吐 12.6×、P50 延迟仅 +25%、边际效率 91%。
6. **并发下"体积即吞吐"**：并发 8 三档对照——W4A16 657 / FP8 520 / INT8-WO
   467 tok/s，排序完全由权重体积决定，实测全贴带宽理论上限（93%~106%）；
   c16 W4A16 破千（1035.6 tok/s）。INT8-WO 输 FP8 约 10%：INT8 权重反量化回
   FP16 GEMM，吃不到 FP8 tensor core 的低精度算力——量化选型要看
   "权重格式 × 计算路径"两维。
7. **框架对比（2026-12-27 同口径复核修正）**：同为 FP8，长输出满额下单流
   TRT-LLM 74.8 vs vLLM 67.1（快 ~11%），并发 8 TRT-LLM 快 6.8%（519.7 vs
   486.5）——FP8 档 TRT-LLM 全程占优。原"单流 vLLM 快 10%"系口径错位
   （TRT-LLM 63.8 为短输出冒烟，见 issues 第 8 条）；跨框架对比仍必须实测。

## 量化阶梯

| 档位 | 产物体积 | 校准（GPU） | 单流速度 | vs 基线 | MMLU（全量） | 质量 | TRT-LLM |
|---|---|---|---|---|---|---|---|
| **BF16 基线**（transformers，未优化参照） | 14.9 GB | — | 36.5 tok/s（三轮 ±0.5%） | 1× | 参照 | ✅ | — |
| FP8（权重+激活，E4M3） | 8.2 GB | **4.8 s**（GPU） | 63.8 / 59.4 tok/s | 1.75× | 69.42% | ✅ | ✅ |
| **INT8 weight-only** | 8.7 GB | **4 s**（GPU） | **71.0 tok/s** 🏆 | **1.94×** | **70.36%** | ✅ 连贯 | ✅ |
| **W4A16 (AWQ)** | 5.7 GB | 826 s（GPU，搜索缩放） | **109.5 tok/s** ⚡ | **3.0×** | 67.65% | ⚠️ 长输出重复循环 | ✅ |
| INT8 SmoothQuant | 8.7 GB | 5 s（GPU） | — | — | ❌ 双 runtime 拒绝加载 | — |

MMLU 为全量 14042 题口径（0-shot 字母提取，三模型同题同打分；与抽样 2000 题
复测排序完全一致，见 [phase_c.md](results/phase_c.md) 第 5 节）。

**速度口径注（2026-12-27 复核）**：表中单流速度为 llmapi 冒烟口径，**输出
长度不同不可横向比较**——FP8 的 63.8/59.4 为短输出（19 tok，每请求固定开销
~40ms 稀释，系统性低估 ~15%）；同口径长输出满额复核：FP8 74.8（≈bench 75.1）、
INT8-WO 72.5（71.0 复现）、AWQ 111.2（109.5 复现）——**同口径下 FP8 快 ~3%**，
"INT8-WO 快于 FP8"系口径错位，机理与修正详见 issues 第 8 条。

**带宽模型两层验证**（解码速度 ≈ 显存带宽 ÷ decode 活跃读取）：

```
BF16：  504 GB/s ÷ 14.9 GB（全量化层）      ≈ 34 理论 → 实测 36.5 ✓
FP8：   504 ÷ 8.2 GB（量化层+lm_head）      ≈ 61 理论 → 实测 74.8 长输出 ✓（63.8 为短输出冒烟）
W4A16： 504 ÷ 4.38 GB（量化层 3.26+lm_head 1.09）≈ 115 理论 → 实测 109.5–111.2 ✓（95–97%）
```

> **【2026-12-27 复核】** 原"W4A16 76%（INT4 反量化开销）"系分母漏算
> lm_head（BF16 1.09GB，每 token 算 logits 必读；embed 仅 prefill 不计入），
> safetensors 实测构成见 phase_b 2.2。**单流全员贴极限（95–108%）**，
> 反量化税单流仅 3–5%，并发口径（c8 71% / c16 56%，同 4.38GB 分母）才是
> 税显形之处。

两层均贴理论曲线：**速度瓶颈是权重体积（带宽需求），减体积 = 提速度**——
量化部署的核心逻辑链被实测验证。完整口径说明与输出样本对照见
[results/phase_b.md](results/phase_b.md)。

## 并发扩展（Phase C，trtllm-bench，500 请求）

| 并发 | 输出吞吐 | 单用户速度 | P50 延迟 | P99 |
|---|---|---|---|---|
| 1 | 75.1 tok/s | 75.1 | 1718 ms | 2737 ms |
| 8 | 519.7 tok/s（6.9×） | 65.4（-13%） | 1966 ms | 3148 ms |
| 16 | **948.3 tok/s**（12.6×） | 59.9（-20%） | 2151 ms | 3495 ms |

- **batching 边际效率 86%→91%，无饱和**：continuous batching 调度健康；
  c16 三档对照贴合度松动（73%~96%）——单实例并发甜点在 c8~c16 区间
- **8 倍并发只付 14% 延迟代价换 6.9 倍吞吐**——continuous batching 价值的
  直接实证
- 单用户速度摊薄规律：75.1 → 65.4 → 59.9（-20%）——交互式场景低并发保体验、
  API 服务高并发保吞吐

**三档并发对照（同一压测集，见 [phase_c.md](results/phase_c.md) 第 4 节）**：

| 档位 | 权重体积 | c8 吞吐 | c16 吞吐 |
|---|---|---|---|
| W4A16 | 5.7 GB | **657.4 tok/s** | **1035.6 tok/s** ⚡破千 |
| FP8 | 8.2 GB | 519.7 tok/s | 948.3 tok/s |
| INT8-WO | 8.7 GB | 467.4 tok/s | 788.7 tok/s |

并发下吞吐 ∝ 1/权重体积：c8 三档全贴带宽理论（93%~106%），c16 贴合度松动
（73%~96%）——并发甜点在 c8~c16 区间（FP8 行 trtllm-bench 口径，另两档 llmapi）。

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

# 4. MMLU 评测（抽样 2000 题；全量 14042 题用 scripts/eval_mmlu_full.py）
python scripts/eval_mmlu.py

# 5. 并发压测与框架对照（模型路径在脚本顶部配置）
python scripts/concurrent_eval.py   # llmapi 三档并发对照
python scripts/vllm_fp8_c8.py       # vLLM FP8 并发 8
```

## 已知限制

- **W4A16 长输出重复循环**：INT4 典型退化，损伤集中 在长程生成稳定性
  （MMLU 全量仅 -1.8pp）；单轮问答场景不受影响
- **TRT-LLM 引擎 PPL 打分路径系统性失真（已裁决）**：同权重同文本同公式
  340.7 vs vLLM 10.21（33×），生成连贯性与量级合理性双证定罪——真实
  FP8 PPL = 10.2（vs BF16 +37%，正常区间），证据链见
  [docs/issues.md](docs/issues.md) 第 7 条
- **INT8-SQ / INT8-WO 的 vLLM 加载**：ModelOpt 导出格式与 vLLM 0.36
  ModelOpt loader 白名单不对应——格式兼容性需查目标 runtime 并实测

## 文档导航

- [REPRO.md](REPRO.md) —— 环境搭建完整复现指南（含速查表）
- [docs/issues.md](docs/issues.md) —— 关键技术问题与解决（七项）
- [results/phase_a.md](results/phase_a.md) —— 环境搭建证据链与 BF16 显存墙
- [results/phase_b.md](results/phase_b.md) —— 量化阶梯完整数据、MMLU、兼容性矩阵、PPL 限制
- [results/phase_c.md](results/phase_c.md) —— 并发压测、三档并发对照、框架对比、MMLU 全量、功耗数据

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
