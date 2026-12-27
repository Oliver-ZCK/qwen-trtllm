# Phase B 数据：量化阶梯与校准成本

日期：2026-12-26/27 | 硬件：RTX 4070 Ti Super 16GB（WSL2） | 模型：Qwen2.5-7B-Instruct
量化框架：NVIDIA ModelOpt 0.49.0（mtq API + export_hf_checkpoint）

## 1. 量化阶梯总表

| 档位 | 权重格式 | 产物体积 | 校准成本 | 单流速度 | vs 基线 | MMLU | 输出质量 | TRT-LLM 兼容 |
|---|---|---|---|---|---|---|---|---|
| **BF16 transformers 基线**（未优化参照） | BF16，2B/参数 | 14.9 GB | — | **36.5 tok/s**（三轮 36.7/36.3/36.6） | 1× | 参照 | ✅ 连贯 | — |
| FP8 | E4M3 浮点，权重+激活 | 8.2 GB | **4.8 s**（GPU） | 63.8 / 59.4 tok/s | **1.75×** | **68.40%** | ✅ 连贯 | ✅ |
| INT8 weight-only | INT8 权重 + FP16 激活 | 8.7 GB | **4 s**（GPU 校准） | **71.0 tok/s** 🏆 | **1.94×** | **70.20%** | ✅ 连贯 | ✅ |
| W4A16 (AWQ) | INT4 权重 + FP16 激活 | 5.7 GB | **826 s**（GPU）/ >2770 s（CPU，OOM） | **109.5 tok/s** ⚡ | **3.0×** | **67.70%** | ⚠️ 重复循环 | ✅ |
| INT8 SmoothQuant | INT8 权重+激活（平滑） | 8.7 GB | 5 s（GPU） | — | — | — | ❌ 不支持（mode 14） |

基线口径：transformers BF16 原生 generate（batch=1，128 new tokens，temp 0.7），
三轮波动 ±0.5%。基线自身也贴显存带宽极限（504GB/s ÷ 14.9GB ≈ 34 tok/s 理论 vs 36.5 实测），
证明速度瓶颈是权重体积（带宽需求），**减体积 = 提速度**的量化逻辑链被两层实测同时验证。

MMLU 口径：ModelOpt 量化产物分层抽样 2000 题（seed=42，57 学科全覆盖），
0-shot + 贪心生成选项字母 + 首字母提取；三模型同题同 prompt 同打分。
无效提取（未给出 A-D）计为错误。
**全量复测（2026-12-27 晚，14042 题）**：FP8 69.42% / INT8-WO 70.36% / W4A16 67.65%——排序与抽样完全一致，抽样方法可信（详见 phase_c.md 第 5 节）。

速度均为单流冒烟口径（batch=1，128-64 tokens，temp 0.7）；FP8 两次测量（63.8 / 59.4）验证了复现性。
严谨多并发压测见 Phase C（待补）。

## 1.5 MMLU 任务能力保持率（量化损伤的任务维度量化）

| 档位 | MMLU 准确率 | vs FP8 | 无效提取 |
|---|---|---|---|
| FP8 | 68.40% | 基线 | 7 |
| INT8-WO | **70.20%** | +1.8pp | 0 |
| W4A16 | 67.70% | -0.7pp | 10 |

**发现**：三档 MMLU 全部落在 67.7-70.2% 窄区间——**量化对任务能力（知识+推理）
的影响远小于对生成质量的影响**。W4A16 相对 FP8：速度 +72%，MMLU 仅 -0.7pp，
但长输出出现重复循环——INT4 的损伤集中在"长程生成稳定性"，而非"知识推理能力"。
对以单轮问答/短生成为主的场景，W4A16 是性价比最高的选择；对长文创作场景，
INT8-WO 或 FP8 更稳。

评测方法：ModelOpt 量化产物，分层抽样 2000 题（seed=42，57 学科按比例），
0-shot + 贪心解码（temperature=0）+ 首字母提取，无效提取计错。

## 2. 三个核心发现

### 2.1 BF16 7B 无法在 16GB 消费卡运行 → 量化是前提而非优化

权重 14.9GB 加载后剩余显存不足以容纳任何 KV cache（六次配置实验的证据链，
显存快照与 KV 预算公式见下文）。FP8 量化后剩余 ~8GB，问题消失。

### 2.2 速度排序符合显存带宽模型，但 INT4 有反量化税

解码阶段带宽受限，理论上限 ≈ 显存带宽 ÷ 权重体积：

| 档位 | 理论上限 | 实测 | 效率 |
|---|---|---|---|
| FP8（8.2GB） | ≈61 tok/s | 63.8 | ~100% |
| W4A16（3.5GB 权重） | ≈144 tok/s | 109.5 | ~76%（INT4 反量化开销） |

INT8-WO（71.0）超过 FP8（63.8） despite 体积相近：W8A16 反量化内核路径效率更高。

### 2.3 校准成本的量级差异是真实部署决策变量

| 配置 | 校准耗时（GPU） | 说明 |
|---|---|---|
| FP8 | **4.8s**（GPU）/ 223s（CPU，46× 差距） | 单轮统计，最便宜 |
| INT8 SmoothQuant | 5s | 无搜索迭代，但格式不被 TRT-LLM torch 后端支持 |
| W4A16 AWQ | 826s（GPU）/ >2770s（CPU，OOM） | 迭代搜索缩放系数，精度换算力 |

## 3. 质量定性对照（真实输出样本）

Prompt：「用一句话介绍你自己。」

**FP8 / INT8 weight-only（质量无损档）**：
> 我是一名来自阿里云的超大规模语言模型，我叫通义千问。我可以回答各种问题、创作文字，还能表达观点……
> （完整流畅，无退化）

**W4A16 AWQ（质量退化档）**：
> 你是一个热情、乐观、充满好奇心的人。（注：根据实际情况……）热情、乐观、充满好奇心的人。
> （简洁明了，突出了个人的特点和个性。）热情、乐观、充满好奇心的人。……
> （首句连贯，随后陷入重复句式循环——INT4 量化的典型退化症状）

## 4. 精度定量评测：PPL 的方法学发现与已知限制
> **裁决更新（2026-12-27 晚）**：vLLM prompt_logprobs 独立通道裁决完成——
> TRT-LLM 打分路径系统性失真（同权重同文本同公式：340.7 vs 10.21，33×），
> 生成连贯性与量级合理性双证定罪。**真实 FP8 PPL = 10.21**（vs BF16 参照
> +37%，正常量化损伤区间）。本节以下保留原始诊断过程存档，结论以
> [issues.md](../docs/issues.md) 第 7 条为准。


原计划以 Wikitext-2 PPL 量化各档精度损失。四轮实验的完整发现：

**有效数据**：
- BF16 参照 PPL = **7.459**（transformers 原生加载原版权重，无格式错配，
  两次独立运行一致；7B 模型 Wikitext-2 典型区间 7-12 ✓）
- 三档量化引擎口径 PPL：**FP8 340.7 / INT8-WO 379.8 / W4A16 411.8**
  （同引擎同数据同打分，排序与量化强度严格单调 → **相对对比有效**）

**未解异常**：三档量化模型相对 BF16 参照退化 +4500~5400%（45-55 倍），
远超正常量化损失（PPL 典型 +5~30%）。两个候选解释（未裁决）：
1. 量化对分布外文本（instruct 模型 × 百科续写任务）的不成比例损伤——
   与 MMLU 任务正常（68-70%）自洽：知识推理在，语言建模分布坏
2. TRT-LLM 引擎 prompt_logprobs 打分路径的系统性数值/对齐问题
   （流畅短文本 NLL 2.0 正常 vs 长文本多窗口异常的矛盾未解）

**诊断过程存档**（均已入库可重跑）：`scripts/vllm_ppl_eval.py`（vLLM 独立测量通道）、
`scripts/ppl_mech_trt.py` / `scripts/ppl_mech_vllm.py`（逐位置 logprob 机理诊断，
见 `~/trt-project/` 工作副本）。
**精度维度结论以 MMLU 为准**（68.40 / 70.20 / 67.70%）。

## 5. 兼容性矩阵（实测，含双框架对比）

| 量化格式 | ModelOpt 量化 | TRT-LLM 1.3.0 torch 后端 | vLLM 0.36.0（ModelOpt loader） | FP8 档速度对比 |
|---|---|---|---|---|
| FP8 | ✅ | ✅ 63.8/59.4 tok/s + MMLU 68.4% | ✅ | TRT-LLM 63.8 vs **vLLM 70.1**（vLLM 快 ~10%） |
| INT8 weight-only | ✅ | ✅ 71.0 tok/s + MMLU 70.2% | ❌ config 不识别 | — |
| W4A16 AWQ | ✅ | ✅ 109.5 tok/s（冒烟） | ❌ 白名单外 | — |
| INT8 SmoothQuant | ✅ | ❌ `unsupported quant mode: [14]` | ❌ 白名单外 | — |

**三个发现**：

1. **只有 FP8 是双框架通吃**：INT8-WO/W4A16 仅 TRT-LLM 可加载，INT8-SQ 双杀
2. **vLLM 0.36 的 ModelOpt loader 支持面窄**：仅 FP8 系 + NVFP4 系（新格式），
   INT8/AWQ 传统 flavor 不在列；且白名单里的 `INT8_PB_WO` 与 ModelOpt
   `INT8_WEIGHT_ONLY` 导出**命名相似但格式不对应**——加载被拒
3. **"TRT-LLM 一定更快"不成立**：FP8 档 vLLM 70.1 vs TRT-LLM 63.8（冒烟口径），
   vLLM 反而快 ~10%；框架选型必须实测自己的模型与硬件组合

**经验**：能量化 ≠ 能部署 ≠ 能被目标 runtime 加载。量化格式的选型必须查
目标 runtime 的兼容列表并实测——三次加载拒绝（SQ/TRT-LLM、SQ/vLLM、WO/vLLM）
全部在部署阶段而非量化阶段才暴露。

## 6. 复现

```bash
# FP8 量化（CPU 校准，~5 分钟；GPU 校准 4.8s 版见 quantize_int8wo 同目录 b9_gpu_calibrate_fp8.py）
python scripts/quantize_fp8.py
# INT8-WO 量化（GPU 校准秒级；产物 8.7GB / W8A16，2026-12-27 复现一致）
python scripts/quantize_int8wo.py
# W4A16 AWQ 量化（GPU 搜索；产物 5.7GB 一致；耗时 100s vs 记录 826s，差异见脚本头注）
python scripts/quantize_awq.py
# INT8-SQ 量化 + 加载验证（预期 TRT-LLM 拒绝：unsupported quant mode [14]，2026-12-27 复现一致）
python scripts/quantize_sq.py
# BF16 基线测速（transformers，复现 36.5 锚点；2026-12-27 复现 34.3–36.7，贴带宽）
python scripts/baseline_bf16.py
# 冒烟测试（FP8 / W4A16 / INT8-WO 同理，替换模型路径）
python scripts/smoke_test_fp8.py
# 终端交互
python scripts/chat.py
```

校准文本：24 条合成中英文短句（见 quantize_fp8.py 内 CALIB_TEXTS，
三个量化脚本共用同一份——单变量原则）。
KV cache 配置、显存预算的完整讨论见 REPRO.md 与 docs/issues.md 第 1 条。
