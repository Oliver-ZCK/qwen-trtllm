# Phase A 数据：FP8 基线建立

日期：2026-12-26 | 硬件：RTX 4070 Ti Super 16GB（WSL2） | 模型：Qwen2.5-7B-Instruct

## 1. BF16 不可运行的证据链（六次实验）

KV 池预算公式：`free_gpu_memory_fraction × 总显存 − 已占用显存`
单序列 KV 需求：`2 × 层数(28) × KV头(4) × 头维(128) × 2B × max_seq_len ≈ 57KB/token`

| # | 配置 | 已占用（权重加载后） | 单序列 KV 需求 | 池预算 | 结果 |
|---|---|---|---|---|---|
| v1 | 默认（32K 上下文） | 15683 MiB | 1.87 GB | 默认 | ❌ Impossible to fit |
| v2 | + `__main__` 保护 | — | — | — | 过进程孵化关，暴露 v1 同错 |
| v3 | KV 5% + max_num_tokens 2048 | 15683 MiB | 1.87 GB | ~75 MB | ❌ |
| v4 | max_seq_len 4096 + KV 5/4/3% | 15390 MiB | 234 MB | 30-50 MB | ❌ 三档全败 |
| v5 | KV 50/40/35% + 显存快照 | 15683 MiB | 1.87 GB | 负数 | ❌ 证实公式语义 |
| v6 | KV 95% + seq 1536 | 15645 MiB | 87 MB | 负数 | ❌ 终审：BF16 不可行 |

显存快照（v5）：加载前 621 MiB → 权重加载后 15683 MiB（剩余 693 MiB）。
每次失败的 worker 泄漏 ~85 MiB（连续尝试会互相污染，需新进程）。

## 2. FP8 量化流水线

| 步骤 | 耗时 | 说明 |
|---|---|---|
| 权重加载（CPU） | 5-6 s | 避开 GPU 显存墙 |
| 校准（24 条合成中英文样本，逐条前向） | 223-245 s | ModelOpt PTQ，统计激活分布 |
| FP8 转换 | 含在上项 | `mtq.FP8_DEFAULT_CFG` |
| 导出（`export_hf_checkpoint`） | ~60 s | HF 格式 + `hf_quant_config.json` |
| **产物** | **8.2 GB** | 原 BF16 14.9GB，−45% |

## 3. 首次推理（冒烟首测）

| 指标 | 值 |
|---|---|
| 模型加载 | 14-21 s（含 KV 池预分配） |
| 显存（加载后） | 15390-15397 MiB / 16376 MiB（权重+KV 池 85% 预留） |
| 生成 | 19 tokens / 0.30s = **63.8 tok/s**（batch=1, max_tokens=64, temp=0.7） |
| 输出质量 | 连贯中文，正确自述身份 |

速度分析：解码阶段受显存带宽约束，理论上限 ≈ 504 GB/s ÷ 8.2 GB ≈ 61 tok/s，
实测 63.8 已达带宽极限（首 token 前的 prefill 未计入分母），说明服务栈运行高效。

## 4. 配置备忘（可复现参数）

```python
LLM(
    model="<fp8 模型目录>",
    max_seq_len=8192, max_input_len=6144,
    max_batch_size=1, max_num_tokens=6144,
    kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.85),
)
```

## 5. 待办

- [ ] trtllm-bench 严谨压测（多 prompt、预热、多轮统计）
- [ ] W4A16 (AWQ) / INT8 (SmoothQuant) 阶梯
- [ ] PPL 精度评测（trtllm-eval，Wikitext-2）
- [ ] torch transformers 基线（BF16 短 prompt 是否可行待验证）
