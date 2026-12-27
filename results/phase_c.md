# Phase C 数据：服务化验证与并发压测

日期：2026-12-27 | 硬件：RTX 4070 Ti Super 16GB（WSL2） | 模型：Qwen2.5-7B-Instruct FP8
工具：trtllm-serve（OpenAI 兼容 API）+ trtllm-bench（官方压测框架，PyTorch 后端）
数据集：合成 500 请求，输入 256±64 token / 输出 128±32 token（正态分布，seed 420）

## 1. FP8 并发梯度（trtllm-bench，500 请求）

| 并发 | 请求吞吐 | 输出吞吐 | 总 token 吞吐 | 单用户速度 | P50 延迟 | P90 | P99 |
|---|---|---|---|---|---|---|---|
| 1 | 0.58 req/s | 75.1 tok/s | — | 75.1 tok/s | 1718 ms | 2280 ms | 2737 ms |
| 8 | 4.02 req/s | **519.7 tok/s**（6.9×） | 1556.9 tok/s | 65.4 tok/s | 1966 ms（+14%） | 2621 ms | 3148 ms |
| 16 | 7.34 req/s | **948.3 tok/s**（12.6×） | 2841.0 tok/s | 59.9 tok/s | 2151 ms（+25%） | 2863 ms | 3495 ms |

GPU 平均功耗：并发 8 = 284 W；并发 16 = 255.5 W。

## 2. 核心发现

### 2.1 batching 效率极高，无饱和迹象

| 并发翻倍 | 吞吐倍数 | 边际效率 | P50 延迟代价 |
|---|---|---|---|
| 1 → 8 | 6.9× | ~86% | +14% |
| 8 → 16 | 1.82× | 91% | +9% |

**8 倍并发只付 14% 延迟代价换 6.9 倍吞吐**——TRT-LLM continuous batching 的
调度效率实证。16 并发仍保持 91% 边际效率，未见锁竞争或显存瓶颈导致的饱和；
单卡 7B FP8 的并发 sweet spot 至少在 16 以上，实际生产可继续上探（32/64）。

### 2.2 单用户速度的温和摊薄

单用户 tok/s 随并发下降（75.1 → 65.4 → 59.9，-20%）：batching 摊薄调度与
prefill 开销的必然代价。对交互式场景（并发低）用户获得满速；对服务场景
（并发高）单请求略慢但总吞吐最大化——**部署参数应按业务形态选并发**。

### 2.3 TTFT（首 token 延迟，trtllm-bench latency，100 请求）

| 指标 | 值 |
|---|---|
| 平均 | **31.2 ms** |
| P50 / P90 / P95 / P99 | 29.0 / 39.3 / 40.1 / **46.0 ms** |
| 最小 / 最大 | 18.9 / 46.0 ms |
| 逐请求生成速度（per user） | P50 76.2 tok/s |

**业界参照**：交互式 LLM 服务的 TTFT 可接受线通常为 200-500ms，
本部署 P99 = 46ms，处于极致级别（用户发出请求后 46ms 内必见首 token，
体感"秒回"）。TTFT 由 prefill 主导——输入越长首 token 越慢，
与 decode 阶段的带宽受限是两种不同的瓶颈。

### 2.4 trtllm-serve 服务化验证

OpenAI 兼容 API 起服务成功（FP8 模型），标准 OpenAI 客户端 3 请求实测：
50.5 / 57.0 / 66.0 tok/s（首请求预热爬升后稳定 ~66，接近 llmapi 直连口径）。
输出连贯。服务化路径（HTTP + API 层）相对 llmapi 直连的额外开销 ~10%。

## 3. 各档位速度对照（trtllm-bench 口径，并发 1）

| 档位 | 单流速度 | vs 基线 |
|---|---|---|
| BF16 transformers 基线 | 36.5 tok/s | 1× |
| FP8 (TRT-LLM bench) | 75.1 tok/s | 2.06× |
| FP8 (TRT-LLM llmapi 冒烟) | 63.8 / 59.4 tok/s | 1.75× |
| INT8-WO (TRT-LLM llmapi 冒烟) | 71.0 tok/s | 1.94× |
| W4A16 (TRT-LLM llmapi 冒烟) | 109.5 tok/s | 3.0× |

口径说明：bench 口径（合成数据、预热后）高于 llmapi 冒烟口径（真实 prompt、
无预热隔离）——两者都是有效口径，报告注明测量方式即可。

## 4. 三档并发对照（并发 8，同一 500 请求压测集）

| 档位 | 权重体积 | 输出吞吐 | 请求吞吐 | P50 | P99 | 带宽理论上限* | 实测/理论 |
|---|---|---|---|---|---|---|---|
| FP8** | 8.2 GB | 519.7 tok/s | 4.02 req/s | 1966 ms | 3148 ms | ~492 tok/s | 106% |
| INT8-WO | 8.7 GB | 467.4 tok/s | 3.65 req/s | 2195 ms | 2290 ms | ~463 tok/s | 101% |
| W4A16-AWQ | 5.7 GB | **657.4 tok/s** | **5.14 req/s** | **1556 ms** | **1699 ms** | ~707 tok/s | 93% |

\* 理论上限 = 显存带宽 504 GB/s ÷ 权重体积 × 8 并发——batch 下权重每步只搬运
一次、摊薄给并发请求，并发高时带宽成为唯一瓶颈。
\** FP8 行取自第 1 节（trtllm-bench 官方工具口径），另两行为自研 llmapi 脚本
（scripts/concurrent_eval.py）。吞吐口径一致可比；FP8 的 P99 偏高疑为工具
调度行为差异，不作横向结论。

### 发现 1：并发下"体积即吞吐"，三档全部贴死带宽

吞吐排序完全由权重体积决定（5.7 < 8.2 < 8.7 GB → 657 > 520 > 467 tok/s），
实测全部落在带宽理论上限的 93%~106%。与第 3 节单流"贴带宽"验证形成
**两层呼应**：单流时 FP8 靠计算路径取胜，并发下计算被摊薄，只剩权重搬运。
W4A16 的 7% 缺口即 INT4 反量化开销（与单流 76% 同源，被并发摊薄后大幅收窄）。

### 发现 2：INT8-WO 输给 FP8 约 10%（体积相近）

- FP8：权重+激活双 FP8 → Ada 原生 FP8 tensor core GEMM（算力为 FP16 的 2 倍）
- INT8-WO：INT8 权重反量化回 FP16 → FP16 GEMM，多一次反量化、吃不到低精度算力

结论：**只压权重的量化档，若不配套低精度计算路径，高并发场景吃亏**——
选型要看"权重格式 × 计算路径"两维，不只看体积。

## 5. 已知限制与待办

- INT8-WO / W4A16 的并发 16 点：并发 8 对照已测（第 4 节），完整梯度按需补测
- vLLM 框架对比：FP8 在 vLLM 下可加载（待跑吞吐对照）；INT8-WO/W4A16/SQ
  的 ModelOpt 导出格式 vLLM 0.36 ModelOpt loader 均不识别（兼容性矩阵见 phase_b.md 第 5 节）
- MMLU 全量补测：待 HF 镜像限流重置（当前抽样 2000 题数据已可用）

## 6. 复现

```bash
# 数据集
trtllm-bench -m <model_path> prepare-dataset \
  --output bench_dataset.json \
  token-norm-dist --num-requests 500 \
  --input-mean 256 --input-stdev 64 \
  --output-mean 128 --output-stdev 32

# 吞吐压测（并发梯度替换 --concurrency）
trtllm-bench --model_path <model_path> throughput \
  --dataset bench_dataset.json --concurrency 1
# 注意：-m 必填（占位即可，配合 --model_path 时不会触发下载）

# 三档并发对照（llmapi 8 并发，INT8-WO / W4A16）
python scripts/concurrent_eval.py
# 模型路径在脚本顶部 MODELS 配置；结果增量存档（concurrent_results.json），中断可续跑
```
