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

### 2.3 trtllm-serve 服务化验证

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

## 4. 已知限制与待办

- TTFT（首 token 延迟）专项：trtllm-bench latency 任务待跑（Phase C 遗留）
- INT8-WO / W4A16 的并发梯度：FP8 曲线已证方法学可行，按需补测
- vLLM 框架对比：FP8 在 vLLM 下可加载（待跑吞吐对照）；INT8-WO/W4A16/SQ
  的 ModelOpt 导出格式 vLLM 0.36 ModelOpt loader 均不识别（兼容性矩阵见 phase_b.md 第 5 节）
- MMLU 全量补测：待 HF 镜像限流重置（当前抽样 2000 题数据已可用）

## 5. 复现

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
```
