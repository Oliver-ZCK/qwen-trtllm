#!/usr/bin/env python
# vLLM FP8 并发对照：max_num_seqs=8（引擎内并发上限，等价 c8 口径）
# 与 TRT-LLM 三档对照（concurrent_eval.py）同数据集、同采样参数
# （max_tokens=128, temperature=0.7）——聚合吞吐口径一致可比
import json, time, statistics

DATASET = "/home/oliver/trt-project/bench_dataset.json"
OUT = "/home/oliver/trt-project/vllm_fp8_c8_results.json"
MODEL = "/home/oliver/models/qwen2.5-7b-instruct-fp8"
MAX_SEQS = 8

def load_requests():
    reqs = []
    with open(DATASET, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                reqs.append(d["input_ids"])
    return reqs[:500]

def main():
    from vllm import LLM, SamplingParams
    requests = load_requests()
    print(f"数据集: {len(requests)} 请求", flush=True)

    t0 = time.time()
    llm = LLM(model=MODEL, max_num_seqs=MAX_SEQS,
              gpu_memory_utilization=0.85)
    print(f"[vLLM] 加载 {time.time()-t0:.0f}s", flush=True)

    prompts = [{"prompt_token_ids": ids} for ids in requests]
    sp = SamplingParams(max_tokens=128, temperature=0.7)

    t1 = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t1

    total_out = 0
    lats = []
    for o in outs:
        try:
            total_out += len(o.outputs[0].token_ids)
        except Exception:
            pass
        try:
            m = o.metrics
            lats.append((m.finished_time - m.arrival_time) * 1000)
        except Exception:
            pass

    res = {"framework": "vLLM 0.36", "model": "FP8", "concurrency": MAX_SEQS,
           "requests": len(requests), "total_time_s": round(dt, 1),
           "throughput_tok_s": round(total_out / dt, 1) if dt else None,
           "req_per_s": round(len(requests) / dt, 2) if dt else None}
    if len(lats) == len(requests):
        lats.sort()
        res["latency_p50_ms"] = int(statistics.median(lats))
        res["latency_p90_ms"] = int(lats[int(len(lats) * 0.9)])
        res["latency_p99_ms"] = int(lats[int(len(lats) * 0.99)])
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"[结果] vLLM FP8 并发{MAX_SEQS}: {res}", flush=True)
    print("[vLLM] DONE", flush=True)

if __name__ == "__main__":
    main()
