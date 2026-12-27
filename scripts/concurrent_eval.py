#!/usr/bin/env python3
# 并发评测 v2：INT8-WO 与 W4A16 两档，并发 8，500 请求
# 逐模型增量存档（中断重跑跳过已完成模型）
import json, time, threading, traceback
from concurrent.futures import ThreadPoolExecutor
from tensorrt_llm.llmapi import LLM, SamplingParams, KvCacheConfig

DATASET = "/home/oliver/trt-project/bench_dataset.json"
OUT = "/home/oliver/trt-project/concurrent_results.json"
CONC = 8

MODELS = {
    "INT8-WO": ("/home/oliver/models/qwen2.5-7b-instruct-int8-wo", 0.65),
    "W4A16-AWQ": ("/home/oliver/models/qwen2.5-7b-instruct-awq-gpu", 0.6),
}

def load_requests():
    reqs = []
    with open(DATASET, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                reqs.append(d["input_ids"])
    return reqs[:500]

def save(results):
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

def main():
    requests = load_requests()
    print(f"数据集: {len(requests)} 请求", flush=True)

    import os
    results = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            results = json.load(f)
        print(f"[续跑] 已有结果，跳过: {list(results.keys())}", flush=True)

    import gc
    for name, (path, frac) in MODELS.items():
        if results.get(name):
            print(f"[跳过] {name} 已有结果", flush=True)
            continue
        print(f"\n===== {name} =====", flush=True)
        try:
            llm = LLM(model=path,
                      max_seq_len=768, max_input_len=768,
                      max_batch_size=64, max_num_tokens=1024,
                      kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=frac))
        except Exception:
            print(f"[{name}] 加载失败：", flush=True)
            traceback.print_exc()
            results[name] = None
            save(results)
            continue

        sp = SamplingParams(max_tokens=128, temperature=0.7)
        latencies, out_tokens = [], [0]
        lock = threading.Lock()

        def one(req):
            t = time.time()
            try:
                outs = llm.generate([req], sp)
                dt = time.time() - t
                with lock:
                    latencies.append(dt)
                    o = outs[0] if isinstance(outs, list) else outs
                    try:
                        out_tokens[0] += len(o.token_ids)
                    except Exception:
                        out_tokens[0] += 128
            except Exception:
                with lock:
                    latencies.append(-1)

        t_all = time.time()
        with ThreadPoolExecutor(max_workers=CONC) as ex:
            list(ex.map(one, requests))
        total = time.time() - t_all

        lat = sorted(x for x in latencies if x >= 0)
        n = len(lat)
        if n == 0:
            print(f"[{name}] 全部失败", flush=True)
            results[name] = None
            save(results)
            continue
        res = {
            "concurrency": CONC,
            "requests": n,
            "total_time_s": round(total, 1),
            "throughput_tok_s": round(out_tokens[0] / total, 1),
            "req_per_s": round(n / total, 2),
            "latency_p50_ms": round(lat[n//2]*1000),
            "latency_p90_ms": round(lat[int(n*0.9)]*1000),
            "latency_p99_ms": round(lat[int(n*0.99)]*1000),
        }
        print(f"[结果] {name} 并发{CONC}: {res}", flush=True)
        results[name] = res
        save(results)

        del llm
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    print("\n===== 汇总 =====", flush=True)
    for name, mres in results.items():
        print(f"  {name}: {mres}", flush=True)
    print("=== ALL DONE ===", flush=True)

if __name__ == "__main__":
    main()
