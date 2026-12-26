#!/usr/bin/env python
# A3: FP8 量化模型冒烟测试（权重 7.1GB，16GB 卡空间宽裕版配置）
import time, traceback, subprocess

def gpu_mem_report(tag):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        print(f"[A3] 显存[{tag}]: {r.stdout.strip()}", flush=True)
    except Exception as e:
        print(f"[A3] 查询失败: {e}", flush=True)

def main():
    MODEL = "/home/oliver/models/qwen2.5-7b-instruct-fp8"

    print("[A3] 导入 ...", flush=True)
    from tensorrt_llm.llmapi import LLM, SamplingParams, KvCacheConfig

    kw = dict(
        max_seq_len=8192,
        max_input_len=6144,
        max_batch_size=1,
        max_num_tokens=6144,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.85),
    )

    gpu_mem_report("加载前")
    print("[A3] 加载 FP8 模型 ...", flush=True)
    t0 = time.time()
    llm = LLM(model=MODEL, **kw)
    print(f"[A3] 加载成功，耗时 {time.time()-t0:.1f}s", flush=True)
    gpu_mem_report("加载后")

    prompt = "用一句话介绍你自己。"
    print("[A3] 生成中 ...", flush=True)
    t1 = time.time()
    outs = llm.generate([prompt], SamplingParams(max_tokens=128, temperature=0.7))
    dt = time.time() - t1
    o = outs[0]
    text = getattr(o, "text", None) or (o.outputs[0].text if hasattr(o, "outputs") else str(o))
    print("[A3] ===== 模型输出 =====", flush=True)
    print(text, flush=True)
    print("[A3] ====================", flush=True)
    try:
        n = len(o.outputs[0].token_ids) if hasattr(o, "outputs") else -1
        if n > 0:
            print(f"[A3] 速度: {n} tokens / {dt:.2f}s = {n/dt:.1f} tok/s", flush=True)
    except Exception:
        pass

    gpu_mem_report("推理后")
    print("[A3] ALL DONE", flush=True)

if __name__ == "__main__":
    main()
