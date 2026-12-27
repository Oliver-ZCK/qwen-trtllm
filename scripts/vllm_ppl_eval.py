#!/usr/bin/env python
# PPL vLLM 独立测量通道：裁决 TRT-LLM 引擎 PPL 异常（量化档 vs BF16 +4500%）
# 口径与 ppl_eval_v2.py 逐字对齐：wikitext-2 test / CHUNK=512 / prompt_logprobs
# 累计 NLL / 跳过每窗口首 token。vLLM 只能加载 FP8（白名单），故测 FP8 + BF16 两点。
import os, time, math, json, traceback

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
OUT = "/home/oliver/trt-project/ppl_results_vllm.json"

# BF16 压箱底：显存最紧（14.9GB/16GB），失败不影响量化档结论
MODELS = [
    ("FP8",  "/home/oliver/models/qwen2.5-7b-instruct-fp8",
     dict(gpu_memory_utilization=0.85, max_model_len=640, max_num_seqs=8)),
    ("BF16", "/home/oliver/models/qwen2.5-7b-instruct",
     dict(gpu_memory_utilization=0.97, max_model_len=640, max_num_seqs=4,
          enforce_eager=True)),
]
CHUNK = 512  # 与 ppl_eval_v2.py 一致

def get_chunks(tokenizer):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = tokenizer.encode(text)
    chunks = [tokenizer.decode(ids[i:i+CHUNK]) for i in range(0, len(ids) - CHUNK + 1, CHUNK)]
    return chunks

def extract_lp(entry):
    """prompt_logprobs 条目兼容解析：{tid: Logprob} 字典 / 浮点 / None"""
    if entry is None:
        return None
    if isinstance(entry, dict):
        vals = []
        for obj in entry.values():
            if isinstance(obj, (int, float)):
                vals.append(obj)
            else:
                lp = getattr(obj, "logprob", None)
                if lp is not None:
                    vals.append(lp)
        return vals[0] if len(vals) == 1 else (sum(vals) if vals else None)
    if isinstance(entry, (int, float)):
        return entry
    return getattr(entry, "logprob", None)

def save(results):
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

def main():
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS[0][1])
    chunks = get_chunks(tok)
    print(f"wikitext-2 test → {len(chunks)} 个 {CHUNK}-token 窗口", flush=True)

    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
    results = {}
    for name, path, kw in MODELS:
        print(f"\n=== [vLLM-PPL] {name} ===", flush=True)
        try:
            t0 = time.time()
            llm = LLM(model=path, **kw)
            print(f"[vLLM-PPL] {name} 加载 {time.time()-t0:.0f}s", flush=True)

            t1 = time.time()
            outs = llm.generate(chunks, sp)
            nll_sum, n_tok = 0.0, 0
            for o in outs:
                pl = getattr(o, "prompt_logprobs", None)
                if pl is None and hasattr(o, "outputs"):
                    pl = o.outputs[0].prompt_logprobs
                for entry in (pl or [])[1:]:
                    lp = extract_lp(entry)
                    if lp is not None:
                        nll_sum += -lp
                        n_tok += 1
            dt = time.time() - t1
            ppl = math.exp(nll_sum / max(n_tok, 1))
            results[name] = {"ppl": round(ppl, 3), "tokens": n_tok,
                             "windows": len(chunks), "gen_time_s": round(dt, 1)}
            print(f"[vLLM-PPL] {name}: PPL = {ppl:.3f}"
                  f"（计分 token {n_tok}，耗时 {dt:.0f}s）", flush=True)
            del llm
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            print(f"[vLLM-PPL] {name} 失败：", flush=True)
            traceback.print_exc()
            results[name] = None
        save(results)

    print("\n[vLLM-PPL] ===== 裁决对照 =====", flush=True)
    print("transformers BF16 参照: 7.459 | TRT-LLM 引擎: FP8 340.7", flush=True)
    for n, r in results.items():
        print(f"  vLLM {n:5s}: {r['ppl'] if r else '失败'}", flush=True)
    print("[vLLM-PPL] ALL DONE", flush=True)

if __name__ == "__main__":
    main()
