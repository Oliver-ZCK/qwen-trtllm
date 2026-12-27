#!/usr/bin/env python
# PPL 失真机制定位（TRT-LLM 侧）：判别"KV 跨请求污染"vs"静态数值/索引 bug"
# 实验矩阵：
#   A1 chunk0 第 1 次（新鲜状态）  A2 chunk0 立即重复
#   A3 连续 20 窗口（NLL vs 请求序号曲线，小尺度复现爬升）
#   A4 chunk0 第 3 次（20 窗口之后——检验使用累积残留）
# 输出：逐位置 (token_id, logprob) + 各步对比指纹
import os, time, math, json, traceback

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
OUT = "/home/oliver/trt-project/ppl_mech_trt.json"
MODEL = "/home/oliver/models/qwen2.5-7b-instruct-fp8"
CHUNK = 512

def get_chunks(tokenizer):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = tokenizer.encode(text)
    return [tokenizer.decode(ids[i:i+CHUNK]) for i in range(0, len(ids) - CHUNK + 1, CHUNK)]

def extract_pairs(entry):
    """prompt_logprobs 条目 → [(token_id, logprob)]（prompt_logprobs=0 时恰 1 个）"""
    if entry is None:
        return []
    out = []
    if isinstance(entry, dict):
        for tid, obj in entry.items():
            lp = obj if isinstance(obj, (int, float)) else getattr(obj, "logprob", None)
            if lp is not None:
                out.append((tid, float(lp)))
    return out

def score_chunk(llm, sp, chunk):
    """generate 单窗口 → 逐位置 (tid, lp) 列表 + NLL"""
    o = llm.generate([chunk], sp)[0]
    pl = getattr(o, "prompt_logprobs", None)
    if pl is None and hasattr(o, "outputs"):
        pl = o.outputs[0].prompt_logprobs
    pairs = []
    for entry in (pl or [])[1:]:
        pairs.extend(extract_pairs(entry))
    nll = -sum(lp for _, lp in pairs) / max(len(pairs), 1)
    return pairs, math.exp(nll), nll

def diff(a, b, tag):
    """逐位置对比两组 logprobs"""
    if len(a) != len(b):
        print(f"    [{tag}] 长度不同: {len(a)} vs {len(b)}", flush=True)
        return
    diffs = [abs(x[1] - y[1]) for x, y in zip(a, b)]
    first_div = next((i for i, d in enumerate(diffs) if d > 0.01), None)
    print(f"    [{tag}] 平均|Δlp|={sum(diffs)/len(diffs):.4f} "
          f"最大|Δlp|={max(diffs):.4f} 首个分歧位置={first_div}", flush=True)

def main():
    from tensorrt_llm.llmapi import LLM, SamplingParams, KvCacheConfig
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    chunks = get_chunks(tok)
    print(f"{len(chunks)} 窗口", flush=True)

    t0 = time.time()
    llm = LLM(model=MODEL, max_seq_len=768, max_input_len=512,
              max_batch_size=1, max_num_tokens=512,
              kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.6))
    print(f"加载 {time.time()-t0:.0f}s", flush=True)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
    res = {}

    # A1 / A2：同窗口连续两次
    p1, ppl1, nll1 = score_chunk(llm, sp, chunks[0])
    print(f"[A1] chunk0 第1次: NLL={nll1:.3f} PPL={ppl1:.2f} 位置数={len(p1)}", flush=True)
    p2, ppl2, nll2 = score_chunk(llm, sp, chunks[0])
    print(f"[A2] chunk0 第2次: NLL={nll2:.3f} PPL={ppl2:.2f}", flush=True)
    diff(p1, p2, "A1 vs A2 重复一致性")

    # A3：连续 20 窗口，看爬升曲线
    curve = []
    for ci in range(20):
        _, pw, nw = score_chunk(llm, sp, chunks[ci])
        curve.append(round(nw, 4))
    print(f"[A3] 20 窗口 NLL 曲线: {['%.2f' % x for x in curve[:10]]} ... "
          f"{['%.2f' % x for x in curve[10:]]}", flush=True)

    # A4：20 窗口之后再测 chunk0（使用累积残留检验）
    p4, ppl4, nll4 = score_chunk(llm, sp, chunks[0])
    print(f"[A4] chunk0 第3次(20窗口后): NLL={nll4:.3f} PPL={ppl4:.2f}", flush=True)
    diff(p1, p4, "A1 vs A4 使用残留")

    res = {"A1_ppl": round(ppl1, 3), "A2_ppl": round(ppl2, 3),
           "A4_ppl": round(ppl4, 3), "curve_nll": curve,
           "A1_pairs": p1[:511], "A2_pairs": p2[:511], "A4_pairs": p4[:511]}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print("已存档", flush=True)

if __name__ == "__main__":
    main()
