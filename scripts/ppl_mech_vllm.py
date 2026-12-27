#!/usr/bin/env python
# PPL 失真机制定位（vLLM 参照侧）：chunk0 逐位置真值 logprobs
import os, math, json

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
OUT = "/home/oliver/trt-project/ppl_mech_vllm.json"
MODEL = "/home/oliver/models/qwen2.5-7b-instruct-fp8"
CHUNK = 512

def get_chunks(tokenizer):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = tokenizer.encode(text)
    return [tokenizer.decode(ids[i:i+CHUNK]) for i in range(0, len(ids) - CHUNK + 1, CHUNK)]

def extract_pairs(entry):
    if entry is None:
        return []
    out = []
    if isinstance(entry, dict):
        for tid, obj in entry.items():
            lp = obj if isinstance(obj, (int, float)) else getattr(obj, "logprob", None)
            if lp is not None:
                out.append((tid, float(lp)))
    return out

def main():
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    chunks = get_chunks(tok)

    llm = LLM(model=MODEL, gpu_memory_utilization=0.85,
              max_model_len=640, max_num_seqs=8)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
    o = llm.generate([chunks[0]], sp)[0]
    pl = getattr(o, "prompt_logprobs", None)
    if pl is None and hasattr(o, "outputs"):
        pl = o.outputs[0].prompt_logprobs
    pairs = []
    for entry in (pl or [])[1:]:
        pairs.extend(extract_pairs(entry))
    nll = -sum(lp for _, lp in pairs) / max(len(pairs), 1)
    print(f"[vLLM] chunk0: NLL={nll:.3f} PPL={math.exp(nll):.2f} 位置数={len(pairs)}", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"pairs": pairs[:511], "nll": round(nll, 4)}, f, ensure_ascii=False)
    print("已存档", flush=True)

if __name__ == "__main__":
    main()
