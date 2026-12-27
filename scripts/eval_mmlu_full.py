#!/usr/bin/env python
# MMLU 全量评测（全量不抽样，三模型同题对比）—— eval_mmlu.py 的全量变体
# 差异：N_SAMPLE 不设上限 + 逐模型增量存档（中断不丢已完成模型）
# 打分口径：0-shot + 贪心生成选项字母（与标准 loglikelihood 口径有差异，仅用于同体系相对对比）
import glob, time, json, os, random, re, traceback

DATA_GLOB = "/home/oliver/data/mmlu-probe/*/test-*.parquet"
N_SAMPLE = 999999
SEED = 42
OUT = "/home/oliver/trt-project/mmlu_results_full.json"

MODELS = {
    "FP8":       "/home/oliver/models/qwen2.5-7b-instruct-fp8",
    "INT8-WO":   "/home/oliver/models/qwen2.5-7b-instruct-int8-wo",
    "W4A16-AWQ": "/home/oliver/models/qwen2.5-7b-instruct-awq-gpu",
}
FRAC = {"FP8": 0.6, "INT8-WO": 0.65, "W4A16-AWQ": 0.6}

def build_prompt(q, choices):
    s = f"Question: {q}\n"
    for i, c in enumerate(choices):
        s += f"{'ABCD'[i]}. {c}\n"
    s += "Answer with only the letter of the correct option (A, B, C, or D)."
    return s

def extract_letter(text):
    m = re.search(r"\b([ABCD])\b", text[:40])
    return m.group(1) if m else None

def save(results):
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

def main():
    import pandas as pd
    print("[MMLU] 1/4 收集题目 ...", flush=True)
    files = sorted(glob.glob(DATA_GLOB))
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    print(f"[MMLU] 全量 {len(df)} 题，{df['subject'].nunique()} 个学科", flush=True)
    df = df.sample(n=min(N_SAMPLE, len(df)), random_state=SEED).reset_index(drop=True)
    prompts = [build_prompt(q, c) for q, c in zip(df["question"], df["choices"])]
    golds = ["ABCD"[a] for a in df["answer"]]
    print(f"[MMLU] 本次评测 {len(df)} 题（seed={SEED}）", flush=True)

    from tensorrt_llm.llmapi import LLM, SamplingParams, KvCacheConfig
    from transformers import AutoTokenizer
    ref_tok = AutoTokenizer.from_pretrained(MODELS["FP8"])

    results = {}
    for name, path in MODELS.items():
        print(f"\n=== [MMLU] {name} ===", flush=True)
        try:
            t0 = time.time()
            llm = LLM(model=path,
                      max_seq_len=1024, max_input_len=1024,
                      max_batch_size=1, max_num_tokens=1024,
                      kv_cache_config=KvCacheConfig(
                          free_gpu_memory_fraction=FRAC[name]))
            print(f"[MMLU] {name} 加载 {time.time()-t0:.0f}s", flush=True)

            # 防御性过滤：单条超长 prompt 会拖垮整批（实测 974 > 768 的教训）
            keep = [i for i, p in enumerate(prompts)
                    if len(ref_tok.encode(p)) <= 1000]
            skipped = len(prompts) - len(keep)
            if skipped:
                print(f"[MMLU] 剔除超长 prompt {skipped} 条（上限 1000 token）", flush=True)
            prompts_run = [prompts[i] for i in keep]
            golds_run = [golds[i] for i in keep]
            subjects_run = [df.iloc[i]["subject"] for i in keep]

            t1 = time.time()
            outs = llm.generate(prompts_run, SamplingParams(
                max_tokens=8, temperature=0.0))
            dt = time.time() - t1

            correct, invalid = 0, 0
            per_subj = {}
            for i, o in enumerate(outs):
                text = getattr(o, "text", None) or (
                    o.outputs[0].text if hasattr(o, "outputs") else "")
                pred = extract_letter(text)
                subj = subjects_run[i]
                d = per_subj.setdefault(subj, [0, 0])
                d[1] += 1
                if pred is None:
                    invalid += 1
                elif pred == golds_run[i]:
                    correct += 1
                    d[0] += 1
            acc = correct / len(outs) * 100
            results[name] = {"accuracy": round(acc, 2), "invalid": invalid,
                             "gen_time_s": round(dt, 1)}
            print(f"[MMLU] {name}: 准确率 {acc:.2f}%（无效提取 {invalid}，"
                  f"生成耗时 {dt:.0f}s）", flush=True)
            for s, (c, t) in sorted(per_subj.items(), key=lambda x: -x[1][1])[:5]:
                print(f"    {s}: {c}/{t}", flush=True)

            del llm
            import gc, torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            print(f"[MMLU] {name} 失败：", flush=True)
            traceback.print_exc()
            results[name] = None
        save(results)
        print(f"[MMLU] {name} 已增量存档", flush=True)

    print("\n[MMLU] ===== 汇总（同题同 prompt 同打分口径） =====", flush=True)
    for name, r in results.items():
        print(f"  {name:12s} 准确率 = {r['accuracy'] if r else '失败'}%", flush=True)
    print("[MMLU] ALL DONE", flush=True)

if __name__ == "__main__":
    main()
