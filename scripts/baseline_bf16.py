#!/usr/bin/env python
# BF16 基线测速:transformers 原生 generate——复现 phase_b 阶梯表的 1× 锚点。
# 口径与 phase_b.md 第 10 行逐字对齐:batch=1 / 128 new tokens / temp=0.7 / 三轮取均值。
# 记录值:36.5 tok/s(三轮 36.7/36.3/36.6,±0.5%);理论贴带宽 504GB/s ÷ 14.9GB ≈ 34。
# 复现(2026-12-27):两次运行 34.3–36.7 tok/s,均贴带宽理论——"基线自身贴带宽极限"
# 结论稳定;±5% 来自机器温漂与生成长度方差(do_sample 下 20~128 tokens 不等)。
# 注意:BF16 14.9GB 在 16GB 卡上是"懒分配挤进去"的极限状态——
# 上下文必须短(prompt 短 + 128 new tokens 的 KV 仅 ~7MB),长了会 OOM(见 phase_a 六次实验)。
import statistics
import time

MODEL = "/home/oliver/models/qwen2.5-7b-instruct"
PROMPT = "用一句话介绍你自己。"
ROUNDS = 3
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.7


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    inputs = tok(PROMPT, return_tensors="pt").to("cuda")

    speeds = []
    for r in range(ROUNDS + 1):
        torch.cuda.synchronize()
        t0 = time.time()
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=True, temperature=TEMPERATURE)
        torch.cuda.synchronize()
        dt = time.time() - t0
        n = out.shape[1] - inputs["input_ids"].shape[1]
        if r == 0:
            print(f"[warmup ] {n} tokens / {dt:.2f}s = {n / dt:.1f} tok/s(不计入)", flush=True)
            continue
        speeds.append(n / dt)
        print(f"[round {r}] {n} tokens / {dt:.2f}s = {n / dt:.1f} tok/s", flush=True)

    print(f"均值 {statistics.mean(speeds):.1f} tok/s "
          f"(记录值 36.5,带宽理论 ≈34——基线自身贴显存带宽极限)", flush=True)


if __name__ == "__main__":
    main()
