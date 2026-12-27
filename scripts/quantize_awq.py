#!/usr/bin/env python
# W4A16(AWQ)量化:ModelOpt mtq → export_hf_checkpoint
# 复现 phase_b 阶梯表 AWQ 档:产物 5.7GB / GPU 校准 826s(迭代搜索缩放)
#   / 109.5 tok/s / MMLU 全量 67.65% / 长输出重复循环
# 复现(2026-12-27):产物 5.7GB / W4A16_AWQ ✅ 一致;冒烟 97.7–101.5 tok/s
#   且短输出出现重复循环(质量 signature 一致)。量化耗时 100s vs 记录 826s——
#   当时脚本未入库,确切 config 已不可考(INT4_AWQ_CFG 默认路径不含额外
#   缩放搜索;若当时含 clip 搜索则更久)。此差异即为"复现材料缺失"的代价。
# 注意:AWQ 必须 GPU 校准(CPU >2770s 直接 OOM,phase_b 实测);
# 兼容性预期:TRT-LLM ✅ vLLM ❌
import os
import shutil
import time

MODEL = "/home/oliver/models/qwen2.5-7b-instruct"
OUT = "/home/oliver/models/qwen2.5-7b-instruct-awq"

# 与 quantize_fp8.py 共用同一份校准文本——单变量原则:阶梯实验只换 config
from quantize_fp8 import CALIB_TEXTS


def main():
    t0 = time.time()
    print("[awq] 1/5 加载模型(GPU,AWQ 搜索需要 GPU 激活统计)...", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    print("[awq] 2/5 校准前向函数 ...", flush=True)

    def forward_loop(m):
        for i, text in enumerate(CALIB_TEXTS):
            inputs = tokenizer(text, return_tensors="pt").to("cuda")
            with torch.no_grad():
                m(**inputs)

    print("[awq] 3/5 W4A16 AWQ 量化(mtq.INT4_AWQ_CFG,含缩放搜索,约 826s)...", flush=True)
    t1 = time.time()
    mtq.quantize(model, mtq.INT4_AWQ_CFG, forward_loop)
    print(f"[awq] 量化完成 {time.time() - t1:.0f}s(记录值 826s)", flush=True)

    print("[awq] 4/5 导出 HF 格式 ...", flush=True)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    export_hf_checkpoint(model, export_dir=OUT)
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json",
              "merges.txt", "generation_config.json"]:
        if os.path.exists(os.path.join(MODEL, f)):
            shutil.copy(os.path.join(MODEL, f), os.path.join(OUT, f))

    print("[awq] 5/5 验证产物 ...", flush=True)
    cfg = os.path.join(OUT, "hf_quant_config.json")
    if os.path.exists(cfg):
        print(f"    hf_quant_config.json: {open(cfg).read()[:200]}", flush=True)
    total = sum(os.path.getsize(os.path.join(r, f))
                for r, _, fs in os.walk(OUT) for f in fs)
    print(f"[awq] 产物总体积 {total / 1e9:.1f} GB(记录值 5.7)"
          f",总耗时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
