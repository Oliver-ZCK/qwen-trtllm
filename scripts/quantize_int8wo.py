#!/usr/bin/env python
# INT8 weight-only(W8A16)量化:ModelOpt mtq → export_hf_checkpoint
# 复现 phase_b 阶梯表 INT8-WO 档:产物 8.7GB / GPU 校准 4s / 71.0 tok/s / MMLU 全量 70.36%
# 兼容性预期:TRT-LLM ✅ vLLM ❌(ModelOpt loader 白名单外,见 phase_b.md 第 5 节)
import os
import shutil
import time

MODEL = "/home/oliver/models/qwen2.5-7b-instruct"
OUT = "/home/oliver/models/qwen2.5-7b-instruct-int8-wo"
DEVICE = os.environ.get("QDEVICE", "cuda")  # GPU 校准 4s;CPU 亦可但慢

# 与 quantize_fp8.py 共用同一份校准文本——单变量原则:阶梯实验只换 config
from quantize_fp8 import CALIB_TEXTS


def main():
    t0 = time.time()
    print("[int8wo] 1/5 加载模型 ...", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map=DEVICE)
    model.eval()

    print("[int8wo] 2/5 校准前向函数 ...", flush=True)

    def forward_loop(m):
        for i, text in enumerate(CALIB_TEXTS):
            inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                m(**inputs)

    print("[int8wo] 3/5 INT8 weight-only 量化(mtq.INT8_WEIGHT_ONLY_CFG)...", flush=True)
    t1 = time.time()
    mtq.quantize(model, mtq.INT8_WEIGHT_ONLY_CFG, forward_loop)
    print(f"[int8wo] 量化完成 {time.time() - t1:.0f}s", flush=True)

    print("[int8wo] 4/5 导出 HF 格式 ...", flush=True)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    export_hf_checkpoint(model, export_dir=OUT)
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json",
              "merges.txt", "generation_config.json"]:
        if os.path.exists(os.path.join(MODEL, f)):
            shutil.copy(os.path.join(MODEL, f), os.path.join(OUT, f))

    print("[int8wo] 5/5 验证产物 ...", flush=True)
    cfg = os.path.join(OUT, "hf_quant_config.json")
    if os.path.exists(cfg):
        print(f"    hf_quant_config.json: {open(cfg).read()[:200]}", flush=True)
    total = sum(os.path.getsize(os.path.join(r, f))
                for r, _, fs in os.walk(OUT) for f in fs)
    print(f"[int8wo] 产物总体积 {total / 1e9:.1f} GB(记录值 8.7)"
          f",总耗时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
