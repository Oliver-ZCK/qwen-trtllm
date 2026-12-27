#!/usr/bin/env python
# INT8 SmoothQuant(W8A8)量化:ModelOpt mtq → export_hf_checkpoint
# 复现 phase_b 阶梯表 SQ 档:量化 5s"成功"——但部署双杀(TRT-LLM unsupported
#   quant mode [14] / vLLM 白名单外),"能量化 ≠ 能部署"的实证档。
# 本脚本末尾附带加载验证步骤:量化产物必须过冒烟加载才算产出。
import os
import shutil
import time

MODEL = "/home/oliver/models/qwen2.5-7b-instruct"
OUT = "/home/oliver/models/qwen2.5-7b-instruct-int8-sq"

# 与 quantize_fp8.py 共用同一份校准文本——单变量原则:阶梯实验只换 config
from quantize_fp8 import CALIB_TEXTS


def main():
    t0 = time.time()
    print("[sq] 1/5 加载模型 ...", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    print("[sq] 2/5 校准前向函数 ...", flush=True)

    def forward_loop(m):
        for i, text in enumerate(CALIB_TEXTS):
            inputs = tokenizer(text, return_tensors="pt").to("cuda")
            with torch.no_grad():
                m(**inputs)

    print("[sq] 3/5 INT8 SmoothQuant 量化(mtq.INT8_SMOOTHQUANT_CFG,约 5s)...", flush=True)
    t1 = time.time()
    mtq.quantize(model, mtq.INT8_SMOOTHQUANT_CFG, forward_loop)
    print(f"[sq] 量化完成 {time.time() - t1:.0f}s(记录值 5s)", flush=True)

    print("[sq] 4/5 导出 HF 格式 ...", flush=True)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    export_hf_checkpoint(model, export_dir=OUT)
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json",
              "merges.txt", "generation_config.json"]:
        if os.path.exists(os.path.join(MODEL, f)):
            shutil.copy(os.path.join(MODEL, f), os.path.join(OUT, f))

    print("[sq] 5/5 加载验证(预期 TRT-LLM 拒绝:unsupported quant mode [14])...",
          flush=True)
    try:
        from tensorrt_llm.llmapi import LLM
        llm = LLM(model=OUT, max_seq_len=512, max_input_len=384,
                  max_batch_size=1, max_num_tokens=384)
        llm.generate(["测试"], max_tokens=8)
        print("[sq] 加载成功(与 phase_b 记录不符,值得排查)", flush=True)
    except Exception as e:
        msg = str(e).splitlines()[-1] if str(e) else "unknown"
        print(f"[sq] 加载被拒(符合记录):{msg[:120]}", flush=True)
    print(f"[sq] 总耗时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
