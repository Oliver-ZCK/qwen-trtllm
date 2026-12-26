#!/usr/bin/env python
# A2 v2: ModelOpt FP8 量化（CPU 校准）→ export_hf_checkpoint 导出 HF 格式
# 产出：~/models/qwen2.5-7b-instruct-fp8（safetensors + hf_quant_config.json）
import time, traceback, os, shutil

MODEL = "/home/oliver/models/qwen2.5-7b-instruct"
OUT = "/home/oliver/models/qwen2.5-7b-instruct-fp8"

CALIB_TEXTS = [
    "人工智能正在改变世界的方方面面，从医疗诊断到自动驾驶。",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "今天天气很好，我们决定去公园散步，享受阳光和新鲜空气。",
    "Machine learning models require large amounts of training data to generalize well.",
    "量子计算机利用量子比特的叠加态进行并行计算，速度远超经典计算机。",
    "Renewable energy sources like solar and wind power are becoming cost-competitive.",
    "学习编程最好的方法是动手实践，从简单的项目开始逐步提升难度。",
    "The greenhouse effect is a natural process that warms the Earth's surface.",
    "深度学习模型的性能取决于网络结构、数据质量和训练策略三个关键因素。",
    "Scientists recently discovered a new species of deep-sea creatures in the Pacific.",
    "区块链技术的核心是分布式账本和密码学保证的数据不可篡改性。",
    "Economic inflation affects purchasing power and savings interest rates significantly.",
    "良好的睡眠习惯对身体健康和大脑功能至关重要，成年人需要七到九小时。",
    "The Great Wall of China stretches over 21,000 kilometers across northern China.",
    "云计算让企业无需自建机房就能弹性扩展计算资源，降低了 IT 成本。",
    "Photosynthesis converts carbon dioxide and water into glucose using sunlight energy.",
    "端口冲突是网络服务部署中常见的问题，需要合理规划端口分配。",
    "Ancient trade routes connected civilizations and facilitated cultural exchange.",
    "基因编辑技术为治疗遗传性疾病带来了新的希望，同时也引发了伦理讨论。",
    "The stock market reacted strongly to the central bank's interest rate decision.",
    "推荐系统的核心是根据用户历史行为预测其可能感兴趣的内容。",
    "Volcanoes form at tectonic plate boundaries where magma rises to the surface.",
    "数据隐私保护已成为数字经济时代最重要的议题之一，各国纷纷立法规范。",
    "Regular exercise improves cardiovascular health and reduces stress levels.",
]

def main():
    t_start = time.time()

    print("[A2v2] 1/5 加载模型到 CPU ...", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    print(f"[A2v2] 模型加载完成 {time.time()-t_start:.0f}s", flush=True)

    print("[A2v2] 2/5 校准前向函数 ...", flush=True)
    def forward_loop(m):
        for i, text in enumerate(CALIB_TEXTS):
            inputs = tokenizer(text, return_tensors="pt")
            with torch.no_grad():
                m(**inputs)
            if (i + 1) % 8 == 0:
                print(f"    校准 {i+1}/{len(CALIB_TEXTS)}", flush=True)

    print("[A2v2] 3/5 FP8 量化 ...", flush=True)
    t1 = time.time()
    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    print(f"[A2v2] 量化完成 {time.time()-t1:.0f}s", flush=True)

    print("[A2v2] 4/5 导出 HF 格式（export_hf_checkpoint）...", flush=True)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    export_hf_checkpoint(model, export_dir=OUT)

    # tokenizer 文件复制（导出器不含 tokenizer）
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
              "generation_config.json"]:
        src = os.path.join(MODEL, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, f))

    print("[A2v2] 5/5 验证产物 ...", flush=True)
    total = 0
    for root, dirs, files in os.walk(OUT):
        for f in files:
            p = os.path.join(root, f)
            sz = os.path.getsize(p)
            total += sz
            print(f"    {os.path.relpath(p, OUT)}  ({sz/1e6:.1f} MB)", flush=True)
    print(f"[A2v2] 产物总体积 {total/1e9:.1f} GB", flush=True)
    print(f"[A2v2] ALL DONE，总耗时 {time.time()-t_start:.0f}s", flush=True)

if __name__ == "__main__":
    main()
