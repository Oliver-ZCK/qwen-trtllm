#!/usr/bin/env python
# 与 Qwen2.5-7B FP8 多轮对话（终端交互版）
# 用法：conda activate trtllm && python ~/trt-project/chat.py
import time
from transformers import AutoTokenizer
from tensorrt_llm.llmapi import LLM, SamplingParams, KvCacheConfig

MODEL = "/home/oliver/models/qwen2.5-7b-instruct-fp8"

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    print("加载模型中（约 15-30 秒）...", flush=True)
    llm = LLM(
        model=MODEL,
        max_seq_len=8192,
        max_input_len=6144,
        max_batch_size=1,
        max_num_tokens=6144,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.85),
    )
    print("加载完成！输入消息开始对话，/quit 退出，/new 清空对话历史。", flush=True)

    history = []
    while True:
        try:
            user = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user:
            continue
        if user == "/quit":
            print("再见！")
            break
        if user == "/new":
            history = []
            print("（对话历史已清空）")
            continue

        history.append({"role": "user", "content": user})

        # 用 Qwen 官方对话模板格式化多轮历史
        prompt = tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True
        )

        t0 = time.time()
        outs = llm.generate(
            [prompt], SamplingParams(max_tokens=512, temperature=0.7)
        )
        dt = time.time() - t0
        o = outs[0]
        reply = getattr(o, "text", None) or (
            o.outputs[0].text if hasattr(o, "outputs") else str(o)
        )
        reply = reply.strip()

        print(f"\n千问（{dt:.1f}s）: {reply}")
        history.append({"role": "assistant", "content": reply})

        # 上下文保护：估算 token 数超过 6000 就砍掉最旧的一半历史
        est_tokens = len(tokenizer.encode(
            tokenizer.apply_chat_template(history, tokenize=False)
        ))
        if est_tokens > 6000:
            history = history[-len(history) // 2:]
            print("（上下文接近上限，已裁剪较早的对话）")

if __name__ == "__main__":
    main()
