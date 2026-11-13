"""验证 minimind-3 能否用于"功能路由"场景。
在 GPU 上加载模型，对几条模拟的用户指令做推理，观察输出是否稳定、可解析。"""
import time, warnings, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
warnings.filterwarnings('ignore')

LOAD = r"D:\llm\models\minimind-3"

# 模拟"终端 agent 功能路由"测试样本
TESTS = [
    "把当前改动的代码提交一下",
    "帮我搜索一下项目里哪些文件调用了 database 这个类",
    "运行一下单元测试，看看有没有失败的",
    "把依赖装一下",
    "git 状态看一下",
    "今天杭州天气怎么样",
    "这个 bug 是什么原因导致的",
]

def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[device] {dev}")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(LOAD, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(LOAD, trust_remote_code=True)
    model = model.half().eval().to(dev)
    print(f"[load] {time.time()-t0:.2f}s")

    for i, q in enumerate(TESTS, 1):
        conv = [{"role": "user", "content": q}]
        prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, open_thinking=False)
        inputs = tok(prompt, return_tensors="pt").to(dev)
        st = time.time()
        with torch.no_grad():
            ids = model.generate(
                inputs.input_ids, attention_mask=inputs.attention_mask,
                max_new_tokens=64, do_sample=True, temperature=0.85, top_p=0.95,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        resp = tok.decode(ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        dur = time.time() - st
        n = ids[0].shape[0] - inputs.input_ids.shape[1]
        print(f"\n[{i}] 输入: {q}")
        print(f"   输出: {resp!r}")
        print(f"   [{n} tok / {dur:.2f}s = {n/dur:.1f} tok/s]")

if __name__ == "__main__":
    main()
