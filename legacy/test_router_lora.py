"""验证 LoRA 微调后的意图路由效果。加载 base + lora，对测试样本做推理，解析工具调用。"""
import sys, os, re, time, warnings, torch, json
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
warnings.filterwarnings('ignore')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora

BASE = r"D:\llm\minimind\out\full_sft_768.pth"
LORA = r"D:\llm\minimind\out\lora_router_768.pth"
TOKENIZER = r"D:\llm\minimind\model"
DATA = r"D:\llm\minimind\dataset\sft_router.jsonl"

def parse_tool_call(text):
    m = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.S)
    if m:
        return m.group(1)
    return None

def build_tools():
    with open(DATA, "r", encoding="utf-8") as f:
        return json.loads(json.loads(f.readline())["conversations"][0]["tools"])

def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
    model = MiniMindForCausalLM(cfg).to(dev)
    model.load_state_dict(torch.load(BASE, map_location=dev), strict=False)
    apply_lora(model)
    load_lora(model, LORA)
    model.half().eval()
    tools = build_tools()

    tests = [
        # 各功能触发
        "帮我读一下 src/main/index.ts 的内容",
        "打开 package.json，只看前 30 行",
        "新建 hello.py，内容是打印 hello world",
        "帮我创建一个 .gitignore 文件",
        "项目里有哪些 .tsx 文件",
        "搜索所有用到了 getUser 的地方",
        "帮我搜索一下什么是 transformer",
        "查一下 TypeScript 泛型的写法",
        "帮我执行 npm install",
        "跑一下 npm run test",
        # 兜底
        "今天天气如何",
        "给我讲个笑话",
        "帮我翻译这段英文",
        # 泛化（训练数据里没有的变体）
        "看下 index.css 里写了什么",
        "把代码提交一下",
        "搜一下怎么配置 electron",
    ]
    for i, q in enumerate(tests, 1):
        conv = [{"role":"system","content":"你是 Ola 桌面终端的意图路由模型。根据用户的请求，从提供的工具中选择最合适的一个，返回工具调用。如果用户请求不属于任何工具，返回 unknown 工具。","tools": json.dumps(tools, ensure_ascii=False)},
                {"role": "user", "content": q}]
        prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, open_thinking=False, tools=tools)
        inputs = tok(prompt, return_tensors="pt").to(dev)
        st = time.time()
        with torch.no_grad():
            ids = model.generate(
                inputs.input_ids, attention_mask=inputs.attention_mask,
                max_new_tokens=80, do_sample=True, temperature=0.3, top_p=0.95, top_k=50,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        resp = tok.decode(ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=False).strip()
        dur = time.time()-st
        tc = parse_tool_call(resp)
        print(f"[{i}] {q}")
        print(f"    -> {tc if tc else resp!r}")
        print(f"    [{dur:.2f}s]")

if __name__ == "__main__":
    main()
