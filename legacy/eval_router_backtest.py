"""回测：对 sft_router.jsonl 全部样本逐条预测，统计意图分类准确率。"""
import sys, os, re, json, warnings, torch
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
warnings.filterwarnings('ignore')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora

BASE = r"D:\llm\minimind\out\full_sft_768.pth"
LORA = r"D:\llm\minimind\out\lora_router_768.pth"
TOKENIZER = r"D:\llm\minimind\model"
DATA = r"D:\llm\minimind\dataset\sft_router.jsonl"

def extract_tool_call(text):
    m = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.S)
    if not m: return None
    try:
        return json.loads(m.group(1))
    except Exception:
        return None

def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
    model = MiniMindForCausalLM(cfg).to(dev)
    model.load_state_dict(torch.load(BASE, map_location=dev), strict=False)
    apply_lora(model); load_lora(model, LORA); model.half().eval()

    with open(DATA, 'r', encoding='utf-8') as f:
        samples = [json.loads(l) for l in f]

    correct = 0
    args_correct = 0
    args_total = 0
    per_correct = {}
    per_total = {}
    for s in samples:
        conv = s['conversations']
        user_msg = conv[1]['content'] if conv[1]['role'] == 'user' else next(m['content'] for m in conv if m['role']=='user')
        gt_tc = json.loads(conv[-1]['tool_calls'])
        gt = gt_tc[0]['name']
        # 重建输入：取 system(带tools) + user
        tools = json.loads(conv[0]['tools'])
        prompt = tok.apply_chat_template(
            [{"role":"system","content":conv[0]['content'],"tools":conv[0]['tools']},
             {"role":"user","content":user_msg}],
            tokenize=False, add_generation_prompt=True, open_thinking=False, tools=tools)
        inputs = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            ids = model.generate(inputs.input_ids, attention_mask=inputs.attention_mask,
                max_new_tokens=60, do_sample=True, temperature=0.3, top_p=0.95, top_k=50,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        resp = tok.decode(ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=False).strip()
        pred_call = extract_tool_call(resp)
        pred = pred_call.get('name') if pred_call else None
        pred_args = pred_call.get('arguments') if pred_call else None
        if gt_tc[0].get('arguments'):
            args_total += 1
            args_correct += pred_args == gt_tc[0]['arguments']
        ok = (pred == gt)
        correct += ok
        per_total[gt] = per_total.get(gt, 0) + 1
        per_correct[gt] = per_correct.get(gt, 0) + ok
        mark = 'OK ' if ok else 'ERR'
        print(f"[{mark}] gt={gt:12s} pred={str(pred):12s} | {user_msg[:30]}")

    print("\n=== 汇总 ===")
    print(f"总准确率: {correct}/{len(samples)} = {correct/len(samples)*100:.1f}%")
    print(f"非空参数完全匹配: {args_correct}/{args_total} = {args_correct/max(args_total, 1)*100:.1f}%")
    for k in sorted(per_total):
        print(f"  {k:12s}: {per_correct[k]}/{per_total[k]} = {per_correct[k]/per_total[k]*100:.0f}%")

if __name__ == "__main__":
    main()
