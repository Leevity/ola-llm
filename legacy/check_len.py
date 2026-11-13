import sys; sys.path.append('.')
from dataset.lm_dataset import SFTDataset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('D:/llm/models/minimind-3', trust_remote_code=True)

# 先看原始 prompt token 长度，不截断
import json
totals = []
with open('dataset/sft_router.jsonl','r',encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        # 复刻 create_chat_prompt
        from dataset.lm_dataset import pre_processing_chat
        conv = pre_processing_chat(d['conversations'])
        messages=[]; tools=None
        for m in conv:
            m=dict(m)
            if m.get('role')=='system' and m.get('tools'):
                tools=json.loads(m['tools']) if isinstance(m['tools'],str) else m['tools']
            if m.get('tool_calls') and isinstance(m['tool_calls'],str):
                m['tool_calls']=json.loads(m['tool_calls'])
            messages.append(m)
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, tools=tools)
        n = len(tok(prompt).input_ids)
        totals.append(n)
totals.sort()
# 验证 max_seq_len 够不够
from dataset.lm_dataset import SFTDataset
ds = SFTDataset('dataset/sft_router.jsonl', tok, max_length=1200)
bad = sum(1 for i in range(len(ds)) if (ds[i][1]!=-100).sum().item()==0)
print('max_length=1200 -> samples with 0 labels:', bad, '/', len(ds))

print('N samples', len(totals))
print('min len', totals[0])
print('median len', totals[len(totals)//2])
print('max len', totals[-1])
print('over 340:', sum(1 for x in totals if x>340))
print('over 500:', sum(1 for x in totals if x>500))
print('over 768:', sum(1 for x in totals if x>768))
