import sys, json; sys.path.append('.')
from transformers import AutoTokenizer
from dataset.lm_dataset import pre_processing_chat
tok = AutoTokenizer.from_pretrained('D:/llm/minimind/model')
with open('dataset/sft_router.jsonl','r',encoding='utf-8') as f:
    d = json.loads(f.readline())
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
# 打印 assistant 段附近
idx = prompt.find('assistant')
print('=== assistant 段 ===')
print(repr(prompt[idx:idx+300]))
