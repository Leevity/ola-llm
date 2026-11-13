"""把下载的 minimind-3 transformers 模型转换成原生 MiniMind .pth 权重，供 LoRA 微调使用。"""
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from transformers import AutoModelForCausalLM
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

TRANSFORMERS_PATH = r"D:\llm\models\minimind-3"
OUT_DIR = r"D:\llm\minimind\out"
OUT_PTH = os.path.join(OUT_DIR, "full_sft_768.pth")

os.makedirs(OUT_DIR, exist_ok=True)

lm_config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)

print("1) 加载 transformers 模型...")
hf_model = AutoModelForCausalLM.from_pretrained(TRANSFORMERS_PATH, trust_remote_code=True)
hf_sd = hf_model.state_dict()

print("2) 构建原生 MiniMind 模型...")
mm_model = MiniMindForCausalLM(lm_config)
mm_sd = mm_model.state_dict()

# 找键名差异
hf_keys = set(hf_sd.keys())
mm_keys = set(mm_sd.keys())
missing = mm_keys - hf_keys      # MiniMind 有但 transformers 没有
extra = hf_keys - mm_keys        # transformers 有但 MiniMind 没有
print(f"MiniMind keys: {len(mm_keys)}, HF keys: {len(hf_keys)}")
print(f"MiniMind 有但 HF 缺 ({len(missing)}): {sorted(missing)[:10]}")
print(f"HF 有但 MiniMind 缺 ({len(extra)}): {sorted(extra)[:10]}")

print("3) 尝试加载 (strict=False)...")
missed, unexpected = mm_model.load_state_dict(hf_sd, strict=False)
print(f"strict=False 后仍缺 ({len(missed)}): {list(missed)[:10]}")
print(f"多余 keys ({len(unexpected)}): {list(unexpected)[:10]}")

if len(missed) == 0:
    print(">> 键名完全对齐，权重可完整加载，无需命名转换")
else:
    print(">> 存在命名差异，需要映射")

print("4) 保存为 .pth...")
mm_sd = mm_model.state_dict()
torch.save({k: v.cpu().half() for k, v in mm_sd.items()}, OUT_PTH)
print(f"保存完成: {OUT_PTH}")

# 参数校验
total = sum(p.numel() for p in mm_model.parameters())
print(f"模型总参数: {total/1e6:.3f}M")
