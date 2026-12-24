#!/usr/bin/env python3
"""
Export PRE-norm GPT-2 checkpoint (french-llm-modern-60m) to bf16 safetensors.
No key remapping — checkpoint already uses standard GPT-2 naming.
"""
import torch
import json
import os
from pathlib import Path
from safetensors.torch import save_file
from transformers import AutoTokenizer, AutoConfig

CKPT = "trained_models/tiny_subtitles_transformer.pt"
OUT = "G:/backupllmfromscratch/exported/french-llm-modern-60m-bf16"
TOKENIZER = "G:/backupllmfromscratch/data_clean/mistral_tokenizer"

out_dir = Path(OUT)
out_dir.mkdir(parents=True, exist_ok=True)

print(f"📂 Loading checkpoint: {CKPT}")
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
model_state = ckpt["model_state"]
print(f"   {len(model_state)} keys")

# The checkpoint config holds the model dims. Build GPT-2 config from it.
cfg = ckpt["config"]
n_embd = cfg.get("embed_dim") or cfg.get("n_embd")
n_layer = cfg.get("num_layers") or cfg.get("n_layer")
n_head = cfg.get("num_heads") or cfg.get("n_head")
n_inner = cfg.get("ff_hidden_dim") or cfg.get("n_inner")
n_positions = cfg.get("block_size") or cfg.get("n_positions")
vocab_size = cfg.get("vocab_size")
print(f"   arch: embed_dim={n_embd}, layers={n_layer}, heads={n_head}, ff={n_inner}, block={n_positions}, vocab={vocab_size}")

# Convert to bf16, with Conv1D transpose for HF GPT-2 export
bf16_state = {}
for k, v in model_state.items():
    # Regularize the key — attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj use Conv1D convention ([in_features, out_features])
    if k.endswith(".attn.c_attn.weight") or k.endswith(".attn.c_proj.weight") or \
       k.endswith(".mlp.c_fc.weight") or k.endswith(".mlp.c_proj.weight"):
        v = v.t().contiguous()
    bf16_state[k] = v.to(torch.bfloat16).contiguous()
print(f"   converted {len(bf16_state)} tensors to bf16 (with Conv1D transpose)")

# Save safetensors
save_file(bf16_state, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
print("   ✅ model.safetensors saved")

# Build GPT-2 config.json (standard naming, with n_ctx for llama.cpp converter)
hf_config = {
    "activation_function": "gelu",
    "architectures": ["GPT2LMHeadModel"],
    "attn_pdrop": 0.1,
    "bos_token_id": 1,
    "dtype": "bfloat16",
    "embd_pdrop": 0.1,
    "eos_token_id": 2,
    "initializer_range": 0.02,
    "layer_norm_epsilon": 1e-05,
    "model_type": "gpt2",
    "n_embd": n_embd,
    "n_head": n_head,
    "n_inner": n_inner,
    "n_layer": n_layer,
    "n_positions": n_positions,
    "n_ctx": n_positions,
    "pad_token_id": 0,
    "resid_pdrop": 0.1,
    "summary_type": "cls_index",
    "summary_use_proj": True,
    "tie_word_embeddings": True,
    "transformers_version": "5.27.1",
    "use_cache": True,
    "vocab_size": vocab_size,
    "scale_attn_weights": True,
    "reorder_and_upcast_attn": False,
    "scale_attn_by_inverse_layer_idx": False,
}
with open(out_dir / "config.json", "w") as f:
    json.dump(hf_config, f, indent=2)
print("   ✅ config.json saved")

# generation_config
with open(out_dir / "generation_config.json", "w") as f:
    json.dump({
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "do_sample": True,
        "temperature": 0.8,
        "top_k": 50,
        "max_new_tokens": 80,
        "transformers_version": "5.27.1",
    }, f, indent=2)
print("   ✅ generation_config.json saved")

# Copy real tokenizer (mistral-style Metaspace BPE)
tok = AutoTokenizer.from_pretrained(TOKENIZER)
tok.save_pretrained(str(out_dir))
print("   ✅ tokenizer saved")

print()
print(f"Done. Output: {out_dir}")
