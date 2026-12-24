#!/usr/bin/env python3
"""Export 105k checkpoint -> custom POST-norm HF model (safetensors, original keys)."""
import torch
import os
import shutil
import json
import sys

sys.path.insert(0, ".")
from safetensors.torch import save_file

CHECKPOINT = "trained_models/tiny_subtitles_transformer.pt"
TOKENIZER_DIR = "G:/backupllmfromscratch/data_clean/mistral_tokenizer"
OUTPUT_DIR = "G:/backupllmfromscratch/exported/french-llm-105k-custom"
MODELING_PY = "G:/backupllmfromscratch/exported/french-llm-105k-custom/modeling.py"

def main():
    print("📦 Loading checkpoint 105k...")
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    print(f"  step: {ckpt['step']}")

    # Use the ORIGINAL custom keys (no transpose, no HF mapping)
    new_state = {}
    for k, v in ckpt["model_state"].items():
        new_state[k] = v.detach().to(torch.bfloat16).contiguous()
    print(f"  ✅ {len(new_state)} keys saved (original custom naming)")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_file(new_state, os.path.join(OUTPUT_DIR, "model.safetensors"))
    print(f"💾 model.safetensors saved ({os.path.getsize(os.path.join(OUTPUT_DIR, 'model.safetensors'))/1e9:.2f} GB)")

    # Copy modeling.py if missing
    if not os.path.exists(os.path.join(OUTPUT_DIR, "modeling.py")):
        shutil.copy2(MODELING_PY, os.path.join(OUTPUT_DIR, "modeling.py"))
    print("  ✅ modeling.py present")

    # Tokenizer files (real Mistral tokenizer)
    for fn in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        src = os.path.join(TOKENIZER_DIR, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUTPUT_DIR, fn))
            print(f"  ✅ {fn}")
        else:
            print(f"  ⚠️ {fn} not found")

    # Custom config
    config = {
        "architectures": ["PostNormGPT2LMHeadModel"],
        "model_type": "postnorm-gpt2",
        "vocab_size": 32000,
        "n_embd": 1024,
        "n_head": 16,
        "n_layer": 18,
        "n_inner": 4096,
        "block_size": 1024,
        "resid_pdrop": 0.1,
        "attn_pdrop": 0.1,
        "embd_pdrop": 0.1,
        "layer_norm_epsilon": 1e-05,
        "tie_word_embeddings": False,
        "use_cache": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "transformers_version": "5.27.1",
    }
    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print("  ✅ config.json created")

    gen_cfg = {
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "transformers_version": "5.27.1",
        "use_cache": True,
    }
    with open(os.path.join(OUTPUT_DIR, "generation_config.json"), "w") as f:
        json.dump(gen_cfg, f, indent=2)
    print("  ✅ generation_config.json created")

    print(f"\n✅ Export custom terminé: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
