#!/usr/bin/env python3
"""Export 105k checkpoint -> HF GPT-2 safetensors (bf16). Reuses conversion logic."""
import torch
import os
import shutil
import json
import math
import sys

sys.path.insert(0, ".")

from safetensors.torch import save_file

CHECKPOINT = "trained_models/tiny_subtitles_transformer.pt"
TOKENIZER_DIR = "G:/backupllmfromscratch/data_clean/mistral_tokenizer"
OUTPUT_DIR = "G:/backupllmfromscratch/exported/french-llm-105k-bf16"

def _create_pos_encoding(embed_dim: int, max_seq_len: int) -> torch.Tensor:
    position = torch.arange(max_seq_len).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2, dtype=torch.float32)
        * (-math.log(10000.0) / embed_dim)
    )
    encoding = torch.zeros(max_seq_len, embed_dim, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * div_term)
    encoding[:, 1::2] = torch.cos(position * div_term)
    return encoding

def convert_state_dict(checkpoint_state_dict):
    new_state = {}
    for key, value in checkpoint_state_dict.items():
        if key == "tok_embed.weight":
            new_state["transformer.wte.weight"] = value
        elif key == "ln.weight":
            new_state["transformer.ln_f.weight"] = value
        elif key == "ln.bias":
            new_state["transformer.ln_f.bias"] = value
        elif key == "head.weight":
            new_state["lm_head.weight"] = value
        elif key.startswith("encoder.layers."):
            parts = key.replace("encoder.layers.", "").split(".")
            layer_num = parts[0]
            rest = ".".join(parts[1:])
            if rest.startswith("self_attn.in_proj_"):
                suffix = rest.replace("self_attn.in_proj_", "")
                new_key = f"transformer.h.{layer_num}.attn.c_attn.{suffix}"
                if suffix == "weight":
                    value = value.t().contiguous()
                new_state[new_key] = value
            elif rest.startswith("self_attn.out_proj."):
                suffix = rest.replace("self_attn.out_proj.", "")
                new_key = f"transformer.h.{layer_num}.attn.c_proj.{suffix}"
                if suffix == "weight":
                    value = value.t().contiguous()
                new_state[new_key] = value
            elif rest.startswith("norm1."):
                suffix = rest.replace("norm1.", "")
                new_state[f"transformer.h.{layer_num}.ln_1.{suffix}"] = value
            elif rest.startswith("norm2."):
                suffix = rest.replace("norm2.", "")
                new_state[f"transformer.h.{layer_num}.ln_2.{suffix}"] = value
            elif rest.startswith("linear1."):
                suffix = rest.replace("linear1.", "")
                new_key = f"transformer.h.{layer_num}.mlp.c_fc.{suffix}"
                if suffix == "weight":
                    value = value.t().contiguous()
                new_state[new_key] = value
            elif rest.startswith("linear2."):
                suffix = rest.replace("linear2.", "")
                new_key = f"transformer.h.{layer_num}.mlp.c_proj.{suffix}"
                if suffix == "weight":
                    value = value.t().contiguous()
                new_state[new_key] = value
            else:
                print(f"  ⚠️ non mappé: {key}")
        else:
            print(f"  ⚠️ inconnue: {key}")

    # Sinusoidal fixed position embeddings (model uses fixed sine, not learned wpe)
    if "transformer.wpe.weight" not in new_state:
        wte_shape = new_state["transformer.wte.weight"].shape
        vocab_size, embed_dim = wte_shape
        max_seq_len = 1024
        new_state["transformer.wpe.weight"] = _create_pos_encoding(embed_dim, max_seq_len)
        print(f"  ✅ transformer.wpe.weight sinusoïdal: {max_seq_len}x{embed_dim}")

    return new_state

def main():
    print("📦 Chargement du checkpoint 105k...")
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    print(f"  step: {ckpt['step']}")

    print("🔄 Conversion du state_dict...")
    new_state = convert_state_dict(ckpt["model_state"])
    print(f"  ✅ {len(new_state)} clés converties")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Clone + cast to bf16
    new_state_bf16 = {}
    for k, v in new_state.items():
        new_state_bf16[k] = v.detach().to(torch.bfloat16).contiguous()
    save_file(new_state_bf16, os.path.join(OUTPUT_DIR, "model.safetensors"))
    print(f"💾 model.safetensors sauvegardé ({os.path.getsize(os.path.join(OUTPUT_DIR, 'model.safetensors'))/1e9:.2f} GB)")

    # Tokenizer files (real Mistral tokenizer)
    print("📋 Copie des fichiers tokenizer...")
    for fn in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        src = os.path.join(TOKENIZER_DIR, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUTPUT_DIR, fn))
            print(f"  ✅ {fn}")
        else:
            print(f"  ⚠️ {fn} non trouvé")

    # Config GPT-2
    gpt2_config = {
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
        "n_embd": 1024,
        "n_head": 16,
        "n_inner": 4096,
        "n_layer": 18,
        "n_positions": 1024,
        "n_ctx": 1024,
        "pad_token_id": 0,
        "resid_pdrop": 0.1,
        "scale_attn_by_inverse_layer_idx": False,
        "scale_attn_weights": True,
        "summary_activation": None,
        "summary_first_dropout": 0.1,
        "summary_proj_to_labels": True,
        "summary_type": "cls_index",
        "summary_use_proj": True,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 32000,
    }
    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(gpt2_config, f, indent=2)
    print("  ✅ config.json créé (avec n_ctx, dtype bfloat16)")

    gen_cfg = {
        "_from_model_config": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "transformers_version": "5.27.1",
        "use_cache": True,
    }
    with open(os.path.join(OUTPUT_DIR, "generation_config.json"), "w") as f:
        json.dump(gen_cfg, f, indent=2)
    print("  ✅ generation_config.json créé")

    print(f"\n✅ Export terminé: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
