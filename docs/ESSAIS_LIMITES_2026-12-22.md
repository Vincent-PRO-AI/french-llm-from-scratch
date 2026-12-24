# 🇫🇷 Essais et limites — French-LLM from-scratch (2026-12-22/23)

**Session** : 2026-12-22 / 2026-12-23
**Objectif initial** : rendre le french-llm vraiment fonctionnel — entraînement + export (GGUF, LM Studio, vLLM)
**Résultat** : export fonctionnel (structure), modèle **non utile** (génération garbage). Voir [Conclusion](#conclusion).

---

## 📋 Tous les essais

### 2026-12-22 — Polish successif (POST-norm, 85M corpus)

| Pas | LR | Corpus | Steps | Val | Note |
|---|---|---|---|---|---|
| 30k | 3e-06 | 85M Mistral | 30k | 5.95 | baseline |
| 45k | 3e-06 | 85M Mistral | 45k | 5.836 | |
| 60k | 3e-06 | 85M Mistral | 60k | 5.774 | |
| 75k | 3e-06 | 85M Mistral | 75k | 5.734 | |
| 90k | 3e-06 | 85M Mistral | 90k | 5.716 | ↗ |
| 105k | 3e-06 | 85M Mistral | 105k | **5.702** | best — POST-norm |

**Note** : le 105k est le meilleur POST-norm mais **non exportable** (architecture custom).

### 2026-12-22 — Fresh runs (tous échoués)

- **V8** (1B corpus, LR 3e-06, 50k steps) → val **12.86** — abandonné
- **V9** (85M, LR 1e-05, 45k steps) → jamais démarré — abandonné
- **V10** (`--model-arch gpt`, medium, LR 2e-05, warmup 2000, 30k) → **exit code 1**, stuck step 1 (570.6144), pas de checkpoint
- **Smoke test** (`--max-steps 5`, gpt) → steps 1-5 OK (565-574) — 13:35

### 2026-12-22 — 85m-clean (run externe, @hermes / gateway)

| Param | Valeur |
|---|---|
| Process | `french-llm-85m-clean` (PID 50400) |
| Arch | medium (18L/16H/1024E/4096FF, 260M) — **POST-norm** (TinyTransformerLM) |
| Corpus | conversations_mega_train_mistral_tokenized.pt (85.5M) |
| Params | batch 4, LR 2e-5, warmup 2000, bf16, wd 0.1 |
| Steps | 30000 |
| Val | **5.6967** (final) |
| Étape | step 28000 at monitoring, puis 30000 |

**Verdict** : val 5.69 mais **génération garbage** ("the the the the", "77777...", English+numbers). Confirmer que val loss faible ≠ qualité réelle.

### 2026-12-22 — V11 (PRE-norm, 260M medium)

| Param | Valeur |
|---|---|
| Process | `french-llm-v11-gpt-prenorm-clean` (PID 53960) |
| Arch | `--model-arch gpt`, medium |
| Corpus | 85M Mistral |
| Params | batch 4, LR 2e-05, warmup 2000 |
| Résultat | **stuck at step 1** (loss 570.6144), 2h — killed |

Retry (avec fix du bug auto_resource_adapt) → aussi stuck at step 1. Killé.

**Root cause** : GPU contention (le modern-60m tourne en parallèle) + bug du flag `--no-auto-resource-adapt` (ignoré). Bug corrigé dans `scripts/train_subtitles_transformer.py`.

### 2026-12-23 — modern-60m (initial)

| Param | Valeur |
|---|---|
| Process | `french-llm-modern-60m` (via gateway/@hermes) |
| Arch | `--model-arch gpt` — 6L/768E/8H/3072FF (60M) — **PRE-norm** ✓ |
| Corpus | modern_fr_mistral_tokenized.pt (8.9M tokens français) |
| Params | batch 8, LR 1e-5, warmup 100, bf16 |
| Steps | 3000 |
| Val | **23.49** |

**Résultat** : modèle sous-entraîné → garbage.

### 2026-12-23 — modern-60m-continue (resume, warmup 0)

| Param | Valeur |
|---|---|
| Process | `french-llm-modern-60m-continue` |
| Resume | depuis step 3000 |
| Params | batch 8, LR 2e-5, warmup 0, cosine, max 30000 |
| Val | 23.49 → **6.15** (step 30000) |

**Résultat** : val bien descendue mais **génération garbage** ("x x x x", "la la la", fragments français).

### 2026-12-23 — modern-60m-warmup (fresh, warmup 2000) — **LE PLUS BON**

| Param | Valeur |
|---|---|
| Process | `french-llm-modern-60m-warmup` |
| Resume | fresh (from step 0) |
| Params | batch 8, LR 2e-5, **warmup 2000**, cosine, max 30000 |
| Val | 483 → **5.27** (step 30000) |
| Temps | ~5h |

**Résultat** : meilleure val (5.27) mais **génération garbage** — même pattern.

---

## 📊 Récap des val losses

| Run | Arch | Steps | Val | Génération | Exportable |
|---|---|---|---|---|---|
| 105k polish | POST-norm 260M | 105k | 5.702 | ❌ garbage | ❌ |
| 85m-clean | POST-norm 260M | 30k | 5.6967 | ❌ garbage | ❌ |
| 200k prod | POST-norm 260M | 200k | 4.79 | ❌ garbage | ❌ |
| modern-60m-continue | PRE-norm 60M | 30k | 6.15 | ❌ garbage | ✅ |
| modern-60m-warmup | PRE-norm 60M | 30k | **5.27** | ❌ garbage | ✅ |

**Le pattern est clair : val loss faible ≠ qualité réelle.** Tous les runs produisent du garbage.

---

## 🔍 Export et test

### bf16 safetensors
- Écrit par `scripts/export_modern_60m_bf16.py` (transpose Conv1D pour HF GPT-2)
- 77/77 poids matchés, n_ctx=1024 ajouté au config
- Config : `model_type: gpt2`, `architectures: ["GPT2LMHeadModel"]`, `tie_word_embeddings: true`
- ✅ Chargé via `AutoModelForCausalLM` — 77/77 matched

### GGUF (llama.cpp converter)
- `scripts/` vendored converter (patchés: chkhsh → llama-bpe, tokenizer.ggml.model → llama)
- Export réussi : 77 tensors, 186.6M, bf16
- `n_ctx` dans config.json requis (sinon converter échoue)

### LM Studio
- Import GGUF : ✅ (`lms import` + `lms load`)
- Endpoint `/v1/completions` : ✅ repond (pas de chat template)
- Génération : ❌ garbage (même pattern)

### vLLM (WSL2, 0.35.0)
- Installation : Python 3.11 + uv + vLLM 0.35.0 dans `/home/vincent/vllm-test/.venv`
- **WSL2 ne supporte pas natif vLLM** — Ubuntu-22.04 + Python 3.11 via deadsnakes
- vLLM fonctionne : FLASH_ATTN sur RTX 4090, serveur OpenAI-compatible port 8000
- ✅ `GET /v1/models` : OK
- ✅ `POST /v1/completions` (greedy + sampling) : OK — 200 OK
- ⚠️ `POST /v1/chat/completions` : **400** (pas de chat template — GPT-2 n'est pas chat)
- Génération : ❌ garbage (même pattern)
- vLLM ne charge PAS les GGUF (il faut HF format) — il charge HF safetensors directement ✓

---

## ⚠️ Limites et causes racines

### 1. Corpus trop petit / non-French

| Corpus | Taille | Qualité |
|---|---|---|
| 1B (corpus_10g_mistral_tokenized.pt) | 1B tokens | 19ème-siècle, archaic ("Napoléon III", "anatomie comparée") — ❌ |
| 85M (conversations_mega_train_mistral_tokenized.pt) | 85.5M tokens | **English-dominant** ("Utilisateur: Can you...") — ❌ |
| Modern (modern_fr_mistral_tokenized.pt) | 8.9M tokens | Français réel (encyclopédie/admin) mais **petit** — ❌ |

### 2. Motif de collapse

- **Cache de mémorisation** : le modèle mémorise le petit corpus sans généraliser
- **Warmup** : warmup 0 → collapse type newline/token répétitif (warmup 2000 → mieux mais toujours garbage)
- **Validation loss ≠ qualité** : val 5.27 (faible) mais génération garbage — le modèle apprend les statistiques du corpus mais pas la structure

### 3. Model arch vs training

- POST-norm (TinyTransformerLM) → pas exportable standard (HF/GGUF/vLLM)
- PRE-norm (GPTLanguageModel) → exportable mais garbage

### 4. Sources identifiées

- **Le small corpus** est la cause racine — aucun corpus local ne produit un modèle français utile
- Les arch 260M et 60M se comportent pareil
- Le problème n'est pas le code, c'est les données

---

## ✅ Ce qui marche

| Vérif | Status |
|---|---|
| Training (POST-norm, custom) | ✅ val 5.70 |
| Training (PRE-norm, GPT-2) | ✅ val 5.27 |
| Export bf16 safetensors | ✅ |
| Export GGUF | ✅ |
| LM Studio (load + serve) | ✅ |
| vLLM (WSL2, load + serve) | ✅ |

## ❌ Ce qui ne marche pas

| Vérif | Status |
|---|---|
| Génération française cohérente (ALL runs) | ❌ garbage |
| vLLM chat/completions | ❌ pas de chat template (GPT-2) |
| POST-norm export (standard) | ❌ architecture incompatible |
| Qualité du modèle (toutes archs) | ❌ garbage |

---

## 🎯 Recommandations

1. **Utiliser un modèle prêt** (LM Studio) : gemma-4-26b-a4b (26B, français propre), devstral-small-2-2512 (24B, français propre), devstral-2-123b-instruct-2512 (123B)
2. **Si from-scratch obligatoire** : télécharger + tokeniser un corpus moderne français (Fineweb-French / OSCAR-French), puis reprendre l'entraînement — pas de prompts ; c'est le seul vrai fix
3. **Ne pas ré-entraîner** sur les corpora actuels — ils produisent du garbage
4. **Polish du modern-60m** : LR 3e-06, warmup 0, 15k steps — probablement marginal

---

## 📎 Échéances et état

- **Repo** : `feat/french-llm-training`, branch sync avec origin
- **Modèle actuel (repo)** : modern-60m-warmup (PRE-norm, 60M, val 5.27) — garbage mais exportable
- **Checkpoints** : `trained_models/tiny_subtitles_transformer.pt` + backups
- **Export** : `G:/backupllmfromscratch/exported/french-llm-modern-60m-bf16/` (+ `.gguf`)
- **vLLM** : installé dans `/home/vincent/vllm-test/.venv` (WSL2, Ubuntu-22.04)
- **Autres runs** : `G:/backupllmfromscratch/runs/french-llm-modern-60m{,-continue,-warmup}/`
