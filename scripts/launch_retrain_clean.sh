#!/usr/bin/env bash
# =============================================================================
# French-LLM clean retrain (Mistral tokenizer + 1B-token Mistral corpus).
#
# Follows the verified recipe from the french-llm-training skill:
#   - arch      : --arch-preset medium (18L / 16 heads / 1024 emb / 4096 FF /
#                 block 1024 / batch 4)  -> the tested ~260M config
#   - corpus    : corpus_10g_mistral_tokenized.pt (~1B tokens, Mistral BPE 32k)
#   - tokenizer : mistral_tokenizer (correct accents; fineweb-32k drops them and
#                 splits words, so it is NOT used here)
#   - LR        : 2e-5 (the verified pretraining LR, NOT 2e-4 "toy" nor 3e-6
#                 continuation), linear warmup 2000, cosine decay to ~0 over
#                 max_steps
#   - precision : bf16 (no GradScaler, no underflow)
#
# SAFETY: the trainer overwrites trained_models/tiny_subtitles_transformer.pt
# (in the repo) at the end of every run. The original is backed up on G: at
#   G:/backupllmfromscratch/trained_models/tiny_subtitles_transformer.pt.PRE
# Restore it after a smoke test:  cp <that> C:/.../trained_models/tiny_subtitles_transformer.pt
#
# HOW TO RUN (all knobs are env-overridable):
#   # real fresh run (30k steps, ~3-5h on the 4090)
#   bash scripts/launch_retrain_clean.sh
#
#   # smoke test (30 steps, batch 2 - confirm the pipeline + see the loss drop)
#   MAXSTEPS=30 BATCH=2 EVAL_INTERVAL=15 SAMPLE_INTERVAL=15 \
#     CHECKPOINT_INTERVAL=0 NUM_WORKERS=0 RUNNAME=smoke-1b LOGDIR=smoke \
#     bash scripts/launch_retrain_clean.sh
#
#   # polish / resume a good checkpoint (LOW lr, warmup 0 - see skill)
#   LR=3e-6 WARMUP=0 MAXSTEPS=45000 RUNNAME=polish-1 LOGDIR=polish \
#     RESUME=trained_models/runs/<good-run>/checkpoint.pt \
#     bash scripts/launch_retrain_clean.sh
# =============================================================================
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Convert the git-bash /x/... path to a native Windows x:/... path (native
# python.exe gets no MSYS path translation; a /c/... arg becomes C:\c\...).
if command -v cygpath >/dev/null 2>&1; then
  here="$(cygpath -m "$here")"
fi
PY="${PYTHON:-$here/../.venv/Scripts/python.exe}"

CORPUS="${CORPUS:-G:/backupllmfromscratch/data_clean/corpus_10g_mistral_tokenized.pt}"
TOK="${TOK:-G:/backupllmfromscratch/data_clean/mistral_tokenizer}"
MAXSTEPS="${MAXSTEPS:-30000}"
WARMUP="${WARMUP:-2000}"
LR="${LR:-2e-5}"
BATCH="${BATCH:-4}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-2000}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-1000}"
NUM_WORKERS="${NUM_WORKERS:-0}"
LOGDIR="${LOGDIR:-G:/backupllmfromscratch/runs}"
RUNNAME="${RUNNAME:-french-llm-clean-1b}"
RESUME="${RESUME:-}"

echo "============================================================"
echo " French-LLM retrain  ->  run: $RUNNAME"
echo "   corpus    : $CORPUS"
echo "   tokenizer : $TOK"
echo "   arch      : medium (18L / 16H / 1024 / 4096, block 1024)"
echo "   lr        : $LR  warmup=$WARMUP  cosine->0  over $MAXSTEPS steps"
echo "   batch     : $BATCH  workers=$NUM_WORKERS  precision=bf16  wd=0.1"
echo "   eval/$EVAL_INTERVAL  sample/$SAMPLE_INTERVAL  ckpt/$CHECKPOINT_INTERVAL"
echo "   logdir    : $LOGDIR"
[ -n "$RESUME" ] && echo "   resume    : $RESUME"
echo "============================================================"

args=(
  --pretokenized-path "$CORPUS"
  --tokenizer-path "$TOK"
  --arch-preset medium
  --batch-size "$BATCH"
  --lr "$LR" --warmup-steps "$WARMUP" --max-steps "$MAXSTEPS"
  --weight-decay 0.1
  --precision bf16
  --num-workers "$NUM_WORKERS"
  --checkpoint-interval "$CHECKPOINT_INTERVAL"
  --eval-interval "$EVAL_INTERVAL" --eval-batches 4
  --sample-interval "$SAMPLE_INTERVAL" --sample-prompt "Bonjour, "
  --sample-temperature 0.8 --sample-top-k 50 --sample-max-new-tokens 80
  --log-dir "$LOGDIR"
  --run-name "$RUNNAME"
)
[ -n "$RESUME" ] && args+=( --resume-from "$RESUME" )

"$PY" "$here/train_subtitles_transformer.py" "${args[@]}"
