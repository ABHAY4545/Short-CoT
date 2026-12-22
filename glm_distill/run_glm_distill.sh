#!/usr/bin/env bash
# GLM off-policy distillation, whole GPU part in one command (2 GPUs). Logs "GLM ..." lines to runs/glm_distill.log.
#   0. pre-checks (fail in seconds, not after an hour)
#   1. fine-tune epoch 3 on data/glm_sft.jsonl: 2 epochs, lr 1e-5, answer-only loss, checkpoint after each epoch
#   2. both checkpoints (+ epoch 3) on the 300 held-out questions -> pick one by the pre-set rule (pick_checkpoint.py)
#   3. the pick on the GSM8K test set -> pre-set acceptance rule vs epoch 3 (core/compare_distill.py); Elena check
#   4. UPLOAD=1 only: push the picked model + logs to a PRIVATE Hugging Face repo
# Usage (on the box, from /workspace/mc):  tmux new -s glm 'bash glm_distill/run_glm_distill.sh'
set -uo pipefail
cd "${MC:-/workspace/mc}"
source .venv/bin/activate
LOG=runs/glm_distill.log
W=runs/glm
mkdir -p "$W" results/val_glm results/test_trained
exec > >(tee -a "$LOG") 2>&1
echo "GLM start $(date -u +%H:%M:%S)"

# --- 0. pre-checks ---
START=runs/epoch3/checkpoint-52
if [ ! -f "$START/config.json" ]; then
  START=runs/epoch3_hf
  [ -f "$START/config.json" ] || hf download MrFearless45/minicpm5-1b-grpo-epoch3 --local-dir "$START" >/dev/null \
    || { echo "GLM ERROR no epoch-3 model (run 'hf auth login' first)"; exit 1; }
fi
REF=results/test_trained/epoch3_step52.jsonl
if [ ! -f "$REF" ] || ! ls results/base_test/*.jsonl >/dev/null 2>&1; then
  hf download MrFearless45/minicpm5-grpo-run-data --repo-type dataset --local-dir /tmp/rd >/dev/null \
    && tar -xzf /tmp/rd/run_data.tar.gz -C /tmp/rd && cp -rn /tmp/rd/results/. results/ \
    || { echo "GLM ERROR cannot fetch epoch-3 test results"; exit 1; }
fi
[ "$(wc -l < "$REF")" -eq 5276 ] || { echo "GLM ERROR $REF is not 1319x4"; exit 1; }
ls results/base_test/*.jsonl >/dev/null 2>&1 || { echo "GLM ERROR results/base_test missing (easy/hard split)"; exit 1; }
[ "$(wc -l < data/glm_sft.jsonl)" -eq 4195 ] || { echo "GLM ERROR data/glm_sft.jsonl is not the 4,195-example file"; exit 1; }
[ "$(wc -l < data/val.jsonl)" -eq 300 ] || { echo "GLM ERROR data/val.jsonl"; exit 1; }
[ "$(nvidia-smi -L | wc -l)" -ge 2 ] || { echo "GLM ERROR needs 2 GPUs"; exit 1; }
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GLM ERROR GPUs busy"; exit 1; }
python -c "import trl, vllm, sys; sys.path[:0]=['core','self_distill']; import sft_distill, compare_distill, eval_baselines" \
  || { echo "GLM ERROR imports"; exit 1; }
echo "GLM model $START; $(wc -l < data/glm_sft.jsonl) training examples"

# --- 1. fine-tune ---
if [ ! -f "$W/sft/final/config.json" ]; then
  torchrun --standalone --nproc_per_node 2 core/sft_distill.py --model "$START" --data data/glm_sft.jsonl \
    --out "$W/sft" --lr 1e-5 --epochs 2 --save-each-epoch > "$W/sft.log" 2>&1
  rc=$?; grep "^\[sft\]" "$W/sft.log"
  echo "GLM loss first/last: $(grep -o "'loss': '[0-9.]*'" "$W/sft.log" | sed -n '1p;$p' | tr '\n' ' ')"
  echo "GLM SFT_EXIT $rc $(date -u +%H:%M:%S)"
  [ $rc -eq 0 ] || exit $rc
fi
CK=($(ls -d "$W"/sft/checkpoint-* | sort -t- -k2 -n))
[ "${#CK[@]}" -eq 2 ] || { echo "GLM ERROR expected 2 epoch checkpoints, found ${#CK[@]}"; exit 1; }
E1=${CK[0]}; E2=${CK[1]}
echo "GLM checkpoints e1=$E1 e2=$E2"

# --- 2. held-out choice ---
ev() {  # ev GPU NAME PATH SPLIT OUTDIR
  CUDA_VISIBLE_DEVICES=$1 python core/eval_baselines.py --split "$4" --out "$5" --checkpoint "$2=$3" --configs "$2" \
    > "$W/eval_$2_$4.log" 2>&1
}
pids=""
ev 0 e1 "$E1" val results/val_glm & pids="$pids $!"
ev 1 e2 "$E2" val results/val_glm & pids="$pids $!"
wait $pids  # not a bare wait: in bash >= 5.1 that also waits for the log's tee, which never exits
ev 0 epoch3 "$START" val results/val_glm
for f in e1 e2 epoch3; do [ -f results/val_glm/$f.jsonl ] || { echo "GLM ERROR held-out eval $f (see $W/eval_${f}_val.log)"; exit 1; }; done
python glm_distill/pick_checkpoint.py results/val_glm/e1.jsonl results/val_glm/e2.jsonl results/val_glm/epoch3.jsonl \
  | sed 's/^/GLM /'
PICK=$(python glm_distill/pick_checkpoint.py results/val_glm/e1.jsonl results/val_glm/e2.jsonl | awk '/^PICK/{print $2}')
[ "$PICK" = e1 ] && CHOSEN=$E1 || CHOSEN=$E2
echo "GLM chosen $PICK = $CHOSEN $(date -u +%H:%M:%S)"

# --- 3. test set + acceptance rule + Elena ---
pids=""
ev 0 glm "$CHOSEN" test results/test_trained & pids="$pids $!"
(CUDA_VISIBLE_DEVICES=1 python core/stress_test.py "$START" "$CHOSEN" 2>/dev/null | grep "^ELENA" > "$W/elena.txt") & pids="$pids $!"
wait $pids
[ -f results/test_trained/glm.jsonl ] || { echo "GLM ERROR test eval (see $W/eval_glm_test.log)"; exit 1; }
echo "GLM TEST_DONE $(date -u +%H:%M:%S)"
python core/compare_distill.py "$REF" results/test_trained/glm.jsonl | sed 's/^/GLM /'
sed 's/^/GLM /' "$W/elena.txt"

# --- 4. optional private upload ---
if [ "${UPLOAD:-0}" = 1 ]; then
  cp "$LOG" "$W/sft.log" "$CHOSEN/" 2>/dev/null
  hf upload MrFearless45/minicpm5-1b-epoch3-glm-distill "$CHOSEN" . --private >/dev/null \
    && echo "GLM uploaded (private) MrFearless45/minicpm5-1b-epoch3-glm-distill" || echo "GLM upload FAILED (model is still in $CHOSEN)"
fi
echo "GLM done $(date -u +%H:%M:%S)"
