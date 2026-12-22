#!/usr/bin/env bash
# Epoch 3 as a new run from the end of epoch 2 (runs/final_grpo/checkpoint-224), with the changes agreed at step 224:
#   - data: data/train_epoch3.jsonl (grpo/build_epoch3_data.py): hard questions + replay + the 300 held-out questions
#   - reward: no bonus for being shorter inside the allowance (--bonus 0); allowance fall-off and stop line unchanged
#   - hints: from the step-224 hint state, one level less (--hint-shift 1), never a step stating the answer
# Everything else as in runs/final_grpo (64 questions x 8 per step, lr 1e-6 with 5 warm-up steps, 2 GPUs, same memory).
# Afterwards the epoch-end checkpoint is scored on the GSM8K test set.
#   bash epoch3.sh            (stops the old-recipe training in tmux "train" first)
set -uo pipefail
cd /workspace/mc
source .venv/bin/activate
LOG=runs/epoch3.log
START=runs/final_grpo/checkpoint-224
exec > >(tee -a "$LOG") 2>&1
echo "EPOCH3 start $(date -u +%H:%M:%S)"

[ -f "$START/EPOCH_END" ] && [ -f "$START/hint_state.json" ] || { echo "EPOCH3 ERROR missing $START"; exit 1; }
[ "$(wc -l < data/train_epoch3.jsonl)" -eq 3367 ] || { echo "EPOCH3 ERROR data/train_epoch3.jsonl size"; exit 1; }
python -c "import hints, train_grpo; assert hasattr(hints, 'states_gold')" || { echo "EPOCH3 ERROR code not updated"; exit 1; }

tmux kill-session -t train 2>/dev/null && echo "EPOCH3 stopped old-recipe training $(date -u +%H:%M:%S)"
for i in $(seq 1 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
left=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')
[ -n "$left" ] && { echo "EPOCH3 killing leftover GPU processes $left"; kill -9 $left; sleep 5; }

torchrun --standalone --nproc_per_node 2 grpo/train_grpo.py --model "$START" --out runs/epoch3 \
  --train-file data/train_epoch3.jsonl --hint-state "$START/hint_state.json" --hint-shift 1 --mask-gold-hints \
  --bonus 0 --epochs 1 --vllm-mem 0.3 --micro-batch 2 --save-every 25 --report-to tensorboard
rc=$?
echo "EPOCH3 TRAIN_EXIT $rc $(date -u +%H:%M:%S)"
[ $rc -eq 0 ] || exit $rc

ck=$(ls -d runs/epoch3/checkpoint-* | sort -t- -k2 -n | tail -1); step=${ck##*-}
echo "EPOCH3 scoring $ck on test $(date -u +%H:%M:%S)"
CUDA_VISIBLE_DEVICES=0 python core/eval_baselines.py --split test --out results/test_trained \
  --checkpoint "epoch3_step${step}=$ck" --configs "epoch3_step${step}" > runs/epoch3/test_step$step.log 2>&1
echo "EPOCH3 TEST_DONE $? epoch3_step$step $(date -u +%H:%M:%S)"
