#!/usr/bin/env bash
# 2x2 Distillation Experiments on MiniCPM5-1B from concise GRPO MiniCPM5-2B:
#   1. offpolicy   : 1B -> Off-Policy SFT (on clean 2B traces)
#   2. onpolicy    : 1B -> On-Policy Distillation (OPD, reverse-KL from frozen 2B on 2B-reliable questions)
#   3. off_then_on : best Off-Policy SFT -> On-Policy Distillation (OPD)
#   4. on_then_off : best On-Policy (OPD) -> Off-Policy SFT
#   all4           : runs all 4 in order + prints side-by-side val table (with <=1x..<=5x ratios)
#
# Usage (on the 80 GB GPU box, from /workspace/mc):
#   bash distill_2b/run_2x2.sh all4 <TEACHER_CKPT> <STUDENT_CKPT>
set -euo pipefail
source .venv/bin/activate

MODE=${1:?usage: run_2x2.sh [prep|offpolicy|onpolicy|off_then_on|on_then_off|all4] TEACHER_CKPT STUDENT_CKPT}
TEACHER=${2:-runs/minicpm5_2b_grpo/checkpoint-56}
STUDENT=${3:-checkpoints/epoch3_step52_bf16}
VAL_OUT=results/val/distill_2b
mkdir -p runs/distill_2b_data runs/exp1_offpolicy runs/exp2_onpolicy runs/exp3_off_then_on runs/exp4_on_then_off "$VAL_OUT"

prep_data() {
  if [ ! -f runs/distill_2b_data/samples.jsonl ]; then
    echo "=== [PREP] Generating 2B teacher traces on data/train.jsonl (val held out) ==="
    python self_distill/gen_distill.py \
      --model "$TEACHER" --data data/train.jsonl --samples 4 \
      --out runs/distill_2b_data/samples.jsonl
  fi
  if [ ! -f runs/distill_2b_data/selected.jsonl ] || [ ! -f runs/distill_2b_data/opd_train.jsonl ]; then
    echo "=== [PREP] Selecting clean 2B traces + filtering OPD prompts (>=3/4 plain correct) ==="
    python distill_2b/select_2b.py \
      runs/distill_2b_data/samples.jsonl \
      runs/distill_2b_data/selected.jsonl \
      --keep-stable 1.0 --hard-traces 2 \
      --opd-out runs/distill_2b_data/opd_train.jsonl --min-correct 3
  fi
}

eval_ck() {
  local name=$1 path=$2
  [ -f "$VAL_OUT/${name}.jsonl" ] && [ "$(wc -l < "$VAL_OUT/${name}.jsonl")" -ge 1200 ] && return 0
  python core/eval_baselines.py --split val --out "$VAL_OUT" --checkpoint "${name}=${path}" --configs "$name"
}

run_offpolicy() {
  prep_data
  echo "=== [EXP 1] Off-Policy SFT (1B -> SFT on 2B traces) ==="
  python core/sft_distill.py \
    --model "$STUDENT" \
    --data runs/distill_2b_data/selected.jsonl \
    --out runs/exp1_offpolicy \
    --lr 5e-6 --epochs 1 --micro-batch 4
  eval_ck "exp1_offpolicy" "runs/exp1_offpolicy/final"
}

run_onpolicy() {
  prep_data
  echo "=== [EXP 2] On-Policy Distillation (1B -> OPD reverse-KL from 2B) ==="
  python distill_2b/train_opd.py \
    --student "$STUDENT" --teacher "$TEACHER" \
    --train-file runs/distill_2b_data/opd_train.jsonl \
    --out runs/exp2_onpolicy \
    --beta 1.0 --lr 2e-6 --epochs 1 --micro-batch 2 --vllm-mem 0.30 --save-every 56
  eval_ck "exp2_onpolicy" "runs/exp2_onpolicy/final"
}

run_off_then_on() {
  prep_data
  [ -d runs/exp1_offpolicy/final ] || run_offpolicy
  echo "=== [EXP 3] Off-Policy -> On-Policy (exp1 -> OPD reverse-KL from 2B) ==="
  python distill_2b/train_opd.py \
    --student runs/exp1_offpolicy/final --teacher "$TEACHER" \
    --train-file runs/distill_2b_data/opd_train.jsonl \
    --out runs/exp3_off_then_on \
    --beta 1.0 --lr 2e-6 --epochs 1 --micro-batch 2 --vllm-mem 0.30 --save-every 56
  eval_ck "exp3_off_then_on" "runs/exp3_off_then_on/final"
}

run_on_then_off() {
  prep_data
  [ -d runs/exp2_onpolicy/final ] || run_onpolicy
  echo "=== [EXP 4] On-Policy -> Off-Policy (exp2 -> SFT on 2B traces) ==="
  python core/sft_distill.py \
    --model runs/exp2_onpolicy/final \
    --data runs/distill_2b_data/selected.jsonl \
    --out runs/exp4_on_then_off \
    --lr 2e-6 --epochs 1 --micro-batch 4
  eval_ck "exp4_on_then_off" "runs/exp4_on_then_off/final"
}

# Also score the 1B starting checkpoint on val so we have an exact baseline in the table
eval_ck "student_epoch3" "$STUDENT"

case "$MODE" in
  prep)        prep_data ;;
  offpolicy)   run_offpolicy ;;
  onpolicy)    run_onpolicy ;;
  off_then_on) run_off_then_on ;;
  on_then_off) run_on_then_off ;;
  all4)        run_offpolicy; run_onpolicy; run_off_then_on; run_on_then_off ;;
  *) echo "Unknown mode: $MODE"; exit 1 ;;
esac

echo "=== Summary on held-out val ==="
python core/eval_baselines.py --split val --out "$VAL_OUT" --summarize-only
python distill_2b/length_ratios.py "$VAL_OUT"
