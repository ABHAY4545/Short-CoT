#!/usr/bin/env bash
# GRPO runs. Uses every GPU on the box (override with NGPU=k): each step is still 64 questions x 8 attempts,
# split over the GPUs, so results do not depend on how many GPUs were used; only the wall-clock time does.
# After training, every saved checkpoint is scored on the 300 held-out validation questions (one per GPU at a time).
# The GSM8K test set is scored only once, at the end, for the checkpoint chosen on validation.
#
#   bash run_train.sh gpusmoke [STEPS] [ARGS]   # speed / memory check with the real settings (default 5 steps)
#   bash run_train.sh gpusmoke2b [STEPS] [ARGS] # speed / memory check for MiniCPM5-2B (default 3 steps)
#   bash run_train.sh final                     # main run: MiniCPM5-1B (final) + GRPO, 3 epochs. Its first 25 steps
#                                               # are the pilot: watch reward / length / accuracy and stop it if bad,
#                                               # so a good pilot costs no restart
#   bash run_train.sh pilot                     # separate 25-step run (only if settings must be tried and thrown away)
#   bash run_train.sh sft                       # second run: MiniCPM5-1B-SFT + GRPO, same settings
#   bash run_train.sh 2b                        # MiniCPM5-2B + GRPO, 1 epoch (saves at 28, 56, 84, 112) for teacher distillation
#   bash run_train.sh continue RUN EPOCHS [CHECKPOINT]
#                                            # train RUN further, up to EPOCHS in total, from its latest checkpoint
#                                            # or from CHECKPOINT (epoch ends are marked: ls runs/RUN/*/EPOCH_END)
#   bash run_train.sh val RUN                # (re)score RUN's checkpoints on validation
#   bash run_train.sh test RUN STEP          # score checkpoint STEP of RUN on the GSM8K test set (once, at the end)
#
# On an RTX 5090 with driver 580, export VLLM_ATTN=TRITON_ATTN first (FlashAttention PTX error).
set -uo pipefail
source .venv/bin/activate
mkdir -p runs results/val
ATTN_FLAG=${VLLM_ATTN:+--attn $VLLM_ATTN}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
echo "GPUs: $NGPU"

preflight() {  # GPU memory + GPU-to-GPU link check; falls back to NCCL_P2P_DISABLE=1 if the direct link is broken
  [ "$NGPU" -gt 1 ] || return 0
  timeout 180 torchrun --standalone --nproc_per_node "$NGPU" core/preflight.py && return 0
  echo "preflight failed or hung: retrying with NCCL_P2P_DISABLE=1"
  export NCCL_P2P_DISABLE=1
  timeout 180 torchrun --standalone --nproc_per_node "$NGPU" core/preflight.py && return 0
  echo "PREFLIGHT FAILED: not starting training"; exit 1
}

train() {  # train RUN MODEL [extra args]
  local run=$1 model=$2; shift 2
  preflight
  torchrun --standalone --nproc_per_node "$NGPU" grpo/train_grpo.py --model "$model" --out "runs/$run" \
    --report-to tensorboard $ATTN_FLAG "$@"
}

score_val() {  # RUN: score every checkpoint on validation, one checkpoint per GPU in parallel
  local run=$1 i=0 f
  for ck in $(ls -d runs/$run/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
    step=${ck##*-}
    f="results/val/$run/${run}_step${step}.jsonl"
    [ -f "$f" ] && [ "$(wc -l < "$f")" -ge $(( ${VAL_LIMIT:-300} * 4 )) ] && continue   # 300 questions x 4 attempts already scored
    CUDA_VISIBLE_DEVICES=$((i % NGPU)) python core/eval_baselines.py --split val --out "results/val/$run" \
      --checkpoint "${run}_step${step}=$ck" --configs "${run}_step${step}" $ATTN_FLAG ${VAL_LIMIT:+--limit $VAL_LIMIT} \
      > "runs/$run/val_step$step.log" 2>&1 &
    i=$((i + 1))
    [ $((i % NGPU)) -eq 0 ] && wait
  done
  wait
  python core/eval_baselines.py --split val --out "results/val/$run" --summarize-only
}

case "${1:-}" in
  gpusmoke)   # timing/memory check only: real settings, a few steps, no checkpoints
              train gpusmoke openbmb/MiniCPM5-1B --max-steps "${2:-5}" --save-every 100000 "${@:3}" ;;
  gpusmoke2b) # timing/memory check for MiniCPM5-2B on 80 GB GPU(s)
              train gpusmoke2b openbmb/MiniCPM5-2B --micro-batch 2 --vllm-mem 0.35 --max-steps "${2:-3}" --save-every 100000 "${@:3}" ;;
  pilot)      train pilot openbmb/MiniCPM5-1B --max-steps 25 --save-every 25 && score_val pilot ;;
  final)      train final_grpo openbmb/MiniCPM5-1B "${@:2}" && score_val final_grpo ;;
  sft)        train sft_grpo openbmb/MiniCPM5-1B-SFT "${@:2}" && score_val sft_grpo ;;
  2b)         train minicpm5_2b_grpo openbmb/MiniCPM5-2B --epochs 1 --save-every 28 --micro-batch 2 --vllm-mem 0.35 "${@:2}" && score_val minicpm5_2b_grpo ;;
  continue) # all other settings are taken from runs/RUN/run_args.json
            model=$(python -c "import json;print(json.load(open('runs/$2/run_args.json'))['model'])")
            train "$2" "$model" --epochs "$3" --resume ${4:-} && score_val "$2" ;;
  val)      score_val "$2" ;;
  test)     python core/eval_baselines.py --split test --out results/test_trained \
              --checkpoint "${2}_step${3}=runs/$2/checkpoint-$3" --configs "${2}_step${3}" $ATTN_FLAG ;;
  *) sed -n 2,17p "$0"; exit 1 ;;
esac
