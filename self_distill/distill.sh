#!/usr/bin/env bash
# Self-distillation (RFT / STaR with rationalization) from epoch 3. One command, logs "DISTILL ..." lines to runs/distill.log.
#   1. sample: epoch 3 answers every training question (7,173 + 300 held-out) 8x; questions with no usable trace get
#      8 hinted retries (self_distill/gen_distill.py), one shard per GPU
#   2. select one well-structured correct trace per question (self_distill/select_distill.py)
#   3. fine-tune epoch 3 on them, answer-only loss, 1 epoch, lr 2e-6 (core/sft_distill.py, 2 GPUs)
#   4. score on the GSM8K test set, apply the pre-set acceptance rule (core/compare_distill.py), Elena check
#      bash distill.sh
set -uo pipefail
cd /workspace/mc
source .venv/bin/activate
LOG=runs/distill.log
mkdir -p runs/distill
exec > >(tee -a "$LOG") 2>&1
echo "DISTILL start $(date -u +%H:%M:%S)"

# --- pre-checks: fail in seconds, not after an hour ---
START=runs/epoch3/checkpoint-52
if [ ! -f "$START/config.json" ]; then
  START=runs/epoch3_hf
  [ -f "$START/config.json" ] || hf download MrFearless45/minicpm5-1b-grpo-epoch3 --local-dir "$START" >/dev/null \
    || { echo "DISTILL ERROR no epoch-3 model (run 'hf auth login' first)"; exit 1; }
fi
REF=results/test_trained/epoch3_step52.jsonl
if [ ! -f "$REF" ]; then
  hf download MrFearless45/minicpm5-grpo-run-data --repo-type dataset --local-dir /tmp/rd >/dev/null \
    && tar -xzf /tmp/rd/run_data.tar.gz -C /tmp/rd && mkdir -p results && cp -rn /tmp/rd/results/. results/ \
    || { echo "DISTILL ERROR cannot fetch epoch-3 test results"; exit 1; }
fi
[ "$(wc -l < "$REF")" -eq 5276 ] || { echo "DISTILL ERROR $REF is not 1319x4"; exit 1; }
[ "$(cat data/train.jsonl data/val.jsonl | wc -l)" -eq 7473 ] || { echo "DISTILL ERROR data"; exit 1; }
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "DISTILL ERROR GPUs busy"; exit 1; }
python -c "import trl, vllm, gen_distill, select_distill, sft_distill, compare_distill" || { echo "DISTILL ERROR imports"; exit 1; }
echo "DISTILL model $START"

# --- 1. sample ---
if [ ! -f runs/distill/samples.jsonl ]; then
  pids=""
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g python self_distill/gen_distill.py --model "$START" --shard $g/2 --out runs/distill/s$g.jsonl \
      > runs/distill/gen$g.log 2>&1 &
    pids="$pids $!"
  done
  wait $pids  # not a bare wait: in bash >= 5.1 that also waits for the log's tee, which never exits
  grep -h "^\[shard" runs/distill/gen*.log
  [ -f runs/distill/s0.jsonl ] && [ -f runs/distill/s1.jsonl ] || { echo "DISTILL ERROR sampling (see runs/distill/gen*.log)"; exit 1; }
  cat runs/distill/s0.jsonl runs/distill/s1.jsonl > runs/distill/samples.jsonl
fi
echo "DISTILL sampled $(wc -l < runs/distill/samples.jsonl) attempts $(date -u +%H:%M:%S)"

# --- 2. select ---
python self_distill/select_distill.py runs/distill/samples.jsonl runs/distill/selected.jsonl | sed 's/^/DISTILL select: /'

# --- 3. fine-tune ---
torchrun --standalone --nproc_per_node 2 core/sft_distill.py --model "$START" --data runs/distill/selected.jsonl \
  --out runs/distill_sft > runs/distill/sft.log 2>&1
rc=$?; grep "^\[sft\]" runs/distill/sft.log; grep -o "'loss': '[0-9.]*'" runs/distill/sft.log | sed -n '1p;$p' | tr '\n' ' '; echo
echo "DISTILL SFT_EXIT $rc $(date -u +%H:%M:%S)"
[ $rc -eq 0 ] || exit $rc

# --- 4. test + acceptance rule + Elena ---
CUDA_VISIBLE_DEVICES=0 python core/eval_baselines.py --split test --out results/test_trained \
  --checkpoint "distill=runs/distill_sft/final" --configs distill > runs/distill/test.log 2>&1
echo "DISTILL TEST_DONE $? $(date -u +%H:%M:%S)"
python core/compare_distill.py "$REF" results/test_trained/distill.jsonl | sed 's/^/DISTILL /'
CUDA_VISIBLE_DEVICES=0 python core/elena_check.py "$START" runs/distill_sft/final 2>/dev/null | grep "^ELENA" | sed 's/^/DISTILL /'
echo "DISTILL done $(date -u +%H:%M:%S)"
