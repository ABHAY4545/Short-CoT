#!/usr/bin/env bash
# Peer-model comparison on GSM8K test (1,319 questions x 4 attempts, 4,096-token cap).
# Runs the 7 configs not already in results/gpu/baselines:
#   sft_nothink, MiniCPM5-2B, Qwen3.5-0.8B, Qwen3.5-2B, Qwen3-1.7B, Gemma 4 E2B, R1-Distill-1.5B
# Usage (on the GPU box, after `bash setup_gpu.sh`):
#   tmux new -s cmp 'bash run_comparison.sh 2>&1 | tee results/compare.log'
set -uo pipefail
source .venv/bin/activate
mkdir -p results

echo "=== 1/3 smoke test: 20 questions x 1 attempt per config ==="
rm -rf results/smoke
python core/eval_baselines.py --configs compare --limit 20 --samples 1 --out results/smoke

echo "=== 2/3 sanity check of the smoke outputs ==="
python - <<'PY'
import json, glob, os
bad = []
for f in sorted(glob.glob("results/smoke/*.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    name = os.path.basename(f)[:-6]
    acc = sum(r["correct"] for r in rows) / len(rows)
    fin = sum(r["finished"] for r in rows) / len(rows)
    think = sum(bool(r["closed_think"]) and (r["think_tokens"] or 0) > 20 for r in rows) / len(rows)
    print(f"{name:18s} n={len(rows):3d} acc={acc:5.0%} finished={fin:5.0%} thinking_split_ok={think:5.0%}")
    if acc < 0.3:
        bad.append(name)
        print("   sample output tail:", repr(rows[0]["output"][-300:]))
if bad:
    print("\n!!! low accuracy in smoke test (check prompt/parsing):", bad)
PY

echo "=== 3/3 full run ==="
python core/eval_baselines.py --configs compare
echo "=== done. Results in results/baselines/ (summary.md) ==="
