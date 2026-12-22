"""Epoch-3 training mix, from how each question did in epochs 1 and 2 of runs/final_grpo.

The point of epoch 3 is the questions the model still finds hard; solved questions are kept in a smaller share as
replay, so the model keeps what it can already do (no KL term in this run: replay is the anchor).

    epoch-2 result (correct of 8)                      kept
    0 - 6                                              all
    7                                                  half
    8, but not 8/8 in epoch 1 (recently learned)       half
    8 in both epochs (solved and stable: replay)       15%
    + the 300 held-out questions (never trained on)    all

Epoch-2 counts include hinted attempts; hints.py sets the next hint from them.
Writes data/train_epoch3.jsonl (same row format as data/train.jsonl). Deterministic (seed 0).
Usage (on the box, needs the completion logs):  python build_epoch3_data.py [--run runs/final_grpo]
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import argparse
import glob
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

HERE = ROOT
STEPS_PER_EPOCH = 112
HINT = "\n\nThe solution starts like this:"
INSTR = "\nPut the final answer after 'Answer:'."
KEEP = {"0-6": 1.0, "7": 0.5, "8 new": 0.5, "8 stable": 0.15}


def question_of(prompt) -> str:
    p = prompt if isinstance(prompt, str) else list(prompt)[0]["content"]
    return p.split(HINT)[0].replace(INSTR, "").strip()


def counts_by_epoch(run: Path):
    """{epoch: {question text: correct of 8}} from the per-step completion logs."""
    out = defaultdict(lambda: defaultdict(int))
    for f in sorted(glob.glob(str(run / "completions" / "*.parquet"))):
        step = int(re.search(r"(\d+)\.parquet", f)[1])
        if step > 2 * STEPS_PER_EPOCH:
            continue
        ep = (step - 1) // STEPS_PER_EPOCH + 1
        d = pd.read_parquet(f, columns=["prompt", "reward_fn"])
        for p, r in zip(d["prompt"], d["reward_fn"]):
            out[ep][question_of(p)] += int(r > 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/final_grpo")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train = [json.loads(l) for l in open(HERE / "data" / "train.jsonl")]
    val = [json.loads(l) for l in open(HERE / "data" / "val.jsonl")]
    by_q = {r["question"].strip(): r for r in train}
    c = counts_by_epoch(Path(args.run))
    e1, e2 = c[1], c[2]
    missing = [q for q in by_q if q not in e2]
    unknown = [q for q in e2 if q not in by_q]
    print(f"epoch-1 questions {len(e1)}, epoch-2 {len(e2)}, train {len(by_q)}; "
          f"train questions missing from epoch 2: {len(missing)}, logged but not in train: {len(unknown)}")
    if len(missing) > 20 or unknown:
        raise SystemExit("question matching failed: check the HINT / INSTR strings")

    def bucket(q):
        n2 = e2.get(q)
        if n2 is None:
            return "0-6"            # not seen in epoch 2 (should not happen): keep it
        if n2 <= 6:
            return "0-6"
        if n2 == 7:
            return "7"
        return "8 stable" if e1.get(q) == 8 else "8 new"

    rng = random.Random(args.seed)
    groups = defaultdict(list)
    for q, r in by_q.items():
        groups[bucket(q)].append(r)
    rows = []
    print(f"{'bucket':>10} {'questions':>10} {'kept':>6}")
    for b, share in KEEP.items():
        g = sorted(groups[b], key=lambda r: r["idx"])
        k = round(len(g) * share)
        rows += rng.sample(g, k)
        print(f"{b:>10} {len(g):>10} {k:>6}")
    rows += val
    print(f"{'held-out':>10} {len(val):>10} {len(val):>6}")
    assert len({r["idx"] for r in rows}) == len(rows), "duplicate question"
    rows.sort(key=lambda r: r["idx"])
    with open(HERE / "data" / "train_epoch3.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"total {len(rows)} questions = {len(rows) / (len(train) + len(val)):.0%} of all; "
          f"{len(rows) // 64} steps of 64 -> data/train_epoch3.jsonl")
    print("epoch-2 correct-count histogram (train):", dict(sorted(Counter(e2.values()).items())))


if __name__ == "__main__":
    main()
