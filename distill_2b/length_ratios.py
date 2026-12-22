"""Print detailed length-ratio breakdown (<=1x, <=2x, <=3x, <=4x, <=5x ref_tokens) for any eval JSONL folder.

Usage:
    python distill_2b/val_ratios.py results/val/minicpm5_2b_grpo
"""
import json
import statistics
import sys
from pathlib import Path


def summarize(path: Path):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    if not n:
        return None
    acc = sum(r["correct"] for r in rows) / n
    toks = [r["tokens"] for r in rows]
    ratios = [r["tokens"] / max(r["ref_tokens"], 1) for r in rows]
    w = {k: sum(r["correct"] and r["tokens"] <= k * r["ref_tokens"] for r in rows) / n for k in (1, 2, 3, 4, 5)}
    unfin = sum(not r.get("finished", True) for r in rows) / n
    return dict(
        name=path.stem, n=n, acc=acc, unfin=unfin,
        mean_tok=statistics.mean(toks), med_tok=statistics.median(toks),
        med_ratio=statistics.median(ratios), w=w,
    )


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/val/minicpm5_2b_grpo")
    files = sorted(p for p in d.glob("*.jsonl") if p.name != "summary.jsonl")
    if not files:
        print(f"No .jsonl files yet in {d}")
        return
    print(f"{'model':28} {'n':>5} {'acc':>6} {'unfin':>6} {'mean':>6} {'med':>5} {'med/ref':>7}  {'<=1x':>6} {'<=2x':>6} {'<=3x':>6} {'<=4x':>6} {'<=5x':>6}")
    print("-" * 112)
    for p in files:
        s = summarize(p)
        if not s:
            continue
        w = s["w"]
        print(f"{s['name']:28} {s['n']:5d} {s['acc']:6.1%} {s['unfin']:6.1%} {s['mean_tok']:6.0f} {s['med_tok']:5.0f} "
              f"{s['med_ratio']:6.2f}x  {w[1]:6.1%} {w[2]:6.1%} {w[3]:6.1%} {w[4]:6.1%} {w[5]:6.1%}")


if __name__ == "__main__":
    main()
