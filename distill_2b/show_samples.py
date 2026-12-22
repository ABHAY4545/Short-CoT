"""Print clean, copy-pasteable vertical Question -> Answer blocks from any val/test JSONL.

Usage:
    python distill_2b/show_samples.py results/val/distill_2b/exp2_onpolicy.jsonl --n 5
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", help="Eval JSONL file")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--only", choices=["all", "wrong", "right"], default="all")
    args = ap.parse_args()

    qmap = {r["idx"]: r["question"] for r in (json.loads(l) for l in open(ROOT / "data" / "val.jsonl"))}
    rows = [json.loads(l) for l in open(args.jsonl)]
    if args.only == "wrong":
        rows = [r for r in rows if not r["correct"]]
    elif args.only == "right":
        rows = [r for r in rows if r["correct"]]

    tkey = next(k for k in ("output", "text", "completion", "response") if k in rows[0])
    seen, shown = set(), 0
    for r in rows:
        if r["idx"] in seen:
            continue
        seen.add(r["idx"])
        shown += 1
        print("=" * 72)
        print(f"[idx={r['idx']} | correct={r['correct']} | tokens={r['tokens']} | gold={r['gold']}]")
        print("\nQUESTION:")
        print(qmap.get(r["idx"], r.get("question", "")))
        print("\nANSWER:")
        print(r[tkey].strip())
        print()
        if shown >= args.n:
            break


if __name__ == "__main__":
    main()
