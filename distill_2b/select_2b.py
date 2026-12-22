"""Select clean, concise 2B teacher traces for off-policy SFT (reusing self_distill/select_distill.py)."""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import argparse
import json
from select_distill import report, select


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", help="Input samples JSONL from gen_distill.py")
    ap.add_argument("out", help="Output selected JSONL for core/sft_distill.py")
    ap.add_argument("--keep-stable", type=float, default=1.0, help="Fraction of stable questions to keep (default 1.0)")
    ap.add_argument("--hard-traces", type=int, default=2, help="Max traces per hard question")
    ap.add_argument("--opd-out", default=None, help="Optional: write filtered train JSONL for OPD (questions where 2B got >=min-correct plain attempts right)")
    ap.add_argument("--min-correct", type=int, default=3, help="Minimum plain correct attempts out of samples for --opd-out (default 3)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.samples)]
    picked = select(rows, keep_stable=args.keep_stable, hard_traces=args.hard_traces)
    report(rows, picked)
    with open(args.out, "w") as f:
        for p in picked:
            f.write(json.dumps(p) + "\n")
    print(f"-> {args.out}")

    if args.opd_out:
        from collections import defaultdict
        plain = defaultdict(list)
        for r in rows:
            if not r.get("hinted"):
                plain[r["idx"]].append(r)
        good_idx = {idx for idx, rs in plain.items() if sum(bool(r["correct"]) for r in rs) >= args.min_correct}
        kept = 0
        with open(args.opd_out, "w") as out_f:
            for line in open(ROOT / "data" / "train.jsonl"):
                r = json.loads(line)
                if r["idx"] in good_idx:
                    out_f.write(line)
                    kept += 1
        print(f"[opd filter] {kept}/{len(plain)} questions kept (>= {args.min_correct} plain correct) -> {args.opd_out}")


if __name__ == "__main__":
    main()
