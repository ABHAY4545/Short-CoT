"""Conclusions from the GSM8K test-set baselines (results/gpu/baselines). No GPU needed."""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import json, re, statistics as st
from pathlib import Path
from transformers import AutoTokenizer
from datasets import load_dataset

B = ROOT / "results" / "gpu" / "baselines"
CFG = ["sft_think", "final_think", "final_nothink"]
tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-1B")
ds = load_dataset("openai/gsm8k", "main", split="test")
ref_len = [len(tok.encode(x["answer"], add_special_tokens=False)) for x in ds]

def first_gold_pos(r):
    """Token position where the gold answer first appears in the thinking (None if never)."""
    think = r["output"].split("</think>")[0]
    m = re.search(r"(?<![\d.])" + re.escape(r["gold"]) + r"(?![\d])", think.replace(",", ""))
    if not m: return None
    # map char offset (in comma-stripped text) back roughly: count tokens of the prefix
    return len(tok.encode(think.replace(",", "")[: m.end()], add_special_tokens=False))

def pct(a, b): return f"{100*a/b:.1f}%"

print(f"GSM8K reference solutions: median {st.median(ref_len)} tokens, max {max(ref_len)}\n")
for c in CFG:
    rows = [json.loads(l) for l in open(B / f"{c}.jsonl")]
    n = len(rows); t = [r["tokens"] for r in rows]
    print(f"=== {c}  ({n} attempts)")
    for th in (1000, 2000, 3000):
        over = [r for r in rows if r["tokens"] > th]
        print(f"  > {th} tokens: {pct(len(over), n)}   (of which still correct: {sum(r['correct'] for r in over)})")
    fin_long = [r for r in rows if r["finished"] and r["tokens"] > 3000]
    print(f"  finished but > 3000 tokens: {len(fin_long)} ({pct(len(fin_long), n)})")
    print(f"  tokens vs reference solution: median ratio {st.median(r['tokens']/ref_len[r['idx']] for r in rows):.1f}x")
    if c.endswith("think") and c != "final_nothink":
        waste, never = [], 0
        for r in rows:
            p = first_gold_pos(r)
            if p is None: never += 1; continue
            waste.append(r["tokens"] - p)
        print(f"  correct number appears in thinking: {pct(n-never, n)} of attempts")
        print(f"  tokens written AFTER it first appears: median {st.median(waste):.0f}, mean {st.mean(waste):.0f}")
        print(f"  share of all tokens spent after the answer appeared: {pct(sum(waste), sum(t))}")
    print()
