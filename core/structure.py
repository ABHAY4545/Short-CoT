"""Reasoning structure on the GSM8K test set: base vs checkpoints (same 1,319 questions x 4).

Per answer, inside the thinking part:
  check      verifies the result (check / verify / double-check / plug back / confirm / "let's see if")
  restate    restates the question's quantities before computing ("We are given", "Given:", "We know")
  hesit      hesitation words per answer (wait / hmm / actually / alternatively / ...), as in the evaluation
  repeat     share of repeated long lines
Rates are over correct answers, plus over wrong answers on the "easy" questions (base finished all 4 attempts).
Usage: python structure.py
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import glob, json, re, statistics as st

CHECK = re.compile(r"\b(let me (double[- ])?check|double[- ]check|verify|verif(y|ied|ication)|check:|checking|plug(ging)? (it |this )?back|confirm|sanity check|let'?s see if)\b", re.I)
RESTATE = re.compile(r"^(we are given|given:|we know|we have:|the problem (says|states)|question:)", re.I | re.M)
FILES = ["results/base_test/final_think.jsonl"] + sorted(glob.glob("results/test_trained/final_grpo_step*.jsonl"),
         key=lambda f: int(re.search(r"step(\d+)", f)[1])) + sorted(glob.glob("results/test_trained/epoch3_step*.jsonl"))


def think(o):
    return o.split("</think>")[0]


data = {f: [json.loads(l) for l in open(f)] for f in FILES}
base = data[FILES[0]]
byq = {}
for r in base:
    byq.setdefault(r["idx"], []).append(r)
easy = {i for i, v in byq.items() if all(x["finished"] for x in v)}
print(f"{'model':>12} {'acc':>6} {'tokens':>7} | correct answers: {'check':>6} {'restate':>8} {'hesit':>6} {'repeat':>7} | easy wrong: {'n':>4} {'check':>6}")
for f, rows in data.items():
    name = "base" if "base_test" in f else ("e3 " if "epoch3" in f else "") + "step " + re.search(r"step(\d+)", f)[1]
    ok = [r for r in rows if r["correct"]]
    ew = [r for r in rows if not r["correct"] and r["idx"] in easy and r["finished"]]
    rate = lambda rs, rx: sum(bool(rx.search(think(r["output"]))) for r in rs) / max(len(rs), 1)
    print(f"{name:>12} {sum(r['correct'] for r in rows)/len(rows):>6.1%} {st.mean(r['tokens'] for r in rows):>7.0f} | "
          f"{'':>16}{rate(ok, CHECK):>6.0%} {rate(ok, RESTATE):>8.0%} {st.mean(r['hesitations'] for r in ok):>6.1f} "
          f"{st.mean(r['repeat_ratio'] for r in ok):>7.1%} | {'':>11}{len(ew):>4} {rate(ew, CHECK):>6.0%}")
