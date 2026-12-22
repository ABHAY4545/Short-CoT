"""Acceptance check for the self-distilled model against epoch 3, on the GSM8K test set (1,319 x 4).

The rule was fixed BEFORE the run (no tuning on the test set afterwards):
  ACCEPT if all hold
    1. accuracy not worse: 95% paired-bootstrap CI of (distilled - epoch 3) has lower bound > -1 point
    2. easy questions (base model finished all 4 attempts) not worse: point estimate >= 0
    3. mean tokens rise by at most 25%
Also reported (not part of the rule): hard questions, tokens on wrong answers, unfinished share, check rate.
Usage: python compare_distill.py results/test_trained/epoch3_step52.jsonl results/test_trained/distill.jsonl
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from select_distill import structure


def load(p):
    byq = defaultdict(list)
    for l in open(p):
        r = json.loads(l)
        byq[r["idx"]].append(r)
    return byq


def acc(byq, qs):
    return statistics.mean(statistics.mean(x["correct"] for x in byq[i]) for i in qs)


def boot(a, b, qs, n=2000):
    qs = list(qs)
    da = {i: statistics.mean(x["correct"] for x in a[i]) for i in qs}
    db = {i: statistics.mean(x["correct"] for x in b[i]) for i in qs}
    rng = random.Random(0)
    ds = sorted(statistics.mean(db[i] - da[i] for i in (rng.choice(qs) for _ in qs)) for _ in range(n))
    return statistics.mean(db[i] - da[i] for i in qs), ds[int(0.025 * n)], ds[int(0.975 * n)]


def main():
    base_p, new_p = sys.argv[1], sys.argv[2]
    a, b = load(base_p), load(new_p)
    qs = sorted(set(a) & set(b))
    assert len(qs) == 1319, f"expected 1319 shared questions, got {len(qs)}"
    here = ROOT
    bfile = next((here / "results").glob("base_test/*.jsonl"), None) or next(here.glob("archive/box_snapshot/results/base_test/*.jsonl"))
    base = load(bfile)
    easy = [i for i in qs if all(x["finished"] for x in base[i])]
    hard = [i for i in qs if i not in set(easy)]

    def tok(byq, f=lambda x: True):
        v = [x["tokens"] for i in qs for x in byq[i] if f(x)]
        return statistics.mean(v) if v else 0

    d, lo, hi = boot(a, b, qs)
    de, elo, ehi = boot(a, b, easy)
    dh, hlo, hhi = boot(a, b, hard)
    ta, tb = tok(a), tok(b)
    wa, wb = tok(a, lambda x: not x["correct"]), tok(b, lambda x: not x["correct"])
    unf = lambda byq: statistics.mean(not x["finished"] for i in qs for x in byq[i])
    chk = lambda byq: statistics.mean(structure(x["output"])["check"] for i in qs for x in byq[i] if x["correct"])

    print(f"{'':22}{'epoch 3':>10}{'distilled':>11}{'diff (95% CI)':>28}")
    print(f"{'accuracy':22}{acc(a, qs):10.1%}{acc(b, qs):11.1%}   {d:+.1%} ({lo:+.1%} to {hi:+.1%})")
    print(f"{'  easy (' + str(len(easy)) + ')':22}{acc(a, easy):10.1%}{acc(b, easy):11.1%}   {de:+.1%} ({elo:+.1%} to {ehi:+.1%})")
    print(f"{'  hard (' + str(len(hard)) + ')':22}{acc(a, hard):10.1%}{acc(b, hard):11.1%}   {dh:+.1%} ({hlo:+.1%} to {hhi:+.1%})")
    print(f"{'mean tokens':22}{ta:10.0f}{tb:11.0f}   {tb / ta - 1:+.0%}")
    print(f"{'tokens, wrong answers':22}{wa:10.0f}{wb:11.0f}   {wb / wa - 1:+.0%}")
    print(f"{'unfinished':22}{unf(a):10.1%}{unf(b):11.1%}")
    print(f"{'check in correct':22}{chk(a):10.0%}{chk(b):11.0%}")
    rules = [("accuracy CI lower bound > -1 point", lo > -0.01), ("easy questions not worse", de >= 0),
             ("tokens up at most 25%", tb <= 1.25 * ta)]
    for name, ok in rules:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print("ACCEPT" if all(ok for _, ok in rules) else "REJECT: keep epoch 3")


if __name__ == "__main__":
    main()
