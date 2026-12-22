"""Self-distillation, step 2: pick ONE well-structured correct trace per training question.

Input: samples JSONL, one row per attempt: idx, question, gold, ref_tokens, hinted (bool), text (full completion),
tokens, correct (bool), finished (bool). Produced by gen_distill.py (or, for a dry run, from GRPO completion logs).

A trace is eligible only if it is correct, finished (reasoning closed, 'Answer:' given), not too long and not a loop:
    tokens <= max(5 x worked-solution length, 300)    (the GRPO allowance for a fully solved question)
    hesitation words <= 1, no repeated long lines
    one answer throughout: a trace that states two different answers on the way ("answer: $40 ... 520? Wait")
    is a flip-flop, even if it lands right, and is never selected
    hinted traces: must not refer to the hint ("the solution starts like this", "the given solution", ...) and must
    recompute every result the hint showed (each number after an '=' in the hint), so that, trained on the question
    WITHOUT the hint, the trace has no step that pulls a number from nowhere
Among eligible traces, the highest structure score wins; ties go to the shorter trace:
    +2   a final check that recomputes (check / verify / double-check / plug back ...)
    +1   the check re-reads the question (catches misreadings, the main error on easy questions)
    +0.5 intermediate values written as separate equations (>= 2 lines with '=')
    -0.5 per hesitation word
Questions with no eligible trace are left out (no fake examples).
Usage: python select_distill.py SAMPLES.jsonl OUT.jsonl
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import json
import random
import re
import sys
from collections import defaultdict

from grading import HESITATION, normalize, repeated_line_ratio, split_think

CHECK = re.compile(r"\b(let me (double[- ])?check|double[- ]check|verify|verif(y|ied|ication)|check:|checking|"
                   r"plug(ging)? (it |this |them )?back|confirm|sanity check|let'?s see if)\b", re.I)
REREAD = re.compile(r"\b(re-?read|the question (asks|says|states|wants)|the problem (asks|says|states)|"
                    r"question asks|asked for|what is asked)\b", re.I)
HINT_REF = re.compile(r"(solution starts like this|the (given|provided|partial) solution|the hint|as (shown|given) in "
                      r"the solution|the solution (says|states|shows|gives))", re.I)
EQ_LINE = re.compile(r"^.*\d.*=.*\d.*$", re.M)
STATED = re.compile(r"(?:answer|result)\s*(?:is|would be|should be|=|:)?\s*:?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", re.I)


def quotes_question(tail: str, question: str) -> bool:
    """The check quotes a piece of the question (>= 30 characters), i.e. it went back to the text."""
    q = " ".join(question.split())
    t = " ".join(tail.split())
    return any(q[i:i + 30] in t for i in range(0, max(len(q) - 30, 0) + 1, 10))


def structure(text: str, question: str = "") -> dict:
    think, ans, closed = split_think(text)
    m = CHECK.search(think)
    tail = think[m.start():] if m else ""
    return dict(
        closed=closed and "answer" in ans.lower(),
        check=bool(m),
        reread=bool(m and (REREAD.search(tail) or (question and quotes_question(tail, question)))),
        eq_lines=len(EQ_LINE.findall(think)),
        hesit=len(HESITATION.findall(think)),
        repeat=repeated_line_ratio(think),
        hint_ref=bool(HINT_REF.search(think)),
        answers={normalize(a) for a in STATED.findall(think)} - {None},
    )


def hint_results(hint: str) -> set:
    """Numbers the hint computed: whatever follows an '=' in its lines."""
    return {normalize(m) for m in re.findall(r"=\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", hint)} - {None}


def recomputes_hint(text: str, hint: str) -> bool:
    think = split_think(text)[0]
    found = {normalize(m) for m in re.findall(r"-?\d[\d,]*(?:\.\d+)?", think)} - {None}
    return hint_results(hint) <= found


def eligible(r: dict, s: dict) -> bool:
    if r.get("hinted") and not recomputes_hint(r["text"], r.get("hint", "")):
        return False
    return (r["correct"] and r.get("finished", True) and s["closed"]
            and r["tokens"] <= max(5 * r["ref_tokens"], 300)
            and s["hesit"] <= 1 and s["repeat"] == 0
            and len(s["answers"]) <= 1
            and not (r.get("hinted") and s["hint_ref"]))


def score(s: dict) -> float:
    return 2 * s["check"] + 1 * s["reread"] + 0.5 * (s["eq_lines"] >= 2) - 0.5 * s["hesit"]


# Difficulty-aware mix (DART-Math, Tong et al. 2024: plain rejection sampling over-represents easy questions).
# Buckets come from the PLAIN (unhinted) attempts at each question:
#   stable  all attempts correct AND all eligible   -> keep KEEP_STABLE of these questions, 1 trace (anti-forgetting anchor)
#   mid     all correct but some messy, or > half  -> 1 trace (where "commit, don't circle" is learned)
#   hard    half or fewer correct, incl. 0 (hinted) -> up to HARD_TRACES different traces
KEEP_STABLE = 0.2
HARD_TRACES = 3


def bucket(plain):
    n = len(plain)
    if n == 0:  # only hinted attempts: the model could not do it alone
        return "hard"
    c = sum(r["correct"] for r in plain)
    if c == n and all(eligible(r, structure(r["text"], r["question"])) for r in plain):
        return "stable"
    return "mid" if c > n / 2 else "hard"


def select(rows, keep_stable=KEEP_STABLE, hard_traces=HARD_TRACES, seed=0):
    plain, byq = defaultdict(list), defaultdict(list)
    for r in rows:
        if not r.get("hinted"):
            plain[r["idx"]].append(r)
        s = structure(r["text"], r["question"])
        if eligible(r, s):
            byq[r["idx"]].append((score(s), -r["tokens"], r, s))
    rng = random.Random(seed)
    picked = []
    for idx in sorted(byq):
        b = bucket(plain[idx])
        if b == "stable" and rng.random() >= keep_stable:
            continue
        cands = sorted(byq[idx], key=lambda c: (c[0], c[1]), reverse=True)
        k, seen = (hard_traces if b == "hard" else 1), set()
        for sc, _, r, s in cands:
            if r["text"] in seen:
                continue
            seen.add(r["text"])
            picked.append(dict(idx=idx, question=r["question"], gold=r["gold"], text=r["text"], tokens=r["tokens"],
                               hinted=bool(r.get("hinted")), bucket=b, score=sc,
                               **{f: s[f] for f in ("check", "reread", "hesit")}))
            if len(seen) == k:
                break
    return picked


def report(rows, picked):
    qs = {r["idx"] for r in rows}
    plain = defaultdict(list)
    for r in rows:
        if not r.get("hinted"):
            plain[r["idx"]].append(r)
    flip = sum(1 for r in rows if r["correct"] and len(structure(r["text"])["answers"]) > 1)
    print(f"questions {len(qs)}; correct attempts that flip-flop between answers (never used): {flip}")
    allb = defaultdict(int)
    for i in qs:
        allb[bucket(plain[i])] += 1
    for b in ("stable", "mid", "hard"):
        p = [x for x in picked if x["bucket"] == b]
        print(f"  {b:7} questions {allb[b]:5} -> {len({x['idx'] for x in p}):5} used, {len(p):5} traces "
              f"({len(p) / max(len(picked), 1):.0%} of data), {sum(x['hinted'] for x in p)} from hinted retries")
    n = len(picked)
    if n:
        print(f"  total {n} traces; with check {sum(p['check'] for p in picked) / n:.0%}; "
              f"tokens median {sorted(p['tokens'] for p in picked)[n // 2]}")


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    picked = select(rows)
    report(rows, picked)
    with open(sys.argv[2], "w") as f:
        for p in picked:
            f.write(json.dumps(p) + "\n")
    print(f"-> {sys.argv[2]}")
