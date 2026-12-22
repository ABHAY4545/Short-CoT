"""Off-policy distillation data: GLM worked solutions for the difficulty-weighted mix of GSM8K TRAINING questions.

Mix (difficulty = epoch 3's own result over 8 plain attempts, today's sampling): all hard, all medium, 20% of easy.
Length target per question from its bucket (easy 150-200, medium 200-300, hard 300-500 tokens; given as words).
Stages, each only for questions still without a correct answer:
  1. GLM-5.3            2. GLM-5.3 again (new sample)       3. GLM-5.4
  4. GLM-5.3 told the correct answer (STaR rationalization; selection later drops traces that mention it)
Hard spending stop at $19 (OpenRouter's reported cost). Resumable. Progress: runs/glm_gen/progress.json.
Key: key_2 in .env (never printed).   Usage: python gen_glm.py
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import json
import random
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grading import extract_answer
from select_distill import bucket
from teacher_pilot import SAMPLES, key

HERE = ROOT
OUT = HERE / "runs" / "glm_gen"
CAP = 19.0
THREADS = 32
TARGET = {"stable": ("easy", 110, 150, "keep it direct: just the steps, no extra explanation"),
          "mid": ("medium", 150, 230, "spell out every step"),
          "hard": ("hard", 230, 380, "break it into small steps, track every intermediate quantity explicitly, "
                   "and finish with a one-line check of the result against what the question asks")}
SYSTEM = ("You write worked solutions that will be used to train a small (1-billion-parameter) model to solve grade-school "
          "math word problems. Write in plain sentences, the way a careful student thinks it through: state each given "
          "quantity before using it, compute one new value per step with the arithmetic written out, and say briefly what "
          "each value means. If the wording could be read two ways, choose the intended reading in one sentence and move on. "
          "Do not restate the whole problem, do not second-guess yourself, and do not use markdown, headings, bullet points "
          "or LaTeX.\n\nThis problem is {level} for the small model, so {guide}. Length: {wlo}-{whi} words.\n"
          "End with a final line exactly: Answer: <number>")
GIVEN = ("\n\nThe correct final answer is {gold}. Solve the problem so that your steps arrive at it on their own; never "
         "mention or hint that you were told the answer.")
STAGES = [("glm53", "z-ai/glm-5.3", False), ("glm53_retry", "z-ai/glm-5.3", False), ("glm54", "z-ai/glm-5.4", False),
          ("glm53_given", "z-ai/glm-5.3", True)]


def mix():
    rows = {r["idx"]: r for f in ("data/train.jsonl", "data/val.jsonl") for r in map(json.loads, open(HERE / f))}
    plain = defaultdict(list)
    for l in open(SAMPLES):
        r = json.loads(l)
        if not r["hinted"]:
            plain[r["idx"]].append(r)
    b = {i: bucket(v) for i, v in plain.items() if len(v) == 8}
    rng = random.Random(0)
    keep = [i for i in sorted(b) if b[i] != "stable" or rng.random() < 0.2]
    return [dict(rows[i], bucket=b[i]) for i in keep]


def call(k, model, system, question):
    body = json.dumps({"model": model, "reasoning": {"enabled": True}, "max_tokens": 8000, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": question}]}).encode()
    err = None
    for t in range(5):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            m = d["choices"][0]["message"]
            return dict(content=m.get("content") or "", reasoning=m.get("reasoning") or "",
                        finish=d["choices"][0].get("finish_reason"), cost=d.get("usage", {}).get("cost", 0) or 0,
                        out_tokens=d.get("usage", {}).get("completion_tokens", 0))
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(2 ** t + random.random())
    return dict(error=err, cost=0)


def main():
    k = key()
    qs = mix()
    OUT.mkdir(parents=True, exist_ok=True)
    data = OUT / "answers.jsonl"
    done = [json.loads(l) for l in open(data)] if data.exists() else []
    solved = {r["idx"] for r in done if r.get("correct")}
    attempted = {(r["stage"], r["idx"]) for r in done if "error" not in r}
    spent = [sum(r.get("cost", 0) for r in done)]
    lock = threading.Lock()
    prog = dict(total=len(qs), buckets={b: sum(q["bucket"] == b for q in qs) for b in TARGET}, stages={},
                started=time.time(), spent=spent[0], cap=CAP, state="running")

    def save():
        prog["spent"] = round(spent[0], 4)
        prog["solved"] = len(solved)
        (OUT / "progress.json").write_text(json.dumps(prog))

    for name, model, given in STAGES:
        todo = [q for q in qs if q["idx"] not in solved and (name, q["idx"]) not in attempted]
        st = prog["stages"][name] = dict(model=model, todo=len(todo), done=0, correct=0, errors=0, t0=time.time())
        save()

        def one(q):
            if spent[0] >= CAP:
                return
            lvl, wlo, whi, guide = TARGET[q["bucket"]]
            system = SYSTEM.format(level=lvl, guide=guide, wlo=wlo, whi=whi) + (GIVEN.format(gold=q["gold"]) if given else "")
            r = call(k, model, system, q["question"])
            p = extract_answer(r.get("content", ""))
            ok = "error" not in r and p is not None and float(p) == float(q["gold"])
            with lock:
                spent[0] += r.get("cost", 0)
                with open(data, "a") as f:
                    f.write(json.dumps(dict(idx=q["idx"], bucket=q["bucket"], gold=q["gold"], stage=name, model=model,
                                            given=given, correct=ok, **r)) + "\n")
                st["done"] += 1
                st["correct"] += ok
                st["errors"] += "error" in r
                if ok:
                    solved.add(q["idx"])
                save()

        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(one, todo))
        st["t1"] = time.time()
        if spent[0] >= CAP:
            prog["state"] = f"STOPPED at spending cap ${CAP}"
            break
    if prog["state"] == "running":
        prog["state"] = "done"
    save()
    print(f"GLMGEN {prog['state']}: solved {len(solved)}/{len(qs)}, spent ${spent[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
