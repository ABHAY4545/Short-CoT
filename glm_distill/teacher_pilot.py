"""Teacher pilot for off-policy distillation: GLM-5.3-Flash vs DeepSeek V4.1 Flash 1214, on 200 GSM8K TRAINING questions.

Decision rule (fixed before running): the teacher whose traces epoch 3 finds more natural (lower mean per-token NLL
of the trace under the student) wins, provided its accuracy is >= 95% and its traces are longer on hard questions
than on easy ones (it thinks more when it needs to). If neither passes, neither is used.

  python teacher_pilot.py gen      # query both teachers via OpenRouter (key from .env: openrouter_api_key); resumable
  python teacher_pilot.py score    # accuracy, length, student NLL (MLX, epoch 3), side-by-side report

Questions: 100 from the hard bucket (epoch 3 solved <= 4 of 8 plain attempts in today's distillation sampling) and
100 others, seed 0. Test-set questions are never used.
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import json
import random
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grading import PROMPT_SUFFIX, extract_answer, normalize

HERE = ROOT
OUT = HERE / "runs" / "teacher_pilot"
TEACHERS = {"glm": "z-ai/glm-5.3-flash", "deepseek": "deepseek/deepseek-v4.1-flash-1214",
            "glm_full": "z-ai/glm-5.3", "kimi": "moonshotai/kimi-k3.1-pro"}
SAMPLES = HERE / "archive" / "box_snapshot" / "distill" / "run" / "samples.jsonl"


def key():
    for line in open(HERE / ".env"):
        k, _, v = line.strip().partition("=")
        if k.strip().lower() == "key_2":
            return v.strip().strip('"').strip("'")
    sys.exit("key_2 not found in .env")


def questions():
    rows = {r["idx"]: r for f in ("data/train.jsonl", "data/val.jsonl") for r in map(json.loads, open(HERE / f))}
    plain = defaultdict(list)
    for l in open(SAMPLES):
        r = json.loads(l)
        if not r["hinted"]:
            plain[r["idx"]].append(r["correct"])
    hard = sorted(i for i, v in plain.items() if len(v) == 8 and sum(v) <= 4)
    rest = sorted(i for i, v in plain.items() if len(v) == 8 and sum(v) > 4)
    rng = random.Random(0)
    pick = [(i, "hard") for i in rng.sample(hard, 100)] + [(i, "other") for i in rng.sample(rest, 100)]
    return [dict(rows[i], bucket=b) for i, b in pick]


def call(model, q, k, tries=5):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": q + PROMPT_SUFFIX}],
                       "reasoning": {"enabled": True}, "max_tokens": 6000}).encode()
    for t in range(tries):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, headers={
                "Authorization": f"Bearer {k}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            m = d["choices"][0]["message"]
            return dict(content=m.get("content") or "", reasoning=m.get("reasoning") or "",
                        finish=d["choices"][0].get("finish_reason"), usage=d.get("usage", {}),
                        provider=d.get("provider"))
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(2 ** t)
    return dict(error=err)


def gen():
    k = key()
    qs = questions()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    for name, model in TEACHERS.items():
        path = OUT / f"{name}.jsonl"
        done = {json.loads(l)["idx"] for l in open(path) if "error" not in json.loads(l)} if path.exists() else set()
        todo = [q for q in qs if q["idx"] not in done]
        print(f"{name} ({model}): {len(todo)} to do, {len(done)} done", flush=True)
        n = [0]

        def one(q):
            r = call(model, q["question"], k)
            with lock, open(path, "a") as f:
                f.write(json.dumps(dict(idx=q["idx"], bucket=q["bucket"], gold=q["gold"], model=model, **r)) + "\n")
                n[0] += 1
                if n[0] % 25 == 0 or n[0] == len(todo):
                    print(f"  {name}: {n[0]}/{len(todo)}", flush=True)

        with ThreadPoolExecutor(16) as ex:
            list(ex.map(one, todo))


def score():
    import mlx.core as mx
    from mlx_lm import load

    model, tok = load(str(Path.home() / ".lmstudio/models/local/MiniCPM5-1B-GRPO-Epoch3-MLX"))
    qs = {q["idx"]: q for q in questions()}

    def nll(question, reasoning, pred):
        """Mean per-token NLL of the trace under epoch 3, in our training format (answer as 'Answer: N')."""
        prompt = tok.apply_chat_template([{"role": "user", "content": question + PROMPT_SUFFIX}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
        comp = reasoning.strip() + f"\n</think>\n\nAnswer: {pred}<|im_end|>"
        p = tok.encode(prompt, add_special_tokens=False)
        c = tok.encode(comp, add_special_tokens=False)
        ids = mx.array([p + c])
        logits = model(ids[:, :-1]).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = ids[:, 1:]
        tok_lp = mx.take_along_axis(lp, tgt[..., None], axis=-1)[0, :, 0]
        return -float(mx.mean(tok_lp[len(p) - 1:])), len(c)

    # reference: epoch 3's own correct traces on the same questions (what the student already writes)
    own = defaultdict(list)
    for l in open(SAMPLES):
        r = json.loads(l)
        if not r["hinted"] and r["correct"] and r["idx"] in qs and len(own[r["idx"]]) < 1:
            own[r["idx"]].append(r)
    res = {}
    for name in list(TEACHERS) + ["epoch3_own"]:
        rows = []
        if name == "epoch3_own":
            for i, v in own.items():
                th = v[0]["text"].split("</think>")[0]
                n, L = nll(qs[i]["question"], th, qs[i]["gold"])
                rows.append(dict(bucket=qs[i]["bucket"], correct=True, nll=n, tokens=L))
        else:
            for l in open(OUT / f"{name}.jsonl"):
                r = json.loads(l)
                if "error" in r:
                    continue
                pred = extract_answer(r["content"])
                ok = pred is not None and float(pred) == float(r["gold"])
                row = dict(bucket=r["bucket"], correct=ok, tokens=len(tok.encode(r["reasoning"], add_special_tokens=False)),
                           empty=not r["reasoning"].strip())
                if ok and r["reasoning"].strip():
                    row["nll"], _ = nll(qs[r["idx"]]["question"], r["reasoning"], normalize(r["gold"]))
                rows.append(row)
        res[name] = rows
        print(f"scored {name}", flush=True)

    import statistics as st
    med = lambda v: st.median(v) if v else float("nan")
    print(f"\n{'':12}{'n':>5}{'acc':>8}{'acc hard':>10}{'tok easy':>10}{'tok hard':>10}{'student NLL':>13}{'empty':>7}")
    verdict = {}
    for name, rows in res.items():
        acc = st.mean(r["correct"] for r in rows)
        hard = [r for r in rows if r["bucket"] == "hard"]
        te, th = med([r["tokens"] for r in rows if r["bucket"] == "other"]), med([r["tokens"] for r in hard])
        nl = st.mean(r["nll"] for r in rows if "nll" in r)
        print(f"{name:12}{len(rows):5}{acc:8.1%}{st.mean(r['correct'] for r in hard):10.1%}{te:10.0f}{th:10.0f}"
              f"{nl:13.3f}{sum(r.get('empty', False) for r in rows):7}")
        if name in TEACHERS:
            verdict[name] = (acc >= 0.95 and th > te, nl)
    ok = {n: v[1] for n, v in verdict.items() if v[0]}
    for n, (passed, nl) in verdict.items():
        print(f"  {n}: {'passes' if passed else 'FAILS'} accuracy >= 95% and longer-on-hard")
    print("WINNER:", min(ok, key=ok.get) if ok else "none (neither passes)")


if __name__ == "__main__" and len(sys.argv) > 2:
    TEACHERS = {k: v for k, v in TEACHERS.items() if k in sys.argv[2].split(",")} if sys.argv[1] == "gen" else TEACHERS
if __name__ == "__main__":
    {"gen": gen, "score": score}[sys.argv[1]]()
