"""GLM distillation, step 2 (Mac): reviewed GLM solutions -> SFT training file, with every check that can fail early.

Input : runs/glm_gen/train_set.jsonl  (4,392 reviewed GLM-5.3/5.4 solutions; see data/glm_review/)
Output: data/glm_sft.jsonl            ({idx, bucket, question, answer, text, tokens}; text = trace + "\n</think>\n\nAnswer: N",
                                        the exact format of epoch 3's own outputs; sft_distill.py adds <|im_end|>)
Held out: the 300 questions of data/val.jsonl are NOT trained on; they pick between the epoch-1 and epoch-2 checkpoints.
Usage: python glm_distill/build_sft_data.py
"""
import json
import re
import statistics as st
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
from collections import Counter

from grading import extract_answer

SRC = ROOT / "runs" / "glm_gen" / "train_set.jsonl"
OUT = ROOT / "data" / "glm_sft.jsonl"
TOKENIZER = _pl.Path.home() / ".lmstudio/models/local/MiniCPM5-1B-GRPO-Epoch3-MLX"


def trace_of(solution):
    """GLM's written solution minus its final 'Answer: N' line."""
    body = re.sub(r"\s*Answer:\s*[^\n]*\s*$", "", solution.strip(), flags=re.I).strip()
    return body


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
    rows = [json.loads(l) for l in open(SRC)]
    val = {json.loads(l)["idx"] for l in open(ROOT / "data" / "val.jsonl")}
    train_q = {json.loads(l)["idx"]: json.loads(l)["question"] for l in open(ROOT / "data" / "train.jsonl")}
    val_q = {json.loads(l)["idx"]: json.loads(l)["question"] for l in open(ROOT / "data" / "val.jsonl")}
    allq = {**train_q, **val_q}
    from datasets import load_dataset
    test_q = {r["question"].strip() for r in load_dataset("openai/gsm8k", "main", split="test")}

    out, problems = [], Counter()
    for r in rows:
        i = int(r["idx"])
        assert r["question"] == allq[i], f"question text changed for idx {i}"
        assert r["question"].strip() not in test_q, f"TEST-SET QUESTION idx {i}"
        if i in val:
            problems["held out (val)"] += 1
            continue
        tr = trace_of(r["solution"])
        ans = str(r["answer"]).strip()
        p = extract_answer(r["solution"])
        assert p is not None and abs(float(p) - float(ans)) < 1e-6, f"answer mismatch idx {i}: {p} vs {ans}"
        for bad in ("</think>", "<think>", "<|im_end|>", "<|im_start|>"):
            assert bad not in tr, f"special token {bad} in idx {i}"
        assert not re.search(r"^\s*Answer:", tr, re.M | re.I), f"second Answer line in idx {i}"
        n = len(tok.encode(tr, add_special_tokens=False))
        if n < 20:
            problems["trace under 20 tokens"] += 1
            continue
        out.append(dict(idx=i, bucket=r["bucket"], question=r["question"], answer=ans, tokens=n,
                        relabelled=r.get("gold_relabelled", False), text=f"{tr}\n</think>\n\nAnswer: {ans}"))
    assert len({r["idx"] for r in out}) == len(out), "duplicate questions"
    with open(OUT, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"in {len(rows)} -> training examples {len(out)}  (left out: {dict(problems)})")
    print(f"relabelled gold answers used: {sum(r['relabelled'] for r in out)}; test-set overlap: 0 (checked)")
    for b in ("hard", "mid", "stable"):
        t = sorted(r["tokens"] for r in out if r["bucket"] == b)
        print(f"  {b:6} {len(t):5}  median {st.median(t):4.0f} tokens  [p10 {t[len(t) // 10]}, p90 {t[9 * len(t) // 10]}]")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
