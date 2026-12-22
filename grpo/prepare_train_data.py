"""Build the GRPO training and validation sets from the GSM8K *train* split.

- data/train.jsonl : questions used for GRPO (7,473 - 300)
- data/val.jsonl   : 300 held-out train questions, used to pick the checkpoint and decide when to stop.
The GSM8K *test* split is never used here; it is only for the final evaluation (eval_baselines.py).

Each row: idx, question, gold, steps (the worked solution split into steps, calculator notes removed),
ref_tokens (worked solution length in MiniCPM5 tokens).
Usage: python prepare_train_data.py
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from grading import gold_answer

VAL_SIZE = 300
SEED = 0
OUT = ROOT / "data"


def solution_steps(answer: str) -> list[str]:
    """GSM8K worked solution -> list of steps, without '<<48/2=24>>' calculator notes and the '#### 72' line."""
    body = answer.split("####")[0]
    body = re.sub(r"<<[^>]*>>", "", body)
    return [s.strip() for s in body.strip().split("\n") if s.strip()]


def main():
    tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-1B")
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows = []
    for i, ex in enumerate(ds):
        rows.append(dict(
            idx=i,
            question=ex["question"],
            gold=gold_answer(ex["answer"]),
            steps=solution_steps(ex["answer"]),
            ref_tokens=len(tok.encode(ex["answer"], add_special_tokens=False)),
        ))
    random.Random(SEED).shuffle(rows)
    val, train = rows[:VAL_SIZE], rows[VAL_SIZE:]
    OUT.mkdir(exist_ok=True)
    for name, part in [("train", train), ("val", val)]:
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in sorted(part, key=lambda r: r["idx"]):
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(part)} questions -> {OUT / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
