"""Self-distillation, step 1: sample the current model on every GSM8K training question.

Phase 1 (plain): `--samples` attempts per question, exactly as at test time (no hint).
Phase 2 (rationalization, STaR): questions where phase 1 produced no usable trace (see select_distill.eligible)
    get `--samples` more attempts WITH a hint: the first part of the worked solution, never a step that states the
    answer (hints.py, mask_gold). select_distill.py later drops any hinted trace that refers to the hint, and the
    fine-tune trains on the question WITHOUT the hint, so the model learns to produce that reasoning on its own.

Generation stops at each question's length cap, max(5 x worked solution, 300) tokens + 50: a longer trace can never be
selected, so generating past it is wasted time.
Output rows (JSONL): idx, question, gold, ref_tokens, hinted, text, tokens, correct, finished.
Usage (one GPU per shard):
    CUDA_VISIBLE_DEVICES=0 python gen_distill.py --model runs/epoch3/checkpoint-52 --shard 0/2 --out runs/distill/s0.jsonl
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import argparse
import json
import time
from pathlib import Path

from grading import PROMPT_SUFFIX
from grpo_reward import is_correct
from hints import hinted_question
from select_distill import eligible, structure

HERE = ROOT


def cap(ref_tokens: int) -> int:
    return max(5 * ref_tokens, 300) + 50


def generate(llm, tok, items, samples, temperature, top_p, seed_offset=0):
    """items: list of (row, prompt_text, hinted). Returns sample rows."""
    from vllm import SamplingParams

    prompts, params = [], []
    for row, text, _ in items:
        chat = tok.apply_chat_template([{"role": "user", "content": text + PROMPT_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        prompts.append({"prompt_token_ids": tok.encode(chat, add_special_tokens=False)})
        params.append(SamplingParams(n=samples, temperature=temperature, top_p=top_p, max_tokens=cap(row["ref_tokens"])))
    outs = llm.generate(prompts, params, use_tqdm=True)
    rows = []
    for (row, prompt_text, hinted), out in zip(items, outs):
        hint = prompt_text.split("The solution starts like this:\n", 1)[1] if hinted else ""
        for c in out.outputs:
            truncated = c.finish_reason == "length"
            rows.append(dict(idx=row["idx"], question=row["question"], gold=row["gold"], ref_tokens=row["ref_tokens"],
                             hinted=hinted, hint=hint, text=c.text, tokens=len(c.token_ids),
                             correct=is_correct(c.text, row["gold"], truncated), finished=not truncated))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", nargs="+", default=["data/train.jsonl", "data/val.jsonl"])
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--shard", default="0/1", help="i/n: this process handles questions i, i+n, ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from vllm import LLM

    i, n = map(int, args.shard.split("/"))
    rows = [json.loads(l) for f in args.data for l in open(HERE / f)]
    rows = sorted(rows, key=lambda r: r["idx"])[i::n][: args.limit]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=args.gpu_mem,
              seed=args.seed + i)
    tok = llm.get_tokenizer()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    plain = generate(llm, tok, [(r, r["question"], False) for r in rows], args.samples, 0.9, 0.95)
    ok = {s["idx"] for s in plain if eligible(s, structure(s["text"], s["question"]))}
    need = [r for r in rows if r["idx"] not in ok]
    print(f"[shard {args.shard}] phase 1: {len(rows)} questions, {len(plain)} attempts, usable trace for {len(ok)}; "
          f"{len(need)} go to hinted retries ({time.time() - t0:.0f}s)", flush=True)

    items = []
    for r in need:
        q, frac = hinted_question(r["question"], r["steps"], 0, shift=0, gold=r["gold"])
        if frac > 0:
            items.append((r, q, True))
    hinted = generate(llm, tok, items, args.samples, 0.9, 0.95) if items else []
    print(f"[shard {args.shard}] phase 2: {len(items)} hinted questions ({len(need) - len(items)} have no safe hint), "
          f"{sum(s['correct'] for s in hinted)} correct attempts ({time.time() - t0:.0f}s)", flush=True)

    with out.open("w") as f:
        for s in plain + hinted:
            f.write(json.dumps(s) + "\n")
    print(f"[shard {args.shard}] wrote {len(plain) + len(hinted)} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
