"""GSM8K test-set evaluation with vLLM: MiniCPM5-1B checkpoints and same-size reasoning models.

Every config uses the same prompt, 4,096-token budget and 4 attempts per question; sampling
follows each model's own model card (thinking mode). Groups (pass to --configs):
  minicpm   sft_think, sft_nothink, final_think, final_nothink, minicpm2b_think
  peers     qwen35_0p8b, qwen35_2b, qwen3_1p7b, gemma4_e2b, r1distill_1p5b
  all       both (default)

Lengths are in each model's own tokens (its real generation cost). `ref_tokens` is the GSM8K worked
solution measured with the same model's tokenizer, so "correct within k x reference" is a ratio in one unit.
`tokens_mc` (MiniCPM5 tokens) is also saved, for cross-checking only.

Usage (on the GPU box):
  python eval_baselines.py --limit 20 --samples 1           # smoke test
  python eval_baselines.py                                  # everything
  python eval_baselines.py --configs peers                  # just the comparison models
  python eval_baselines.py --summarize-only                 # rebuild summary from saved results

Results are appended per chunk to results/baselines/<config>.jsonl, so an interrupted
run resumes where it stopped. Summary: results/baselines/summary.md and summary.json.
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from grading import PROMPT_SUFFIX, gold_answer, score

COMMON_TOKENIZER = "openbmb/MiniCPM5-1B"

# Sampling from each model card's recommended (thinking-mode) settings.
CONFIGS = {
    # --- MiniCPM5 ---
    "sft_think": dict(model="openbmb/MiniCPM5-1B-SFT", thinking=True, temperature=0.9, top_p=0.95),
    "sft_nothink": dict(model="openbmb/MiniCPM5-1B-SFT", thinking=False, temperature=0.7, top_p=0.95),
    "final_think": dict(model="openbmb/MiniCPM5-1B", thinking=True, temperature=0.9, top_p=0.95),
    "final_nothink": dict(model="openbmb/MiniCPM5-1B", thinking=False, temperature=0.7, top_p=0.95),
    "minicpm2b_think": dict(model="openbmb/MiniCPM5-2B", thinking=True, temperature=1.0, top_p=0.95),
    # Qwen3.5: card's benchmark setting for thinking mode (temp 0.6, top_p 0.95, top_k 20, presence 1.5).
    # The card warns 0.8B is prone to thinking loops; at temp 1.0 it finished 1/20 in our smoke test.
    "qwen35_0p8b": dict(model="Qwen/Qwen3.5-0.8B", thinking=True, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5),
    # Qwen3.5-0.8B's default mode is non-thinking; card settings for text tasks.
    "qwen35_0p8b_nothink": dict(model="Qwen/Qwen3.5-0.8B", thinking=False, temperature=1.0, top_p=1.0, top_k=20, presence_penalty=2.0),
    "qwen35_2b": dict(model="Qwen/Qwen3.5-2B", thinking=True, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5),
    "qwen3_1p7b": dict(model="Qwen/Qwen3-1.7B", thinking=True, temperature=0.6, top_p=0.95, top_k=20),
    # Gemma 4 marks reasoning with special tokens <|channel>thought ... <channel|>, so keep them in the text.
    "gemma4_e2b": dict(model="google/gemma-4-E2B-it", thinking=True, temperature=1.0, top_p=0.95, top_k=64,
                       close="<channel|>", skip_special=False),
    # Always thinks (template forces <think>); the card recommends 0.5-0.7.
    "r1distill_1p5b": dict(model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", thinking=True, temperature=0.6, top_p=0.95),
}
GROUPS = {
    "minicpm": ["sft_think", "sft_nothink", "final_think", "final_nothink", "minicpm2b_think"],
    "peers": ["qwen35_0p8b", "qwen35_2b", "qwen3_1p7b", "gemma4_e2b", "r1distill_1p5b"],
}
GROUPS["all"] = GROUPS["minicpm"] + GROUPS["peers"]
# What the comparison machine runs: everything not already in results/gpu/baselines.
GROUPS["compare"] = ["sft_nothink", "minicpm2b_think"] + GROUPS["peers"]
# Multimodal checkpoints: skip their vision/audio encoders (text-only eval, less memory).
MM_OFF = {"Qwen/Qwen3.5-0.8B": ["image", "video"], "Qwen/Qwen3.5-2B": ["image", "video"],
          "google/gemma-4-E2B-it": ["image", "audio", "video"]}
OUT = ROOT / "results" / "baselines"


def common_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(COMMON_TOKENIZER)


SPLIT = "test"  # "test" = GSM8K test set; "val" = the 300 held-out train questions (data/val.jsonl)


def load_questions(limit, mc_tok=None):
    from datasets import load_dataset

    mc_tok = mc_tok or common_tokenizer()
    if SPLIT == "val":
        ds = load_dataset("openai/gsm8k", "main", split="train")
        ids = [json.loads(l)["idx"] for l in open(ROOT / "data" / "val.jsonl")]
    else:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        ids = list(range(len(ds)))
    ids = ids if limit is None else ids[:limit]
    return [
        dict(idx=i, question=ds[i]["question"], gold=gold_answer(ds[i]["answer"]), answer=ds[i]["answer"],
             ref_tokens=len(mc_tok.encode(ds[i]["answer"], add_special_tokens=False)))
        for i in ids
    ]


def add_checkpoint(spec: str) -> str:
    """'name=path' -> a thinking-on config for a trained checkpoint, with MiniCPM5's thinking sampling."""
    name, _, path = spec.partition("=")
    CONFIGS[name] = dict(model=path, thinking=True, temperature=0.9, top_p=0.95)
    return name


def done_counts(path):
    counts = {}
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            counts[r["idx"]] = counts.get(r["idx"], 0) + 1
    return counts


def run_model(config_names, args):
    """Generate for all configs that share one model, in this process."""
    from vllm import LLM, SamplingParams

    model_id = CONFIGS[config_names[0]]["model"]
    print(f"\n### Loading {model_id} for {config_names}", flush=True)
    base = dict(model=model_id, dtype="bfloat16", max_model_len=args.max_tokens + 1024,
                gpu_memory_utilization=args.gpu_mem, seed=args.seed)
    # vLLM's bundled FlashAttention PTX needs a newer driver than some hosts have
    # (RTX 5090 on driver 580 / CUDA 13.0); Triton compiles its kernels locally.
    attn = {"attention_config": {"backend": args.attn}} if args.attn else {}
    mm = {"limit_mm_per_prompt": {k: 0 for k in MM_OFF[model_id]}} if model_id in MM_OFF else {}
    # Try the preferred settings first, then drop the extras one at a time if this vLLM rejects them.
    tries = [{**attn, **mm}, attn, mm, {}]
    for i, extra in enumerate(tries):
        try:
            llm = LLM(**base, **extra)
            print(f"### loaded with {extra or 'vLLM defaults'}", flush=True)
            break
        except Exception as e:
            if i == len(tries) - 1:
                raise
            print(f"### load with {extra} failed ({type(e).__name__}: {str(e)[:200]}); retrying", flush=True)
    tok = llm.get_tokenizer()
    mc_tok = common_tokenizer()
    questions = load_questions(args.limit, mc_tok)

    for name in config_names:
        cfg = CONFIGS[name]
        path = OUT / f"{name}.jsonl"
        done = done_counts(path)
        todo = [q for q in questions if done.get(q["idx"], 0) < args.samples]
        if done:
            # drop partially written questions so every question has exactly `samples` rows
            keep = [l for l in path.open() if done[json.loads(l)["idx"]] >= args.samples]
            path.write_text("".join(keep))
        print(f"\n=== {name}: {len(todo)} questions to run ({len(questions) - len(todo)} already done)", flush=True)
        sp = SamplingParams(
            n=args.samples,
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            top_k=cfg.get("top_k", -1),
            presence_penalty=cfg.get("presence_penalty", 0.0),
            skip_special_tokens=cfg.get("skip_special", True),
            max_tokens=args.max_tokens,
            # No per-request seed: the same seed on every request would correlate sampling
            # across questions. Reproducibility comes from LLM(seed=...).
        )
        t0 = time.time()
        n_tok = 0
        for start in range(0, len(todo), args.chunk):
            batch = todo[start : start + args.chunk]
            # The chat template already includes BOS; encode without special tokens so it isn't doubled.
            prompts = [
                {
                    "prompt_token_ids": tok.encode(
                        tok.apply_chat_template(
                            [{"role": "user", "content": q["question"] + PROMPT_SUFFIX}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=cfg["thinking"],
                        ),
                        add_special_tokens=False,
                    )
                }
                for q in batch
            ]
            outs = llm.generate(prompts, sp, use_tqdm=False)
            with path.open("a") as f:
                for q, out in zip(batch, outs):
                    for k, c in enumerate(out.outputs):
                        m = score(c.text, q["gold"], cfg["thinking"], c.finish_reason, len(c.token_ids), tok,
                                  close=cfg.get("close", "</think>"))
                        clean = tok.decode(c.token_ids, skip_special_tokens=True)
                        m["tokens_mc"] = len(mc_tok.encode(clean, add_special_tokens=False))
                        f.write(json.dumps(dict(config=name, model=cfg["model"], idx=q["idx"], sample=k, gold=q["gold"],
                                                ref_tokens=len(tok.encode(q["answer"], add_special_tokens=False)),
                                                **m, output=c.text)) + "\n")
            n_done = start + len(batch)
            n_tok += sum(len(c.token_ids) for out in outs for c in out.outputs)
            el = time.time() - t0
            print(f"  {name}: {n_done}/{len(todo)} questions  ({n_done/el*60:.0f} q/min, {n_tok/el:.0f} tok/s, {el/60:.1f} min)", flush=True)


def pct(x):
    return f"{100*x:.1f}%"


def summarize():
    rows_out = {}
    refs = None
    for name in CONFIGS:
        path = OUT / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.open()]
        if not rows:
            continue
        if any("ref_tokens" not in r for r in rows):  # results from before these fields existed
            refs = refs or {q["idx"]: q["ref_tokens"] for q in load_questions(None)}
            for r in rows:
                r.setdefault("ref_tokens", refs[r["idx"]])
                r.setdefault("tokens_mc", r["tokens"])  # older runs were MiniCPM models
        by_q = {}
        for r in rows:
            by_q.setdefault(r["idx"], []).append(r)
        own = [r["tokens"] for r in rows]
        n = len(rows)
        rows_out[name] = dict(
            model=CONFIGS.get(name, {}).get("model", name),
            thinking=CONFIGS.get(name, {}).get("thinking", True),
            questions=len(by_q),
            samples=n,
            accuracy=sum(r["correct"] for r in rows) / n,
            pass_at_k=sum(any(r["correct"] for r in v) for v in by_q.values()) / len(by_q),
            unfinished=sum(not r["finished"] for r in rows) / n,
            hit_limit=sum(r["hit_limit"] for r in rows) / n,
            tokens_mean=statistics.mean(own),
            tokens_median=statistics.median(own),
            tokens_mean_correct=statistics.mean([r["tokens"] for r in rows if r["correct"]] or [0]),
            tokens_mean_mc=statistics.mean(r["tokens_mc"] for r in rows),
            within_5x=sum(r["correct"] and r["tokens"] <= 5 * r["ref_tokens"] for r in rows) / n,
            within_10x=sum(r["correct"] and r["tokens"] <= 10 * r["ref_tokens"] for r in rows) / n,
            hesitations_mean=statistics.mean(r["hesitations"] for r in rows),
        )
    if not rows_out:
        print("No results yet.")
        return
    (OUT / "summary.json").write_text(json.dumps(rows_out, indent=2))
    k = max(v["samples"] // max(v["questions"], 1) for v in rows_out.values())
    lines = [
        "Tokens are each model's own. 'Correct within kx' = correct and no longer than k x the GSM8K worked "
        "solution (both measured with that model's tokenizer).\n",
        f"| Config | Model | Accuracy | pass@{k} | Unfinished | Mean tokens | Median | Mean tokens (correct) | "
        "Correct within 5x | Correct within 10x | Hesitations/answer |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in rows_out.items():
        lines.append(
            f"| {name} | {s['model'].split('/')[-1]} | {pct(s['accuracy'])} | {pct(s['pass_at_k'])} | {pct(s['unfinished'])} | "
            f"{s['tokens_mean']:.0f} | {s['tokens_median']:.0f} | {s['tokens_mean_correct']:.0f} | "
            f"{pct(s['within_5x'])} | {pct(s['within_10x'])} | {s['hesitations_mean']:.1f} |"
        )
    table = "\n".join(lines)
    (OUT / "summary.md").write_text(table + "\n")
    print("\n" + table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["all"], choices=list(CONFIGS) + list(GROUPS),
                    help="config names and/or groups: minicpm, peers, compare, all")
    ap.add_argument("--samples", type=int, default=4, help="attempts per question")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None, help="only the first N test questions")
    ap.add_argument("--chunk", type=int, default=256, help="questions per generate() call / save")
    ap.add_argument("--gpu-mem", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attn", default="TRITON_ATTN", help="vLLM attention backend")
    ap.add_argument("--out", default=None, help="results folder (default results/baselines)")
    ap.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH",
                    help="evaluate a trained checkpoint as config NAME (repeatable)")
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="test = GSM8K test (final numbers); val = 300 held-out train questions (checkpoint choice)")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    for spec in [a.split("=", 1)[1] for a in sys.argv if a.startswith("--checkpoint=")] + \
            [sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--checkpoint"]:
        ap._option_string_actions["--configs"].choices.append(add_checkpoint(spec))
    args = ap.parse_args()
    global OUT, SPLIT
    SPLIT = args.split
    if args.out:
        OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        return summarize()

    names = []
    for c in args.configs:
        for n in GROUPS.get(c, [c]):
            if n not in names:
                names.append(n)
    groups = {}
    for name in names:
        groups.setdefault(CONFIGS[name]["model"], []).append(name)

    if args.child or len(groups) == 1:
        run_model(next(iter(groups.values())), args)
    else:
        # One subprocess per model, so GPU memory is fully released between models.
        passthrough = [a for a in sys.argv[1:] if a not in args.configs and a != "--configs"]
        failed = []
        for model_id, group in groups.items():
            rc = subprocess.run([sys.executable, __file__, "--child", "--configs", *group, *passthrough]).returncode
            if rc != 0:
                failed.append(model_id)
                print(f"\n!!! {model_id} failed (exit {rc}); continuing with the next model", flush=True)
        if failed:
            print("\nFailed models:", ", ".join(failed), flush=True)
    summarize()


if __name__ == "__main__":
    main()
