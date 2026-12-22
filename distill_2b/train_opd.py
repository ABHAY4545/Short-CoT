"""On-Policy Distillation (OPD) of MiniCPM5-1B from a concise GRPO-trained MiniCPM5-2B teacher.

Uses TRL's DistillationTrainer (generalized JSD / reverse-KL, beta=1.0 by default) with colocated vLLM:
- The 1B student generates its own on-policy rollouts (thinking mode on, temp 0.9, top-p 0.95).
- The frozen bf16 2B teacher scores the full next-token distribution at every token of the student's rollout.
- Same tokenizer (vocab_size=130560) -> exact token-level reverse-KL with zero vocab alignment needed.

Usage (on 80 GB GPU):
    python distill_2b/train_opd.py \
        --student checkpoints/epoch3_step52_bf16 \
        --teacher runs/minicpm5_2b_grpo/checkpoint-56 \
        --out runs/opd_2b
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import argparse
import json
import os
from pathlib import Path

from datasets import Dataset
from grading import PROMPT_SUFFIX


def load_prompts(path: Path, limit: int | None = None) -> Dataset:
    rows = [json.loads(l) for l in open(path)]
    if limit:
        rows = rows[:limit]
    return Dataset.from_list([
        dict(prompt=[{"role": "user", "content": r["question"] + PROMPT_SUFFIX}], idx=r["idx"])
        for r in rows
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="1B student checkpoint (e.g. checkpoints/epoch3_step52_bf16)")
    ap.add_argument("--teacher", required=True, help="Concise 2B teacher checkpoint (e.g. runs/minicpm5_2b_grpo/checkpoint-56)")
    ap.add_argument("--train-file", default="data/train.jsonl")
    ap.add_argument("--out", default="runs/opd_2b")
    ap.add_argument("--beta", type=float, default=1.0, help="1.0 = reverse KL (OPD), 0.5 = JSD, 0.0 = forward KL")
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=64, help="prompts per optimizer step (all GPUs)")
    ap.add_argument("--micro-batch", type=int, default=2, help="prompts per forward/backward pass")
    ap.add_argument("--max-completion", type=int, default=2048)
    ap.add_argument("--vllm-mem", type=float, default=0.30)
    ap.add_argument("--save-every", type=int, default=56)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from trl import DistillationConfig, DistillationTrainer
    import trl.trainer.distillation_trainer as dt

    def _print_vertical(prompts, completions, rewards=None, advantages=None, step=0, num_samples=None, extra=None):
        k = min(num_samples or 2, len(prompts), len(completions))
        print(f"\n========== Step {step} (showing {k}/{len(prompts)}) ==========", flush=True)
        for i in range(k):
            p = prompts[i].strip()
            # strip chat-template wrappers so only the clean copy-pasteable question remains
            if "user\n" in p:
                p = p.split("user\n", 1)[1]
            if "\nassistant" in p:
                p = p.split("\nassistant", 1)[0]
            p = p.replace(PROMPT_SUFFIX, "").strip()
            print(f"\n--- Sample {i + 1} QUESTION ---\n{p}\n\n--- Sample {i + 1} ANSWER ---\n{completions[i].strip()}\n", flush=True)

    dt.print_prompt_completions_sample = _print_vertical

    world = int(os.environ.get("WORLD_SIZE", "1"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        (out / "run_args.json").write_text(json.dumps(vars(args), indent=2))

    ds = load_prompts(ROOT / args.train_file, limit=args.limit)
    cfg = DistillationConfig(
        output_dir=str(out),
        beta=args.beta,
        temperature=0.9,
        top_p=0.95,
        max_completion_length=args.max_completion,
        chat_template_kwargs={"enable_thinking": True},
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=max(1, args.batch // (args.micro_batch * world)),
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup,
        max_grad_norm=1.0,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        model_init_kwargs={"dtype": "float32"},
        teacher_model_init_kwargs={"dtype": "bfloat16"},
        use_vllm=True,
        vllm_mode="colocate",
        vllm_enable_sleep_mode=True,
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=args.max_completion + 512,
        logging_steps=1,
        log_completions=True,
        num_completions_to_print=2,
        save_strategy="steps",
        save_steps=args.save_every,
        save_only_model=True,
        report_to="tensorboard",
        seed=args.seed,
    )
    trainer = DistillationTrainer(
        model=args.student,
        teacher_model=args.teacher,
        args=cfg,
        train_dataset=ds,
    )
    trainer.train()
    trainer.save_model(str(out / "final"))


if __name__ == "__main__":
    main()
