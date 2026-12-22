"""Self-distillation, step 3: fine-tune on the selected traces (one per question), loss on the answer only.

Each example = the question exactly as at test time (chat template, thinking on, NO hint) -> the selected trace,
ending with the model's end-of-turn token <|im_end|>, so the model learns to stop where it stops now.
Settings are deliberately gentle (own traces, 1 epoch, low learning rate): the aim is to make the clean,
committed path the default, not to move the model far from the GRPO result.

GLM distillation reuses it with --lr 1e-5 --epochs 2 --save-each-epoch (see glm_distill/run_glm_distill.sh).

Usage:  torchrun --nproc_per_node 2 core/sft_distill.py --model runs/epoch3/checkpoint-52 \
            --data runs/distill/selected.jsonl --out runs/distill_sft
Mac:    python core/sft_distill.py --smoke   (tiny model, CPU, a few steps; checks formatting and masking)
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

END = "<|im_end|>"


def build(rows, tok, repeat_checked=1):
    ex = []
    for r in rows:
        prompt = tok.apply_chat_template([{"role": "user", "content": r["question"] + PROMPT_SUFFIX}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
        # TRL's tokenizer call adds BOS itself; the template's own copy would make two (test time has one)
        if tok.bos_token and prompt.startswith(tok.bos_token):
            prompt = prompt[len(tok.bos_token):]
        text = r["text"].rstrip()
        if not text.endswith(END):
            text += END
        for _ in range(repeat_checked if r.get("check") else 1):
            ex.append(dict(prompt=prompt, completion=text))
    return Dataset.from_list(ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/epoch3/checkpoint-52")
    ap.add_argument("--data", default="runs/distill/selected.jsonl")
    ap.add_argument("--out", default="runs/distill_sft")
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch", type=int, default=64, help="examples per optimizer step (all GPUs)")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2560)
    ap.add_argument("--repeat-checked", type=int, default=1, help="show traces with a final check this many times")
    ap.add_argument("--save-each-epoch", action="store_true", help="also keep a model-only checkpoint after every epoch")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    if args.smoke:
        args.model, args.out, args.batch, args.micro_batch = "checkpoints/final_grpo_step112_bf16", "runs/smoke_sft", 2, 1
        args.data = args.data if Path(args.data).exists() else "archive/runs_old/dryrun_selected.jsonl"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(l) for l in open(args.data)]
    if args.smoke:
        rows = rows[:4]
    ds = build(rows, tok, args.repeat_checked)

    assert ds[0]["completion"].endswith(END)
    print(f"[sft] {len(rows)} traces -> {len(ds)} examples; {sum(r.get('check', False) for r in rows)} with a check; "
          f"{sum(r.get('hinted', False) for r in rows)} from hinted retries", flush=True)

    cfg = SFTConfig(
        output_dir=args.out,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0 if args.smoke else 5,
        num_train_epochs=args.epochs,
        max_steps=3 if args.smoke else -1,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=max(1, args.batch // (args.micro_batch * world)),
        max_length=args.max_length,
        completion_only_loss=True,
        eos_token=END,  # completions already end with <|im_end|>; stops TRL appending </s> after it
        dataset_kwargs={"add_special_tokens": False},
        model_init_kwargs={"dtype": "float32"},
        bf16=not args.smoke,
        gradient_checkpointing=not args.smoke,
        use_cpu=args.smoke,
        logging_steps=1,
        save_strategy=("steps" if args.smoke else "epoch") if args.save_each_epoch else "no",
        save_steps=3 if args.smoke else 500,
        save_only_model=True,  # weights + tokenizer only; optimizer state of a 1B model in fp32 is ~12 GB per save
        report_to="none" if args.smoke else "tensorboard",
        seed=0,
    )
    trainer = SFTTrainer(model=args.model, args=cfg, train_dataset=ds, processing_class=tok)

    # formatting check on the tokenized data, exactly as trained: one BOS (as at test time), the loss covers only
    # the answer, and the answer ends with <|im_end|> (no extra </s>)
    for b in trainer.train_dataset.select(range(min(50, len(trainer.train_dataset)))):
        ids = b["input_ids"]
        mask = [int(l != -100) for l in b["labels"]]
        first = mask.index(1)
        assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id, "BOS"
        assert mask[first:] == [1] * (len(ids) - first), "loss mask not contiguous"
        assert tok.decode(ids[first - 4:first]).endswith("<think>\n"), "loss starts before the answer"
        assert ids[-1] == tok.convert_tokens_to_ids(END), "answer must end with <|im_end|>"
    if True:
        n_tr = sum(mask)
        print(f"[sft] example 0: {len(b['input_ids'])} tokens, {n_tr} trained; trained part starts with "
              f"{tok.decode(b['input_ids'][first:first + 12])!r} and ends with {tok.decode(b['input_ids'][-6:])!r}; "
              f"untrained part ends with {tok.decode(b['input_ids'][first - 6:first])!r}", flush=True)
    trainer.train()
    trainer.save_model(str(Path(args.out) / "final"))
    tok.save_pretrained(str(Path(args.out) / "final"))
    print(f"[sft] saved -> {args.out}/final", flush=True)


if __name__ == "__main__":
    main()
