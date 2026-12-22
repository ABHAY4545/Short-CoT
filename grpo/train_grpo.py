"""GRPO training of MiniCPM5-1B for accurate *and* concise reasoning on GSM8K.

Design (see OBSERVATIONS.md, section 6):
- GRPO, G = 8 attempts per question, Dr. GRPO loss (no per-answer length normalization), no reward-std scaling,
  beta = 0 (no KL, no reference model), DAPO clip-higher (0.2 / 0.28). One trainable model; vLLM shares the GPU
  and is re-synced with the new weights before every generation.
- Reward (grpo_reward.py): correct within a per-question allowance = 1 plus a small bonus for being shorter (up to
  1.1); the allowance is 5x the GSM8K worked solution when all 8 attempts are correct, up to 10x when few are;
  longer correct answers lose reward gradually down to 0.1 at the stop line; wrong / unfinished = 0.
- Stop line per question = max(10x worked solution, 1,500 tokens). Generation is cut there (each question gets its
  own vLLM max_tokens), so no attempt runs on to the global 4,096 limit.
- Hints (hints.py): a question with fewer than 4 of 8 attempts correct is shown with part of its worked solution
  the next time it comes up: 3/4 of the steps after 0 correct, 1/2 after 1, 1/3 after 2, 1/5 after 3, none after 4+.
- Training data: GSM8K train split minus 300 held-out validation questions (prepare_train_data.py).
  The test split is never touched here.

Usage (GPU):  python train_grpo.py --model openbmb/MiniCPM5-1B --out runs/final_grpo
Pilot:        python train_grpo.py --max-steps 25 --out runs/pilot
Several GPUs: accelerate launch --num_processes N train_grpo.py ...   (same 64 x 8 per step, split over N GPUs)
Continue:     python train_grpo.py --out runs/final_grpo --resume [runs/final_grpo/checkpoint-K] --epochs 4
Mac smoke:    python train_grpo.py --smoke   (tiny model, no vLLM, 2 steps; checks the code path only)
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import argparse
import json
import os
import statistics
from pathlib import Path

from datasets import Dataset

from grading import PROMPT_SUFFIX
from grpo_reward import RewardConfig, correct_flags, count_groups, group_rewards, stop_tokens
from hints import HintState, hinted_question

HERE = ROOT


def load_rows(path: Path, limit=None):
    rows = [json.loads(l) for l in open(path)]
    rows = rows[:limit] if limit else rows
    return Dataset.from_list([
        dict(prompt=[{"role": "user", "content": r["question"] + PROMPT_SUFFIX}], idx=r["idx"], gold=r["gold"],
             question=r["question"], steps=json.dumps(r["steps"]), ref_tokens=r["ref_tokens"])
        for r in rows
    ])


STOPS = {"list": None}  # per-completion stop lines for the batch being generated, set by HintGRPOTrainer


def per_prompt_params(sampling_params, n_prompts: int, stops):
    """One SamplingParams per prompt, each cut at its own question's stop line (vLLM accepts a list)."""
    if stops is None or len(stops) != n_prompts or isinstance(sampling_params, list):
        return sampling_params
    out = []
    for s in stops:
        sp = sampling_params.clone()
        sp.max_tokens = min(sp.max_tokens, int(s))
        out.append(sp)
    return out


def patch_vllm(backend: str | None):
    """TRL builds the vLLM engine itself. Wrap it to (1) set the attention backend (Triton avoids the FlashAttention
    PTX error seen on the RTX 5090 with driver 580) and (2) give every prompt its own max_tokens."""
    import trl.generation.vllm_generation as vg

    orig = vg.LLM

    def LLM(*a, **kw):
        if backend:
            kw.setdefault("attention_config", {"backend": backend})
        llm = orig(*a, **kw)
        gen = llm.generate

        def generate(prompts, sampling_params=None, **k):
            return gen(prompts, sampling_params=per_prompt_params(sampling_params, len(prompts), STOPS["list"]), **k)

        llm.generate = generate
        return llm

    vg.LLM = LLM


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def resume_checkpoint(args) -> str | None:
    """--resume (latest checkpoint in --out) or --resume PATH (a specific one, e.g. an epoch-end checkpoint)."""
    if not args.resume:
        return None
    if args.resume is not True:
        return args.resume
    from transformers.trainer_utils import get_last_checkpoint

    ck = get_last_checkpoint(args.out)
    if ck is None:
        raise SystemExit(f"--resume: no checkpoint in {args.out}")
    return ck


def share_ddp_gradient_memory():
    """Multi-GPU: let DDP's gradient buckets share memory with the gradients instead of keeping a second fp32 copy
    (~4.4 GB per GPU for this model). Standard PyTorch option (gradient_as_bucket_view); transformers does not expose
    it, so set it on the kwargs handler it builds."""
    import transformers.trainer as tt

    orig = tt.DistributedDataParallelKwargs

    def ddp_kwargs(**kw):
        kw.setdefault("gradient_as_bucket_view", True)
        return orig(**kw)

    tt.DistributedDataParallelKwargs = ddp_kwargs


def build(args, resume_from=None):
    from accelerate.utils import gather_object
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # hint state must match the weights we resume from, not whatever was saved last
    hints = HintState(Path(args.hint_state) if args.hint_state else
                      Path(resume_from) / "hint_state.json" if resume_from else out / "hint_state.json")
    hints.path = out / "hint_state.json"
    rcfg = RewardConfig(base=args.base, extra=args.extra, stop_mult=args.stop_mult, stop_min=args.stop_min,
                        bonus=args.bonus, floor=args.floor)

    class HintGRPOTrainer(GRPOTrainer):
        """Swaps in hinted prompts for questions the model could not solve last time (training only)."""

        def _generate_and_score_completions(self, inputs):
            new = []
            for x in inputs:
                x = dict(x)
                last = hints.get(x["idx"]) if (self.model.training and not args.no_hints) else None
                q, frac = hinted_question(x["question"], json.loads(x["steps"]), last, shift=args.hint_shift,
                                          gold=x["gold"] if args.mask_gold_hints else None)
                x["prompt"] = [{"role": "user", "content": q + PROMPT_SUFFIX}]
                x["hint_level"] = last if frac > 0 else -1  # -1 = plain; else correct count that set the hint
                x["ref_eff"] = max(int(x["ref_tokens"] * (1 - frac)), rcfg.min_ref)
                new.append(x)
            STOPS["list"] = [stop_tokens(x["ref_eff"], rcfg) for x in new]
            try:
                return super()._generate_and_score_completions(new)
            finally:
                STOPS["list"] = None

    trainer_ref = {}

    def reward_fn(prompts, completions, completion_ids, idx, gold, ref_eff, ref_tokens, hint_level, log_metric=None,
                  **_):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        n_tok = [len(ids) for ids in completion_ids]
        trunc = [n >= args.max_completion for n in n_tok]
        correct = correct_flags(texts, n_tok, trunc, gold, ref_eff, rcfg)
        # A question's 8 attempts can be split over GPUs: count each group over all of them, so the allowance and
        # the hint state are the same everywhere (on one GPU this is a no-op).
        groups = count_groups(gather_object(list(zip(idx, correct))))
        if any(g["n"] != args.group for g in groups.values()):
            print(f"WARNING: group sizes {sorted({g['n'] for g in groups.values()})} != {args.group}")
        rewards, groups = group_rewards(texts, n_tok, trunc, gold, ref_eff, idx, rcfg, correct=correct, groups=groups)
        training = trainer_ref["t"].model.training
        if training:
            for k, g in groups.items():
                hints.update(k, g["correct"], g["n"])
        if log_metric:
            correct = [r > 0 for r in rewards]
            plain = [h < 0 for h in hint_level]
            log_metric("acc", statistics.mean(correct))
            log_metric("acc_plain", statistics.mean([c for c, p in zip(correct, plain) if p] or [0]))
            log_metric("tokens_mean", statistics.mean(n_tok))
            log_metric("within_5x", statistics.mean(
                [c and n <= 5 * r for c, n, r, p in zip(correct, n_tok, ref_tokens, plain) if p] or [0]))
            log_metric("unfinished", statistics.mean(
                [t or n >= stop_tokens(r, rcfg) for t, n, r in zip(trunc, n_tok, ref_eff)]))
            by_group = {}
            for k, r in zip(idx, rewards):
                by_group.setdefault(k, set()).add(round(r, 6))
            # groups where every attempt got the same reward have zero advantage and teach nothing
            log_metric("groups_all_same", statistics.mean(len(s) == 1 for s in by_group.values()))
            log_metric("groups_all_wrong", statistics.mean(g["correct"] == 0 for g in groups.values()))
            log_metric("hinted_share", 1 - statistics.mean(plain))
            if training:
                for k, v in hints.counts().items():
                    log_metric(f"questions_hinted_after_{k}_correct", v)
        return rewards

    class Checkpoints(TrainerCallback):
        """- Every epoch end: a full checkpoint (weights, optimizer, scheduler, RNG, hint state), marked EPOCH_END,
             kept for good, so training can be continued later from any epoch.
           - Every --save-every steps: a checkpoint for validation. Only the newest of these keeps its optimizer state
             (for crash recovery); older ones keep weights only, to save disk (~9 GB of optimizer state each)."""

        epoch_end_steps = set()

        def on_step_begin(self, a, state, control, **kw):
            if state.global_step == 0 and state.is_world_process_zero:
                w = trainer_ref["t"].model_wrapped
                print(f"[setup] gpus={world_size()} wrapper={type(w).__name__} "
                      f"gradient_as_bucket_view={getattr(w, 'gradient_as_bucket_view', None)}", flush=True)

        def on_epoch_end(self, a, state, control, **kw):
            if abs(state.epoch - round(state.epoch)) > 1e-3:   # run stopped early by --max-steps: not an epoch end
                return control
            control.should_save = True
            self.epoch_end_steps.add(state.global_step)
            return control

        def on_save(self, a, state, control, **kw):
            if not state.is_world_process_zero:
                return
            hints.save()
            ck = out / f"checkpoint-{state.global_step}"
            if not ck.exists():
                return
            hints.save(ck / "hint_state.json")
            if state.global_step in self.epoch_end_steps:
                (ck / "EPOCH_END").write_text(f"epoch {round(state.epoch)}\n")
            for old in out.glob("checkpoint-*"):
                if old != ck and not (old / "EPOCH_END").exists():
                    for f in ("optimizer.pt", "scheduler.pt"):
                        (old / f).unlink(missing_ok=True)

    smoke = args.smoke
    cfg = GRPOConfig(
        output_dir=str(out),
        # --- GRPO ---
        num_generations=args.group,
        loss_type="dr_grpo",
        scale_rewards=False,
        beta=0.0,
        epsilon=0.2,
        epsilon_high=0.28,
        temperature=0.9,                       # MiniCPM5 thinking-mode sampling, same as the evaluation
        top_p=0.95,
        top_k=512,                             # TRL needs a bound for its vLLM-vs-trainer sampling correction;
                                               # at top_p 0.95 the kept set is far smaller anyway, so no real effect
        max_completion_length=args.max_completion,
        chat_template_kwargs={"enable_thinking": True},
        # --- batch: questions_per_step x group completions per optimizer step ---
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.questions_per_step * args.group // (args.micro_batch * world_size()),
        # --- optimizer ---
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=args.warmup,
        max_grad_norm=1.0,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=not smoke,
        gradient_checkpointing=not smoke,
        model_init_kwargs={"dtype": "float32"},  # fp32 master weights; bf16 autocast for compute
        # --- generation backend ---
        use_vllm=not smoke,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_enable_sleep_mode=True,
        vllm_max_model_length=args.max_completion + 512,
        # --- logging / saving ---
        logging_steps=1,
        log_completions=True,
        num_completions_to_print=2,
        save_strategy="steps",
        save_steps=args.save_every,
        save_only_model=args.save_only_model,
        save_total_limit=args.keep_checkpoints,
        report_to=args.report_to,
        seed=args.seed,
        use_cpu=smoke,
    )
    train = load_rows(HERE / args.train_file, limit=args.limit)
    trainer = HintGRPOTrainer(
        model=args.model,
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=train,
        callbacks=[Checkpoints()],
    )
    trainer_ref["t"] = trainer
    return trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openbmb/MiniCPM5-1B", help="start checkpoint (final or -SFT)")
    ap.add_argument("--out", default="runs/final_grpo")
    ap.add_argument("--group", type=int, default=8, help="attempts per question (G)")
    ap.add_argument("--questions-per-step", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=4, help="completions per forward/backward pass")
    ap.add_argument("--max-completion", type=int, default=4096, help="global ceiling; each question stops earlier")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0 (use for the pilot)")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--save-only-model", action="store_true", help="skip saving optimizer/scheduler states to save disk")
    ap.add_argument("--keep-checkpoints", type=int, default=None)
    ap.add_argument("--vllm-mem", type=float, default=0.45,
                    help="share of GPU memory for vLLM while generating (it sleeps during the update)")
    ap.add_argument("--attn", default=os.environ.get("VLLM_ATTN"), help="e.g. TRITON_ATTN on the RTX 5090")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training questions")
    ap.add_argument("--no-hints", action="store_true")
    ap.add_argument("--train-file", default="data/train.jsonl", help="e.g. data/train_epoch3.jsonl")
    ap.add_argument("--hint-state", default=None,
                    help="start from this hint_state.json (e.g. the previous run's epoch-end checkpoint)")
    ap.add_argument("--hint-shift", type=int, default=0, help="hint this many levels less than the table")
    ap.add_argument("--mask-gold-hints", action="store_true", help="never show a hint step stating the answer")
    ap.add_argument("--base", type=float, default=5.0)
    ap.add_argument("--extra", type=float, default=5.0)
    ap.add_argument("--stop-mult", type=float, default=10.0, help="stop line = max(stop_mult x ref, stop_min)")
    ap.add_argument("--stop-min", type=int, default=1500)
    ap.add_argument("--bonus", type=float, default=0.1, help="max extra reward for short correct answers")
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--report-to", default="none", help="none | tensorboard | wandb")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", nargs="?", const=True, default=None,
                    help="continue from the latest checkpoint in --out, or from the checkpoint PATH given; raise "
                         "--epochs to train past the original end")
    ap.add_argument("--smoke", action="store_true", help="CPU code-path check with a tiny model")
    args = ap.parse_args()

    # Continuing a run: reuse its saved settings for everything not given on this command line, so a resumed run
    # cannot silently switch to defaults (e.g. a different batch, stop line or reward).
    saved = Path(args.out) / "run_args.json"
    if args.resume and saved.exists() and not args.smoke:
        given = {a.split("=")[0].lstrip("-").replace("-", "_") for a in __import__("sys").argv[1:] if a.startswith("--")}
        old = json.loads(saved.read_text())
        for k, v in old.items():
            if hasattr(args, k) and k not in given and k not in ("resume",):
                setattr(args, k, v)
        print(f"[resume] settings from {saved}; overridden here: {sorted(given - {'resume', 'out'})}", flush=True)

    if args.smoke:
        args.model = "Qwen/Qwen3-0.6B-Base" if args.model == "openbmb/MiniCPM5-1B" else args.model
        args.group, args.questions_per_step, args.micro_batch = 4, 2, 4
        # 4 questions, 2 per step = 2 steps per epoch; 2 epochs unless --epochs is given (to test resuming)
        args.max_completion, args.limit, args.save_every = 48, 4, 3
        args.epochs = args.epochs if "--epochs" in " ".join(__import__("sys").argv) else 2
        args.out = "runs/smoke"
    else:
        patch_vllm(args.attn)

    total = args.questions_per_step * args.group
    if total % (args.micro_batch * world_size()):
        raise SystemExit(f"{total} completions per step must divide by micro-batch x GPUs = "
                         f"{args.micro_batch} x {world_size()}")
    (Path(args.out)).mkdir(parents=True, exist_ok=True)
    resume_from = resume_checkpoint(args)
    if int(os.environ.get("RANK", "0")) == 0:
        (Path(args.out) / "run_args.json").write_text(json.dumps(
            dict(vars(args), gpus=world_size(), resumed_from=resume_from), indent=2))
    if world_size() > 1:
        share_ddp_gradient_memory()
    trainer = build(args, resume_from)
    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(Path(args.out) / "final"))


if __name__ == "__main__":
    main()
