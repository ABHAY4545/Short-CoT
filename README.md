# Short-CoT

Cutting reasoning-token waste in small thinking models (**MiniCPM5-1B** & **MiniCPM5-2B** on GSM8K) using **GRPO**, **Off-Policy SFT**, and **On-Policy Distillation (OPD)**.

- **Article (Substack):** [Wait, Let Me Think About That — Actually, Never Mind, I’m Good](https://abhaykarpe.substack.com/p/wait-let-me-think-about-that-actually)
- **Models (Hugging Face):** [`MrFearless45/MiniCPM5-Short-CoT`](https://huggingface.co/MrFearless45/MiniCPM5-Short-CoT) — contains all 3 checkpoints in subfolders: `minicpm5-1b-grpo-epoch3` (best `pass@1`: **82.2%**), `minicpm5-1b-opd2b-grpo` (best `pass@4`: **93.1%**), and `minicpm5-2b-grpo-step56` (**93.4%** val @ `164` tok)

> **Headline result:**
> - **MiniCPM5-1B + 3 epochs GRPO:** `74.1%` → **`82.2%`** test accuracy (**+8.1 pts**) while cutting mean reasoning tokens **`1,780` → `384`** (**−78%**).
> - **MiniCPM5-2B + 0.5 epoch GRPO:** `88.2%` → **`93.4%`** held-out val accuracy (**+5.2 pts**; peak **`94.1%`** at step 15) while cutting tokens **`1,313` → `164`** (**−87.5%**, `0.0%` unfinished).
> - **Distillation vs. On-Policy RL:** Across 10 controlled distillation experiments (external GLM-5.3 SFT, self-distillation, same-family concise 2B off-policy SFT, and 2B on-policy reverse-KL across 4 teacher lengths), **pure distillation never beat on-policy GRPO on `pass@1`**. However, **On-Policy Distillation beat Off-Policy SFT by +6.2 pts** (`82.2%` vs. `75.9%` val), and **2B OPD + 0.5 epoch GRPO broke the 3-epoch `pass@4` ceiling (`92.2%` → `93.1%`, unlocking 12 new unseen test questions)** at 16% fewer tokens (`323` vs. `384`).

---

## Full Results Summary (GSM8K Test Set, 1,319 × 4 = 5,276 attempts)

| Stage | Model | pass@1 | pass@4 | 0/4 unsolvable | Mean tokens | Unfinished | ≤5× ref |
|---|---|---|---|---|---|---|---|
| 1. Baseline | MiniCPM5-1B (thinking on) | 74.1% | 86.0% | 185 | 1,780 | 20.2% | 19.4% |
| 2. GRPO | Epoch 1 (step 112) | 79.7% | 92.3% | 102 | 393 | 0.9% | 73.4% |
| 2. GRPO | Epoch 2 (step 224) | 79.7% | 92.3% | 101 | 284 | 0.6% | 76.8% |
| 2. GRPO | **Epoch 3 (step 52, `--bonus 0`)** | **82.2%** | 92.2% | 103 | 384 | 1.0% | 75.8% |
| 3. Self-Distill | Epoch 3 + self-distillation SFT | 81.2% | — | — | 311 | — | — |
| 4. External Teacher | GLM-5.3 off-policy SFT (`NLL 0.86`) | 58.1% | — | — | 262 | — | — |
| 4. External Teacher | GLM-5.3 SFT + 2 rounds GRPO | 70.7% | — | — | 277 | — | — |
| 5. Same-Family 2B | **2B OPD (`step28`) + 0.5 ep GRPO** | 80.8% | **93.1%** | **91 (−12)** | **323** | **0.6%** | **76.1%** |

### Stage 5 Highlights: Concise MiniCPM5-2B Teacher & 2×2 Distillation (Held-Out `val`, 300 × 4)

- **GRPO on MiniCPM5-2B** cut 1B student NLL on 2B traces nearly in half (**`1.083` → `0.582`**, well below GLM-5.3's `0.86`) while lifting 2B from `88.2%` (`1,313` tok) → **`94.1%`** (`508` tok, step 15) / **`93.4%`** (`164` tok, step 56).
- **2×2 Off-Policy vs. On-Policy Distillation** (using `2B step56` as teacher):
  - Ending on **Off-Policy SFT:** `75.9%` (`Off`) and `76.0%` (`On → Off`)
  - Ending on **On-Policy OPD (`beta=1.0`, reverse-KL):** `82.2%` (`On`) and `82.0%` (`Off → On`)
- **Teacher-verbosity spectrum (OPD):** `step56` (164 tok) → `82.2%`, `step28` (217 tok) → `84.8%` (`96.3%` pass@4), `step15` (508 tok) → `84.7%`, `base 2B` (1,313 tok) → `86.7%` (`90.0%` when finished, `3.7%` timeouts).
- **OPD + GRPO polish (`--bonus 0`):** `84.8%` → **`87.4%` val** (`97.0%` pass@4, `282` tok) → **`80.8%` test / `93.1%` pass@4** (`323` tok).

Full write-ups:
- [docs/report.md](docs/report.md) — Stages 1–4 full report (baselines, GRPO epochs 1–3, self-distillation, GLM-5.3)
- [docs/2b_distillation.md](docs/2b_distillation.md) — Stage 5 full report (MiniCPM5-2B GRPO, NLL study, 2×2 Off/On-Policy OPD, OPD+GRPO)
- [docs/observations.md](docs/observations.md) — Detailed diagnostic notes & design decisions

---

## Repository Layout

```text
core/          Shared grading, verifiable length-aware GRPO reward, leak-free hints,
               vLLM evaluation harness (eval_baselines.py), SFT trainer, unit tests
baselines/     Stage 1: baseline diagnostics & peer model comparisons
grpo/          Stage 2: Dr. GRPO training (1B & 2B), data split builder, live progress
self_distill/  Stage 3: rejection sampling & structure-aware trace selection
glm_distill/   Stage 4: external teacher NLL pilot & GLM-5.3 off-policy distillation
distill_2b/    Stage 5: MiniCPM5-2B On-Policy Distillation (TRL DistillationTrainer),
               2x2 runner, length-ratio breakdown (<=1x..<=5x), vertical sample viewer
setup/         Reproducible GPU box setup scripts (pinned vLLM / TRL / Transformers)
docs/          Full experiment reports & observations
```

---

## Quick Start

### 1. Environment & Unit Tests
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Verify grading & reward logic locally (CPU, <2s)
python core/test_grading.py
python core/test_reward.py
```

### 2. Prepare GSM8K Train / Held-Out Val Split
```bash
# Builds data/train.jsonl (7,173) and data/val.jsonl (300 held-out, never trained on)
python grpo/prepare_train_data.py
```

### 3. Run GRPO (1B or 2B)
```bash
# MiniCPM5-1B (2x A100 40 GB or 1x 80 GB)
bash grpo/run_train.sh final

# MiniCPM5-2B (1x A100/H100 80 GB, 0.5 epoch = 56 steps)
bash grpo/run_train.sh 2b --max-steps 56
```

### 4. Run 2×2 Distillation from Concise 2B Teacher (Off-Policy SFT & On-Policy OPD)
```bash
bash distill_2b/run_2x2.sh all4 <PATH_TO_2B_TEACHER> <PATH_TO_1B_STUDENT>

# Inspect length ratios (<=1x..<=5x ref) across checkpoints
python distill_2b/length_ratios.py results/val/distill_2b
```

### 5. Evaluate on GSM8K Test Set (run once per chosen checkpoint)
```bash
python core/eval_baselines.py --split test --out results/test_eval \
  --checkpoint my_model=<PATH_TO_CHECKPOINT> --configs my_model
```
