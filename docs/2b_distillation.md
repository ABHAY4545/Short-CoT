# MiniCPM5-2B Concise Teacher & 1B Distillation Experiments

**Goal:** Improve MiniCPM5-1B's reasoning quality and style (beyond GRPO epoch 3's **82.2% test / 88.7% val** accuracy) by first cutting MiniCPM5-2B's verbosity with GRPO so it becomes a low-NLL, same-family teacher, then comparing **Off-Policy SFT** and **On-Policy Distillation (OPD)** in a 2×2 factorial design.

**Hardware:** 1× NVIDIA A100-SXM4-80GB (Vast.ai, \$1.114/hr + \$0.04/GB ingress, \$0.053/GB egress).
**Stack:** `torch 2.14.0+cu130`, `vllm 0.35.0`, `transformers 5.25.1`, `trl 1.20.0`.
**Student start:** `MrFearless45/minicpm5-1b-grpo-epoch3` (`epoch3_step52_bf16`).

---

## 1. Stage A — Reducing MiniCPM5-2B Verbosity with GRPO

MiniCPM5-2B shares the exact same tokenizer (`vocab_size=130560`, `eos_token_id=[1, 130073]`) and pretraining family as MiniCPM5-1B, making it a natural teacher — but out of the box it overthinks heavily (**1,313 mean tokens**, **9.4% unfinished** on held-out `val`).

### Training Setup (`grpo/run_train.sh 2b --max-steps 56`)
- **Model:** `openbmb/MiniCPM5-2B` (~2.52B params, `fp32` master weights + `bf16` autocast, colocated vLLM)
- **Batch / LR:** 64 questions × 8 attempts/step (`--micro-batch 2 --vllm-mem 0.35`), `lr=1e-6`, `beta=0`, Dr. GRPO
- **Reward:** `core/grpo_reward.py` (`base=5.0, extra=5.0, bonus=0.1, stop_min=1500`)
- **Duration:** 56 steps (0.5 epoch) in **1h 28m 56s** (133 s/step at step 1 → ~70 s/step by step 56)

### Held-out `val` Results (300 questions × 4 attempts = 1,200)

| Model (`val`) | Acc | Unfin | Mean tok | Med tok | Med/Ref | ≤1× | ≤2× | ≤3× | ≤4× | ≤5× | `check` | `eq≥2` | `hesit` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `minicpm2b_think` (base) | 88.2% | 9.4% | 1,313 | 780 | 8.80× | 0.0% | 2.2% | 7.6% | 17.1% | 25.2% | 67.2% | 91.2% | 2.33 |
| `2b_mid_step5` | 90.2% | 7.2% | 1,221 | 734 | 8.01× | 0.0% | 1.9% | 8.5% | 18.2% | 28.2% | 66.2% | 89.8% | 2.08 |
| `2b_mid_step10` | 92.3% | 4.0% | 879 | 485 | 5.26× | 0.5% | 6.2% | 20.8% | 34.2% | 46.4% | 50.7% | 83.6% | 1.43 |
| **`2b_mid_step15`** | **94.1%** | 1.5% | **508** | 276 | **2.97×** | 3.8% | 26.0% | 49.8% | 63.4% | 72.6% | **20.3%** | **67.6%** | **0.78** |
| **`2b_mid_step20`** | **93.9%** | **0.5%** | **350** | **213** | **2.29×** | 6.8% | 41.0% | 65.2% | 78.4% | **84.8%** | **8.7%** | **57.9%** | **0.44** |
| `minicpm5_2b_grpo_step28` | 92.7% | 0.3% | 217 | 143 | 1.54× | 17.7% | 65.7% | 82.5% | 88.5% | 90.2% | 1.8% | 43.5% | 0.21 |
| `minicpm5_2b_grpo_step56` | 93.4% | 0.0% | 164 | 115 | 1.27× | 30.8% | 79.2% | 88.2% | 91.6% | 92.0% | 1.3% | 40.2% | 0.15 |

**Key findings:**
- Half an epoch of GRPO lifted MiniCPM5-2B by **+5.2 points** on held-out `val` (**88.2% → 93.4%**), eliminated truncation (**9.4% → 0.0%**), and cut mean tokens by **−87.5%** (**1,313 → 164 tokens**, `1.27×` median GSM8K reference length).
- `checkpoint-56` beat `checkpoint-28` on accuracy (+0.7 pts), unfinished rate (0.0% vs 0.3%), and length with nearly identical trace structure, so **`checkpoint-56`** was selected as the teacher.

---

## 2. Teacher–Student Alignment (1B Student NLL)

Measured `epoch3_step52_bf16` student NLL across 100 correct `val` traces per teacher (compared against the earlier external teacher pilot):

| Teacher | 1B Student NLL | Perplexity | Notes |
|---|---|---|---|
| DeepSeek (earlier pilot) | 2.64 | 14.0 | External family |
| Kimi (earlier pilot) | 1.96 | 7.1 | External family |
| Base MiniCPM5-2B (1,313 tok) | 1.083 | 2.95 | Same family, but verbose rambling clashes with concise 1B |
| GLM-5.3 (earlier pilot) | 0.86 | 2.36 | External family (SFT collapsed to 58.1% test) |
| MiniCPM5-2B GRPO `step28` (217 tok) | 0.615 | 1.85 | Same family + concise |
| **MiniCPM5-2B GRPO `step56` (164 tok)** | **0.582** | **1.79** | **Lowest NLL — nearly half of base 2B** |

**Key insight:** Same-family alone was *not* enough — base MiniCPM5-2B actually had **higher** student NLL (`1.083`) than GLM-5.3 (`0.86`) because the 1B student had already been GRPO-trained not to ramble. Running GRPO on 2B cut student NLL nearly in half (`1.083 → 0.582`).

---

## 3. Stage B — 2×2 Distillation Experiments (1B Student from Concise 2B Teacher)

### Data Prep (`distill_2b/run_both.sh`, strictly on `data/train.jsonl`, `val.jsonl` held out)
- **Trace generation:** `checkpoint-56` sampled 4× per question across 7,173 training questions + 281 hinted retries = **29,816 traces** (5.7 min on A100-80GB).
- **Off-policy SFT set (`selected.jsonl`):** **7,213** clean traces (median `107` tokens; 6,087 stable, 554 mid, 572 hard).
- **On-policy OPD prompt set (`opd_train.jsonl`):** **6,647 / 7,173** (92.7%) questions where `checkpoint-56` got **≥3/4 plain attempts correct**, ensuring ~98–99% teacher reliability during reverse-KL scoring.

### Experimental Matrix (`results/val/distill_2b`, 300 × 4 = 1,200)

| # | Model | Method | Val Acc | pass@4 | Unfin | Mean tok | Med/Ref | ≤2× | ≤5× | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `student_epoch3` | 1B GRPO epoch 3 (baseline) | **88.7%** | — | 0.3% | 337 | 2.32× | 35.9% | 81.6% | Done |
| 1 | `exp1_offpolicy` | 1B → Off-Policy SFT (`lr=5e-6`, 1 ep) | 75.9% | 92.0% | 0.0% | 140 | 1.15× | 66.3% | 75.4% | Done |
| 2 | `exp2_onpolicy` | 1B → On-Policy OPD (`beta=1.0`, `lr=2e-6`, 1 ep) | **82.2%** | **94.7%** | 0.2% | 150 | 1.13× | **73.8%** | **81.7%** | Done |
| 3 | `exp3_off_then_on` | `exp1` → On-Policy OPD (`beta=1.0`, `lr=2e-6`, 1 ep) | **82.0%** | — | 0.0% | 153 | 1.20× | 70.8% | 80.8% | Done |
| 4 | `exp4_on_then_off` | `exp2` → Off-Policy SFT (`lr=2e-6`, 1 ep) | 76.0% | **94.7%** | 0.1% | 152 | 1.15× | 67.4% | 75.5% | Done |
| 5a | `exp5_opd_step28_s56` | 1B → OPD from `step28` (217 tok, half ep) | **84.2%** | **95.7%** | 0.3% | 216 | 1.60× | 60.2% | **82.6%** | Done |
| 5b | `exp5_opd_step28_final` | 1B → OPD from `step28` (217 tok, 1 ep) | **84.8%** | **96.3%** | 0.2% | 203 | 1.47× | 63.4% | **82.9%** | Done |
| 6a | `exp6_opd_base2b_s56` | 1B → OPD from base `MiniCPM5-2B` (`lr=1e-6`, 0.5 ep) | **86.4%** | **96.0%** | 5.1% | 837 | 4.89× | 3.4% | 48.9% | Done |
| 6b | `exp6_opd_base2b_final` | 1B → OPD from base `MiniCPM5-2B` (`lr=1e-6`, 1 ep) | **86.7%** | 94.3% | 3.7% | 870 | 5.35× | 4.2% | 45.1% | Done |
| 7a | `exp7_opd_step15_s56` | 1B → OPD from `step15` (508 tok, 0.5 ep) | 84.4% | 95.7% | 1.2% | 458 | 2.94× | 23.4% | 71.8% | Done |
| 7b | `exp7_opd_step15_final` | 1B → OPD from `step15` (508 tok, 1 ep) | 84.7% | — | 1.8% | 499 | 2.87× | 26.8% | 71.2% | Done |
| 9a | `exp9_opd_grpo_s28` | `exp5_opd_step28` → +28 steps GRPO (`--bonus 0`) | 85.8% | 96.0% | 0.3% | 274 | 1.83× | 51.4% | 81.0% | Done |
| 9b | **`exp9_opd_grpo_s56`** | **`exp5_opd_step28` → +56 steps GRPO (`--bonus 0`)** | **87.4%** | **97.0%!** | 0.6% | **282** | **1.96×** | **48.2%** | **83.2%!** | **Done** |
| 10 | `exp10_opd_grpo_hard_s25` | `exp9_s56` → +25 steps hard-mix GRPO (`--bonus 0`) | 86.7% | **97.3%!** | 0.2% | 272 | 2.00× | 46.7% | 81.3% | Done |

### Key Takeaways from the 2×2 Matrix
1. **On-Policy beats Off-Policy by +6.2 points — and the effect is completely order-symmetric:**
   - Ending on **Off-Policy SFT**: `exp1` = **75.9%**, `exp4 (On→Off)` = **76.0%**
   - Ending on **On-Policy OPD**: `exp2` = **82.2%**, `exp3 (Off→On)` = **82.0%**
   - OPD completely repaired the −6.3 pt damage from Off-Policy SFT (`75.9% → 82.0%`), while applying SFT right after OPD immediately re-inflicted the exact same −6.2 pt drop (`82.2% → 76.0%`).
2. **Same-family 2B SFT beat GLM-5.3 SFT, but a 164-token 2B teacher still compresses 1B past its accuracy knee:**
   - All 4 distilled models landed at **140–153 mean tokens (`1.13–1.20×` ref)** — less than half of `student_epoch3`'s `337` tokens (`2.32×` ref).
   - `exp2_onpolicy` actually matched `student_epoch3` on `≤5×` accuracy (**81.7% vs. 81.6%**) and doubled `≤2×` accuracy (**73.8% vs. 35.9%**) with **94.7% pass@4**, but overall `pass@1` still fell −6.5 pts (`88.7% → 82.2%`) because a 1B model needs more intermediate self-checking tokens than a 2B model does.
   - **Next natural hypothesis:** On-Policy Distillation from a **less-compressed 2B teacher** (e.g., 2B GRPO with `--bonus 0` targeting ~300–400 tokens, or combining OPD reverse-KL with verifiable GSM8K GRPO reward so 1B keeps enough tokens to hit **>88.7% val / >82.2% test**).

---

## 4. Final GSM8K Test-Set Result (1,319 questions × 4 attempts = 5,276)

| Model (GSM8K test, 1,319 × 4) | Accuracy | pass@4 | 0/4 unsolvable | Unfinished | Mean tokens | Median | ≤5× ref | Hesitations |
|---|---|---|---|---|---|---|---|---|
| MiniCPM5-1B (base, thinking on) | 74.1% | 86.0% | 185 | 20.2% | 1,780 | 1,158 | 19.4% | 6.2 |
| GRPO Epoch 1 (step 112) | 79.7% | 92.3% | 102 | 0.9% | 393 | 256 | 73.4% | 0.8 |
| GRPO Epoch 2 (step 224) | 79.7% | 92.3% | 101 | 0.6% | 284 | 173 | 76.8% | 0.7 |
| GRPO Epoch 3 (step 52) | **82.2%** | 92.2% | 103 | 1.0% | 384 | 213 | 75.8% | 1.2 |
| GLM-5.3 off-policy SFT | 58.1% | — | — | — | 262 | — | — | — |
| GLM-5.3 SFT + 2 rounds GRPO | 70.7% | — | — | — | 277 | — | — | — |
| Self-distillation (epoch 3) | 81.2% | — | — | — | 311 | — | — | — |
| **`exp9_opd_grpo_s56` (2B OPD + 0.5 ep GRPO)** | 80.8% | **93.1% (+0.9!)** | **91 (−12!)** | **0.6%** | **323 (−16%)** | **183** | **76.1%** | **0.7** |

## 5. Saved Artifacts & Checkpoints
- **Private HF (2B concise teacher, step 56):** `https://huggingface.co/MrFearless45/minicpm5-2b-grpo-step56`
- **Private HF (1B best OPD+GRPO, bf16):** `https://huggingface.co/MrFearless45/minicpm5-1b-opd2b-grpo`
- **Local eval JSONLs (all `val` + `test`):** `results/distill_2b_session/`
