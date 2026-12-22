# Short-CoT: Cutting Overthinking in 1B–2B Reasoning Models — Why On-Policy RL Beat Every Distillation Variant (and the One Metric Distillation Won)

Small reasoning models have an ironic failure mode: **they find the right answer, and then talk themselves out of it.**

On GSM8K, `openbmb/MiniCPM5-1B` is **92.9% accurate when it finishes** — yet its overall accuracy is only **74.1%**, because **20.2%** of its attempts loop on *"wait… let me double-check…"* until they hit the 4,096-token ceiling. Over **52.6%** of all tokens it generates are written *after* the correct number has already appeared in its `<think>` block.

In this write-up, I share the full experimental arc of **[Short-CoT](https://github.com/MrFearless45/Short-CoT)**: how 3 epochs of verifiable **GRPO** cut MiniCPM5-1B's reasoning tokens by **78%** while lifting test accuracy from **74.1% → 82.2%**, why **every** distillation variant we tried afterward — from frontier off-policy SFT (GLM-5.3) to same-family **On-Policy Distillation (OPD)** from a GRPO-trimmed MiniCPM5-2B teacher — still failed to beat on-policy GRPO on `pass@1`, and the **one metric where 2B On-Policy Distillation actually broke a 3-epoch RL ceiling (`pass@4`: 92.2% → 93.1%)**.

**Released Checkpoints (Hugging Face):**
- [`MrFearless45/minicpm5-1b-grpo-epoch3`](https://huggingface.co/MrFearless45/minicpm5-1b-grpo-epoch3) — Best overall 1B model (**82.2%** GSM8K test, `384` mean tokens, −78%)
- [`MrFearless45/minicpm5-1b-opd2b-grpo`](https://huggingface.co/MrFearless45/minicpm5-1b-opd2b-grpo) — Best `pass@4` 1B model (**93.1%** `pass@4`, **80.8%** `pass@1`, `323` mean tokens)
- [`MrFearless45/minicpm5-2b-grpo-step56`](https://huggingface.co/MrFearless45/minicpm5-2b-grpo-step56) — Concise 2B teacher (**93.4%** held-out val, `164` mean tokens, `0.0%` unfinished)

---

## 1. The Diagnosis: MiniCPM5-1B Knows the Math, It Just Won't Stop

All test numbers below use the **full GSM8K test set (1,319 questions × 4 sampled attempts = 5,276 completions)**, thinking mode on, temperature `0.9`, top-p `0.95`, 4,096-token limit. A 300-question split of GSM8K train (`data/val.jsonl`) was held out for all checkpoint selection and ablations; the test set was only touched once per selected model.

Baseline diagnostics on `openbmb/MiniCPM5-1B`:
- **Accuracy:** `74.1%` (`pass@4`: `86.0%`), **mean tokens:** `1,780` (median `1,158` = **12.2×** the GSM8K worked solution).
- **Longer answers are *less* accurate:** `≤500` tokens = `97.9%`; `500–1,000` = `96.0%`; `1,000–2,000` = `90.1%`; `3,000–4,095` = `80.9%`.
- **67% of unfinished attempts (714 / 1,067) had already found the right answer** before running out of tokens.
- **Shortcuts failed:** Turning thinking off dropped accuracy to `67.1%` (−7 pts); prompting *"be concise"* was unreliable; an off-the-shelf community distilled GGUF was short but confidently wrong.

---

## 2. On-Policy RL (GRPO): −78% Tokens and +8.1 Points Accuracy

We trained MiniCPM5-1B using **Dr. GRPO** (`beta = 0`, no per-answer length normalization, DAPO clip-higher `0.2 / 0.28`, `G = 8` rollouts per question, batch `64 × 8`, `lr = 1e-6`) with TRL + colocated vLLM ([`grpo/train_grpo.py`](https://github.com/MrFearless45/Short-CoT/blob/main/grpo/train_grpo.py)).

Three design details mattered most:
1. **Difficulty-scaled length allowance ([`core/grpo_reward.py`](https://github.com/MrFearless45/Short-CoT/blob/main/core/grpo_reward.py)):** Wrong or unfinished answers score `0`. Correct answers within an allowance of `(5 + 5(1 − p)) × ref_tokens` (where `p` is the group's pass rate) score `1 + bonus · (1 − tokens/allowance)`, decaying linearly to `0.1` at a per-question stop line `max(10 × ref_tokens, 1,500)`. Correctness always beats brevity.
2. **Per-question vLLM stop lines:** We patched vLLM so each prompt stops at its own question's stop line rather than wasting rollouts to 4,096 tokens.
3. **Turning off the shortness bonus in Epoch 3 (`--bonus 0`) + leak-free hints ([`core/hints.py`](https://github.com/MrFearless45/Short-CoT/blob/main/core/hints.py)):** Epochs 1–2 compressed tokens from `1,780 → 284` (`79.7%` acc) but slightly hurt easy questions. In Epoch 3, setting `--bonus 0`, mixing harder questions with easy replay, and masking any hint step containing the gold number lifted test accuracy to **82.2%** (`384` mean tokens).

![GSM8K Test Set Pareto Frontier](figures/fig1_pareto_gsm8k_test.png)

| Stage | Model (GSM8K test, 1,319 × 4) | pass@1 | pass@4 | 0/4 unsolvable | Mean tok | Unfin | ≤5× ref |
|---|---|---|---|---|---|---|---|
| 1. Baseline | MiniCPM5-1B (thinking on) | 74.1% | 86.0% | 185 | 1,780 | 20.2% | 19.4% |
| 2. GRPO | Step 50 (pilot) | 78.4% | 92.3% | 102 | 502 | 1.6% | 66.2% |
| 2. GRPO | Epoch 1 (step 112) | 79.7% | 92.3% | 102 | 393 | 0.9% | 73.4% |
| 2. GRPO | Epoch 2 (step 224) | 79.7% | 92.3% | 101 | 284 | 0.6% | 76.8% |
| 2. GRPO | **Epoch 3 (step 52, `--bonus 0`)** | **82.2%** | 92.2% | 103 | 384 | 1.0% | 75.8% |
| 3. Self-Distill | Epoch 3 + self-distillation SFT | 81.2% | — | — | 311 | — | — |
| 4. External SFT | GLM-5.3 off-policy SFT | 58.1% | — | — | 262 | — | — |
| 4. External + RL | GLM-5.3 SFT + 2 rounds GRPO | 70.7% | — | — | 277 | — | — |
| 5. Same-Family | **2B OPD (`step28`) + 0.5 ep GRPO** | 80.8% | **93.1%** | **91 (−12)** | **323** | **0.6%** | **76.1%** |

---

## 3. Why External Distillation Collapsed — and Testing Every Fix with MiniCPM5-2B

In Stage 4, off-policy SFT from **GLM-5.3** (the lowest-NLL external teacher we tested: student NLL `0.86` vs. Kimi `1.96` and DeepSeek `2.64`) **collapsed 1B from 82.2% → 58.1%** — and even two full rounds of GRPO repair only recovered it to `70.7%`.

A natural objection is that GLM-5.3 failed for *avoidable* reasons:
1. **Cross-family mismatch** (different tokenizer, phrasing, and step granularity).
2. **Zero hesitations** (a frontier model doesn't need to double-check arithmetic; a 1B model copying that style becomes short and confidently wrong).
3. **Off-policy SFT** instead of **On-Policy Distillation (OPD)**.

To test every one of those hypotheses cleanly, we turned to **`openbmb/MiniCPM5-2B`**: exact same pretraining family and exact same `130,560`-token vocabulary as MiniCPM5-1B.

### Step 3a: First, Make MiniCPM5-2B Concise with GRPO
Base MiniCPM5-2B gets **88.2%** on held-out `val` (`89.4%` test), but rambles for **1,313 mean tokens** (`9.4%` unfinished). Crucially, our concise `epoch3` 1B student had an NLL of **`1.083`** on base 2B traces — *worse* than GLM-5.3 (`0.86`), because `epoch3` 1B no longer rambles!

Running our exact same GRPO recipe on MiniCPM5-2B (just **0.5 epoch = 56 steps** on 1× A100-80GB) produced a dramatic curve:
- **Peak accuracy at step 15:** **94.1%** (+5.9 pts over base 2B) at `508` tokens (`20.3%` explicit verification checks).
- **Length-matched at step 20:** **93.9%** at `350` tokens (`2.29×` median ref — matching 1B `epoch3`'s `337` tokens).
- **Ultra-concise at step 56:** **93.4%** at **`164` tokens** (`1.27×` median ref, **`0.0%` unfinished**), cutting 1B student NLL nearly in half (**`1.083` → `0.582`**).

![MiniCPM5-2B GRPO Curve and Teacher NLL](figures/fig2_2b_compression_and_nll.png)

### Step 3b: Controlled 2×2 Matrix — Off-Policy SFT vs. On-Policy Distillation (OPD)
With a same-family, `0.582`-NLL, `93.4%`-accurate teacher (`2B step56`), we ran a complete **2×2 factorial experiment** starting from `student_epoch3` (`88.7%` on held-out `val`) using [`distill_2b/run_2x2.sh`](https://github.com/MrFearless45/Short-CoT/blob/main/distill_2b/run_2x2.sh) and TRL's `DistillationTrainer` (`beta = 1.0`, full-vocabulary reverse-KL on live vLLM rollouts, [`distill_2b/train_opd.py`](https://github.com/MrFearless45/Short-CoT/blob/main/distill_2b/train_opd.py)). For OPD, we filtered `data/train.jsonl` to the **6,647 / 7,173 (92.7%)** questions where 2B got `≥3/4` plain attempts correct so teacher logprobs were ~98–99% reliable.

The 2×2 symmetry on held-out `val` (300 × 4) was striking:
- **Ending on Off-Policy SFT:** `75.9%` (`Off` only) and `76.0%` (`On → Off`).
- **Ending on On-Policy OPD:** `82.2%` (`On` only) and `82.0%` (`Off → On`).

**On-Policy Distillation decisively beat Off-Policy SFT by +6.2 points**, completely independent of order: OPD repaired the −6.3 pt SFT drop (`75.9% → 82.0%`), and SFT right after OPD immediately re-inflicted it (`82.2% → 76.0%`).

### Step 3c: Testing the Entire Teacher-Verbosity Spectrum
Why did even On-Policy OPD (`82.2%`) still sit below `student_epoch3` (`88.7%`)? One hypothesis was that `2B step56` (`164` tokens) compressed 1B past a 1B model's minimum thinking budget. So we swept OPD across **four** 2B teacher lengths (`164`, `217`, `508`, and `1,313` tokens):

![2x2 Matrix and Teacher Verbosity Spectrum](figures/fig3_distill_2x2_and_spectrum.png)

| Teacher (2B `val` tok) | Student OPD `val` acc | pass@4 | Student tok | Unfin | Acc when finished |
|---|---|---|---|---|---|
| `step56` (164 tok) | 82.2% | 94.7% | 150 | 0.2% | 82.4% |
| `step28` (217 tok) | 84.8% | **96.3%** | 203 | 0.2% | 85.0% |
| `step15` (508 tok) | 84.7% | 95.7% | 499 | 1.8% | 86.3% |
| `base 2B` (1,313 tok) | 86.7% | 96.0% | 870 | 3.7% | **90.0%** |
| **`step28` OPD + 0.5 ep GRPO (`--bonus 0`)** | **87.4%** | **97.0%** | **282** | **0.6%** | **87.9%** |
| *(baseline)* `student_epoch3` | **88.7%** | 97.0% | 337 | 0.3% | 89.0% |

**The mechanism became crystal clear:**
- Pure distillation (even on-policy, full-vocabulary reverse-KL from a same-family 94% teacher) has **no verifiable `1/0` correctness reward**.
- `student_epoch3` was sharpened by 3 epochs of `1/0` GRPO reward; pure reverse-KL softens that policy toward 2B's soft distribution — keeping `pass@4` huge (`95.7–96.3%`) while dropping `pass@1` by 2–4 points.
- Putting just **0.5 epoch (56 steps) of `--bonus 0` GRPO** back on top of `step28` OPD immediately sharpened it from `84.8% → 87.4%` on `val` (`97.0%` `pass@4`, `282` tokens).

---

## 4. The One Metric Distillation Actually Won: Breaking the 3-Epoch `pass@4` Ceiling

When we evaluated `step28 OPD + 0.5 ep GRPO` (`MrFearless45/minicpm5-1b-opd2b-grpo`) on the **full 1,319 × 4 GSM8K test set**, we found an unexpected win.

Across **all three epochs of pure on-policy GRPO** (step 50, epoch 1, epoch 2, epoch 3), `pass@4` **never budged past `92.2–92.3%`** — `101–103` test questions remained permanently unsolvable (`0/4` correct). That's the classic on-policy RL ceiling: GRPO can sharpen what the base model already stumbles onto, but struggles to unlock problems outside its support.

**2B On-Policy Distillation + 0.5 ep GRPO broke that ceiling:**
- **`pass@4` jumped from `92.2%` → `93.1%` (+0.9 pts)**, cutting unsolvable `0/4` test questions from **`103` → `91` (12 brand-new unseen test questions unlocked)**.
- It also beat Epoch 3 on **mean tokens** (`323` vs. `384`, **−16%**), **unfinished rate** (`0.6%` vs. `1.0%`), and **correct within `≤5×` reference** (`76.1%` vs. `75.8%`), while landing +10.1 points above GLM-5.3+GRPO (`80.8%` vs. `70.7%`).

![Breaking the 3-Epoch pass@4 Ceiling](figures/fig4_pass4_breakthrough.png)

---

## 5. Practical Takeaways

1. **Verifiable on-policy GRPO is the strongest tool for `pass@1` efficiency on small reasoning models:** It took MiniCPM5-1B from `74.1%` (`1,780` tok) → **`82.2%` (`384` tok)** and MiniCPM5-2B from `88.2%` (`1,313` tok) → **`94.1%` (`508` tok) / `93.4%` (`164` tok)** with zero external teachers.
2. **If you distill, use On-Policy Distillation — never raw Off-Policy SFT on an RL-tuned student:** Same-family OPD beat SFT by **+6.2 pts** (`82.2%` vs. `75.9%`), completely order-invariant.
3. **Same-family alone isn't enough for low NLL:** Base MiniCPM5-2B had *higher* student NLL (`1.083`) than GLM-5.3 (`0.86`) because the student had already stopped rambling. Trimming the teacher first cut NLL in half (`0.582`).
4. **Distillation + RL is complementary:** Pure distillation softens `pass@1`, while pure on-policy RL hits a `pass@k` support ceiling. Combining **same-family OPD → short `--bonus 0` GRPO** broke the 3-epoch `pass@4` ceiling (`92.2% → 93.1%`) at lower token cost.

All code, unit tests, and full stage reports are open-source in **[Short-CoT](https://github.com/MrFearless45/Short-CoT)**.
