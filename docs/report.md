# Improving Reasoning Efficiency with GRPO: Full Project Report

**Course:** AI MasterClass (Dr. Arjun Jain), final project
**Model:** openbmb/MiniCPM5-1B (~1.08B parameters) · **Data:** GSM8K (grade-school math word problems)
**Goal:** cut the reasoning tokens the model spends, while keeping accuracy at least the same.
**Outcome:** GRPO epoch 3 went from **74.1% to 82.2% accuracy** (+8.1 points) and from **1,780 to 384 mean tokens** (−78%).
Three later attempts to improve it further (self-distillation, distillation from a large teacher, and GRPO on top of that teacher-distilled model) were all
rejected by rules fixed before each run.

This file is written as source material for a presentation: every stage lists the idea, why we tried it, the numbers, and
the verdict. All test numbers are on the **full GSM8K test set: 1,319 questions × 4 sampled attempts = 5,276 answers**,
temperature 0.9 and top-p 0.95, thinking mode on, with a 4,096-token limit unless stated.

---

## 0. The whole story on one slide

| # | Stage | Idea | Test accuracy | Mean tokens | Verdict |
|---|---|---|---|---|---|
| 1 | Baseline | MiniCPM5-1B as released, thinking on | 74.1% | 1,780 | starting point |
| 2 | GRPO pilot (step 50) | RL with a correctness + length reward | 78.4% | 502 | worked |
| 3 | GRPO epoch 1 (step 112) | full pass over 7,173 training questions | 79.7% | 393 | worked |
| 4 | GRPO epoch 2 (step 224) | second pass with hints | 79.7% | 284 | shorter, same accuracy |
| 5 | **GRPO epoch 3 (step 52)** | hard-question mix, **no shortness bonus**, leak-free hints | **82.2%** | **384** | **best model** |
| 6 | Self-distillation | fine-tune epoch 3 on its own best answers | 81.2% | 311 | rejected |
| 7 | GLM-5.3 teacher distillation | fine-tune epoch 3 on a large model's short solutions | 58.1% | 262 | rejected (badly) |
| 8 | GLM model + 1 GRPO epoch | let RL repair the distilled model | 69.6% | 280 | rejected |
| 9 | GLM model + GRPO on hard questions with hints | second repair round | 70.7% | 277 | rejected |

**Headline:** on-policy RL on the model's own attempts (GRPO) beat imitating a much stronger teacher. Imitation made the
model short but confidently wrong, and RL could repair only about half of that damage.

---

## 1. The problem: the model overthinks

MiniCPM5-1B reasons inside a `<think>` block before answering. On easy grade-school math it often **finds the right answer and
then keeps doubting it**: it re-reads the question, solves it again, and writes "wait…", "let me re-check…" until it runs out of tokens.

### 1.1 Baselines (GSM8K test, 1,319 × 4)

| Configuration | Accuracy | pass@4 | Unfinished (hit 4,096) | Mean tokens | Median tokens | Mean tokens when correct | Correct within 5× reference | Hesitations per answer |
|---|---|---|---|---|---|---|---|---|
| MiniCPM5-1B-SFT, thinking on | 73.3% | 89.2% | 11.4% | 1,076 | 441 | 582 | 46.8% | 3.2 |
| MiniCPM5-1B-SFT, thinking off | 62.8% | 82.6% | 1.8% | 346 | 220 | 238 | 59.2% | 0.0 |
| **MiniCPM5-1B (final), thinking on** | **74.1%** | 86.0% | **20.2%** | **1,780** | **1,158** | 1,135 | **19.4%** | **6.2** |
| MiniCPM5-1B (final), thinking off | 67.1% | 85.3% | 6.8% | 686 | 268 | 365 | 56.4% | 0.0 |

**Other models for context** (same test, each with its own tokenizer):

| Model | Accuracy | Mean tokens | Unfinished |
|---|---|---|---|
| MiniCPM5-2B, thinking on | 89.4% | 1,267 | 7.9% |
| Gemma-4-E2B-it | 90.8% | 705 | 0.1% |
| Qwen3-1.7B | 85.5% | 1,619 | 8.5% |
| DeepSeek-R1-Distill-Qwen-1.5B | 78.4% | 1,037 | 5.8% |
| Qwen3.5-2B | 62.0% | 2,729 | 36.9% |
| Qwen3.5-0.8B | 8.1% | 3,941 | 91.7% |

### 1.2 Key diagnostic facts (the base model, final checkpoint)

- **It reasons well but doesn't stop.** It is **92.9% accurate when it finishes**, but 20.2% of attempts never finish.
- **Longer answers are less accurate:** ≤500 tokens 97.9%; 500–1,000 96.0%; 1,000–2,000 90.1%; 2,000–3,000 86.0%; 3,000–4,095 80.9%.
- **About half the tokens come after the answer:** 52.6% of all tokens are written after the correct number first appears in the reasoning.
  **67% of unfinished attempts (714 of 1,067) had already found the right answer.**
- **Length is far beyond need:** median answer is **12.2×** the GSM8K reference solution (median reference 95 tokens).
- **The later RL stage made it worse:** the final checkpoint is +0.8 points over the SFT checkpoint but uses **+65% tokens** (1,780 vs 1,076).
- **Hesitation words track failure:** "wait/hmm/actually" per answer: correct 4.0, wrong 6.9, unfinished 13.8.
- **Example, James sprints (answer 540):** the base model computed 540 **eleven times** in one trace and still ran out of tokens.

### 1.3 Shortcuts ruled out

| Shortcut | Result | Why not |
|---|---|---|
| Turn thinking off | 67.1% accuracy, 686 tokens | −7 points accuracy |
| Prompt "be concise" | unreliable in testing | no accuracy guarantee |
| Community distilled model (Opus-style traces) | short, but wrong on 2 of 4 prompts | copies style, not judgment (an early warning that our own stage 7 later confirmed) |
| Penalize words like "wait" | not tried on purpose | the model would just learn synonyms |

---

## 2. Method: GRPO with a verifiable reward

**GRPO (Group Relative Policy Optimization):** for each question the model writes a **group of 8 attempts**; each
attempt's advantage = its reward − the group's mean reward. Better-than-sibling attempts are reinforced. No critic and
no reward model: **only one trainable model** in memory.

### 2.1 Setup

| Setting | Value |
|---|---|
| Framework | TRL GRPOTrainer 1.20 + vLLM 0.35 (colocated), PyTorch 2.14, transformers 5.25 |
| Loss | **Dr. GRPO** (no per-answer length normalization, which would soften the penalty on long wrong answers) |
| KL penalty | **β = 0** (as in DAPO / JustRL) |
| Batch | 64 questions × 8 attempts per step |
| Learning rate | 1e-6, 5 warm-up steps |
| Training data | GSM8K train split: **7,173 questions** (300 held out for checkpoint selection, never trained on) |
| Test set | GSM8K test, 1,319 questions: **used only once per finished model**, never for training or choosing |
| Hardware | baselines on 1× RTX 5090; training on **2× A100 PCIe 40 GB** (Vast.ai); ~55 s/step at first → ~30 s/step as answers shortened |

### 2.2 The reward (a Python function, not a model)

```
ref        = length of the GSM8K worked solution (tokens)
p          = share of the group's 8 attempts that are correct
allowance  = (5 + 5·(1 − p)) × ref           5× when the group is all correct, up to 10× when almost none are
stop line  = max(10 × ref, 1,500 tokens)     generation is cut here and counts as unfinished

wrong or unfinished            → 0
correct, within the allowance  → 1 + bonus·(1 − tokens/allowance)     (bonus 0.1 in epochs 1–2, 0 from epoch 3)
correct, past the allowance    → falls linearly from 1 to 0.1 at the stop line
```

**Design decisions (each agreed before training):**
- **A correct answer always beats a wrong one** (minimum 0.1 vs 0). Being short and wrong never pays.
- **The allowance depends on difficulty:** if few attempts succeed, the question is hard, so more length is allowed.
- **Stop line max(10×ref, 1,500):** a short reference solution doesn't prove the question is easy to read, so there is a 1,500-token floor.
  There's no reason to let it generate 4,096 tokens.
- **The gold answer is used only for grading.** The model never trains on anyone else's text.
- **No word penalties.**
- **The full training state is saved at every epoch end**, so training can continue later.

### 2.3 Hints for questions the model can't solve (QuestA-style)

GRPO learns nothing from a question when all 8 attempts get the same reward. For questions the model kept failing, the next time
they come up we show **part of the worked solution as a hint**, less as the model improves:

| Correct last time (of 8) | Share of solution steps shown |
|---|---|
| 0 | 3/4 |
| 1 | 1/2 |
| 2 | 1/3 |
| 3 | 1/5 |
| ≥4 | none (plain question) |

Questions are always plain the first time and always plain at test time.

---

## 3. GRPO epochs 1–3 (the main result)

### 3.1 Pilot: first 50 steps

**Training trend** (10-step blocks, epoch 1):

| Metric | First block | ~Step 60+ |
|---|---|---|
| Accuracy | 63.8% | ~85% |
| Mean tokens | 956 | ~325 |
| Cut at the stop line | 34% | ~2% |
| Within 5× reference | 22% | ~78% |
| Groups with all 8 wrong | 15.5% | ~2% |
| Entropy | 0.392 | 0.228 |

- **Reward-hacking audit** (steps 1–3 vs 29–32): my independent re-grade matched the reward exactly (84.5% vs 84.4%, 0% disagreement);
  thinking closed 64% → 94%; no empty-thinking answers.
- **Trainer vs vLLM log-probability gap:** ~0.007–0.011 (healthy).
- **Held-out (300 × 4):** base 79.1% / 1,663 tokens → step 50 **83.2% / 461 tokens** (+4.1 points, 95% CI +1.3 to +6.9).

### 3.2 Test results for each epoch

| Model | Accuracy | Easy (879 q) | Hard (440 q) | pass@4 | Mean / median tokens | Mean tokens (correct) | Mean tokens (wrong) | Unfinished | Within 5× | Hesitations | Questions 0/4 correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 74.1% | 95.8% | 30.8% | 86.0% | 1,780 / 1,158 | 1,135 | 3,626 | 20.2% | 19.4% | 6.2 | 185 |
| Step 50 (pilot) | 78.4% | 91.6% | 52.0% | 92.3% | 502 / 300 | 359 | 1,024 | 1.6% | 66.2% | 1.1 | 102 |
| Epoch 1 (step 112) | 79.7% | 92.2% | 54.8% | 92.3% | 393 / 256 | 289 | 804 | 0.9% | 73.4% | 0.8 | 102 |
| Epoch 2 (step 224) | 79.7% | 92.3% | 54.5% | 92.3% | 284 / 173 | 206 | 591 | 0.6% | 76.8% | 0.7 | 101 |
| **Epoch 3 (step 52)** | **82.2%** | **93.9%** | **59.0%** | 92.2% | **384 / 213** | 273 | 897 | 1.0% | 75.8% | 1.2 | 103 |

*Easy = questions where the base model finished all 4 attempts; hard = the rest.*

**Paired comparisons (bootstrap 95% CI):**
- Epoch 3 vs base: **+8.1 points (+6.8 to +9.6)**
- Epoch 1 vs base: +5.6 points (+4.2 to +7.0); better on 315 questions, worse on 169
- Epoch 2 vs epoch 1: +0.0 points (−1.0 to +1.0)
- Epoch 3 vs epoch 2: **+2.5 points (+1.5 to +3.7)**; easy +1.5, hard +4.4

### 3.3 What we learned in epochs 1–2 and changed for epoch 3

**Problem 1: easy questions got slightly worse (95.8% → 92.2%).**
- The diagnosis at step 112: 276 wrong attempts out of 3,516 on easy questions, but only 5 questions lost completely.
  The wrong answers finish (median 278 tokens) and are **slips and misreadings** ("a year has 3 quarters").
- **Self-checking vanished:** answers containing a check went from 88% (base, correct) to 12% (step 112, correct).
- Cause: the **shortness bonus** pushed answers below the allowance (median ~250 tokens vs allowance ~500), squeezing out checks.
- **Fix in epoch 3: bonus set to 0.** Compression was already achieved, so rewarding even shorter answers was no longer useful.

**Problem 2: some hints leaked the answer.**
- The audit of 15,360 epoch-2 answers found that **7.0% of hints contained the final answer** (an intermediate step stated it).
- It didn't inflate the numbers (63.7% vs 63.5% without the leaked ones), but it was a flaw.
- **Fix in epoch 3:** hints stop before the first step that contains the gold number (`--mask-gold-hints`): **35 of 520 leaks → 0**.

**Problem 3: hint levels measured on an older model.**
- The concern: an early failure might no longer apply after 100+ updates, so a large hint could hand the model the answer unnecessarily.
- **Fix in epoch 3:** hints one level smaller (`--hint-shift 1`).

**Problem 4: epoch 2 spent most of its time on questions already solved.**
- Same questions epoch 1 → 2: unhinted 89.5% → 95.5% (+6 points), tokens ~592 → ~189; hinted 12.8% → 67.3% (mostly the hint itself).
- **Fix in epoch 3: a difficulty-weighted mix** from epoch-2 results:

| Epoch-2 result (correct of 8) | Share kept |
|---|---|
| 0–6 | all |
| 7 | half |
| 8, but not 8/8 in epoch 1 (recently learned) | half |
| 8 in both epochs (stable) | 15% (replay, the anchor in place of a KL term) |

→ **3,367 questions = 52 steps.**

### 3.4 Epoch 3 outcome

- **Training (unhinted accuracy per 13-step block):** 78.4 → 83.2 → 82.3 → 82.0%; tokens 267 → 288 → 328 → 331.
  It levelled off, so by the pre-set rule there was **no epoch 4**.
- **Test: 82.2% at 384 tokens.** Removing the bonus made answers slightly longer than epoch 2 (+100 tokens), but accuracy rose 2.5 points.
- **Held-out:** epoch 3 **87.0%**, 345 tokens, 97.0% pass@4, 0.5% unfinished, 80.0% within 5×.
- **Structure:** check rate in correct answers: base 59%, step 50 9%, step 112 4%, step 224 2%, epoch 3 5%. Hesitations per answer: base 4.0 → epoch 3 0.7.

### 3.5 What still goes wrong in epoch 3 ("blabbering")

| Answer length | Accuracy |
|---|---|
| < 300 tokens | 92% |
| 300–600 | 73% |
| 600–1,000 | 52% |
| 1,000–2,000 | 44% |
| 2,000+ | 17% (34% unfinished, 14.6 hesitations) |

- Long wrong answers (>1,000 tokens) are 24% of wrong answers but use 27% of all tokens.
- 85 questions were solved at least once **and** also had a >1,000-token wrong attempt.
- **Elena check** (a long multi-step finance question used as a qualitative stress test, 8 attempts): epoch 3 finished only 1 of 8 and got 0 right.

These failures motivated stages 6–9: make the reasoning *structured and reliable* without losing what epoch 3 achieved.

---

## 4. Pre-set rules used for every later attempt

To avoid choosing a winner after seeing the results, these were fixed **before** each run:

1. **Checkpoint pick** on the 300 held-out questions: higher accuracy wins; within 1 point, fewer tokens wins. Only the picked
   checkpoint ever sees the test set.
2. **Acceptance** on the test set vs epoch 3 (all must pass):
   - 95% CI lower bound of the accuracy difference **> −1 point**
   - **easy questions not worse** (point estimate ≥ 0)
   - mean tokens up **at most 25%**
3. **Saved-memory rule:** audit every hint and prompt for gold-answer leaks before any run.

---

## 5. Stage 6: Self-distillation (rejected)

**Idea:** sample epoch 3 many times on the training questions, keep the best correct answers (stable, short, no flip-flopping),
and fine-tune on them (rejection-sampling fine-tuning). The goal was to reinforce the model's own best reasoning style.

| Data | Value |
|---|---|
| Attempts sampled | 63,216 (7,473 questions) |
| Excluded: correct answers that flip-flop between answers | 175 |
| Stable questions | 3,816 → 752 used (15%) |
| Mid questions | 2,626 → 2,617 used (53%) |
| Hard questions | 1,031 → 799 used, 1,583 traces (32%), 412 from hinted retries |
| **Total** | **4,952 traces**, median 206 tokens, 11% with a check |
| Training | SFT, completion-only loss, ~6 minutes; final loss 0.236 |

**Test vs epoch 3:**

| | Epoch 3 | Self-distilled | Difference (95% CI) |
|---|---|---|---|
| Accuracy | 82.2% | 81.2% | −1.1 (−2.0 to −0.1) |
| Easy (879) | 93.9% | 93.2% | −0.7 (−1.6 to +0.2) |
| Hard (440) | 59.0% | 57.2% | −1.8 (−4.2 to +0.6) |
| Mean tokens | 384 | 311 | −19% |
| Tokens on wrong answers | 897 | 646 | −28% |
| Unfinished | 1.0% | 0.5% | |
| Elena | 0/8 (1 finished) | 0/8 (2 finished) | |

**Verdict: REJECTED.** It failed the CI rule and the easy rule, passed the tokens rule. It was close (−1 point) and shorter, but the rule is the rule.
**Lesson:** SFT on the model's own traces mainly compresses further; it doesn't add reasoning ability.

---

## 6. Stage 7: Distillation from a large teacher, GLM-5.3 (rejected)

**Idea:** the hard questions are the remaining weakness. Have a much stronger model write **short, clean, correct** solutions,
with length targets **per question set by epoch 3's own difficulty**, and fine-tune epoch 3 on them (off-policy distillation,
like the first stage of the DeepSeek-R1 recipe: SFT, then RL).

### 6.1 Choosing the teacher (200 training questions: 100 hard, 100 others)

| Teacher | Accuracy | Hard | Tokens easy / hard | Student NLL* | Cost |
|---|---|---|---|---|---|
| GLM-5.3-Flash | 91.0% | 82% | 62 / 114 | 1.018 | — |
| DeepSeek V4.1 Flash | 92.0% | 84% | 80 / 236 | 2.640 | — |
| **GLM-5.3 (full)** | 94.0% | 89% | 75 / 154 | **0.856** | $0.15 |
| Kimi K3.1 Pro | 95.5% | 91% | 106 / 266 | 1.962 | $0.65 |

*Student NLL = epoch 3's average per-token loss on the teacher's text, i.e. how "learnable" the style is for our 1B model (lower = closer).
For reference, epoch 3 on its own traces: **0.235**.

**Pick: GLM-5.3**: nearly as accurate as Kimi and the most learnable style. GLM-5.4 was the fallback for failures.

**Prompt test** (18 questions, $0.06): 18/18 correct; hard answers 5 of 6 within the 300–500-token target.

### 6.2 Generating the data

- **Training mix: 4,409 questions** = all hard (1,031) + all mid (2,626) + 20% of easy (752), by epoch 3's own sampling.
- **Length targets:** easy 150–200, medium 200–300, hard 300–500 tokens. Plain sentences, no restating, no second-guessing, ending "Answer: N".
- **Fallback chain:** GLM-5.3 → GLM-5.3 retry → GLM-5.4 → GLM-5.3 told the answer.

| Stage | Solved |
|---|---|
| GLM-5.3 | 4,204 / 4,409 |
| Retry | 54 / 205 |
| GLM-5.4 | 32 / 151 |
| Told the answer | 87 / 119 |
| **Total** | **4,377 / 4,409 (99.3%) for $14.48** |

Length medians: hard 373 tokens (95% within target), mid 231 (85%), easy 146 (42%).

### 6.3 Data review and cleaning

- The 64 problem items were exported and reviewed by a separate agent.
- **24 GSM8K answer-key errors found and corrected** (kept only when all 3 GLM attempts agreed).
- Dropped: 10 agent-rewritten solutions, 4 ambiguous questions, 2 weakly supported relabels, 1 unsolvable question.
- 17 formatting fixes (Answer line on its own line), 1 duplicate sentence removed.
- **Final training file: 4,195 examples** (held-out questions removed; checks for test-set overlap, special tokens, answer match).
  Median length: hard 372, mid 231, easy 146 tokens.

### 6.4 Training and result

- SFT from epoch 3: 2 epochs, lr 1e-5, 132 steps, ~5 minutes on 2× A100 40 GB; loss 1.283 → 0.565.
- **Held-out:** epoch 3 87.0% (345 tokens); after SFT epoch 1 56.7% (274); after SFT epoch 2 **64.2%** (268) → picked.

| Test | Epoch 3 | GLM-distilled | Difference (95% CI) |
|---|---|---|---|
| Accuracy | 82.2% | **58.1%** | **−24.1 (−26.0 to −22.2)** |
| Easy (879) | 93.9% | 72.8% | −21.1 |
| Hard (440) | 59.0% | 28.8% | −30.2 |
| Mean tokens | 384 | 262 | −32% |
| Questions 0/4 correct | 103 | 240 | |
| Elena | 0/8 (none finished) | 0/8 (all finished, all wrong) | |

**Verdict: REJECTED, by a wide margin.**

**Why it failed (the imitation gap):**
- The model copied the teacher's **confident, short style** but not its ability. It now finishes every answer, but wrongly.
- It writes "checks" that don't actually check anything, and it **lost the self-correction** that GRPO had built.
- Hesitations per answer fell to 0.1. The model no longer notices its own mistakes.
- This matches the literature: Gudibande et al. 2023 (*The False Promise of Imitating Proprietary LLMs*), Li et al. 2025
  (*Small Models Struggle to Learn from Strong Reasoners*: a large teacher-student capacity gap hurts small students), Busbridge et al. 2025 (distillation scaling laws).
- Even a low student NLL (0.86) is about 4× epoch 3's own (0.235): the teacher's text is still far from what the student would write.

---

## 7. Stages 8–9: GRPO on top of the GLM-distilled model (rejected)

**Idea:** follow the full DeepSeek-R1 recipe (SFT, then RL). Maybe GRPO can turn the distilled model's concise style
into correct answers.

### 7.1 Round 1: one full GRPO epoch

- Start: the GLM-distilled model. Data: all 7,173 training questions, 112 steps (~65 minutes).
- Same reward as epoch 3 (no bonus, leak-free hints); hint state starts empty.
- Training accuracy 68% → ~72% by step 34; tokens stayed short.
- **Held-out:** step 56 71.0% (250 tokens); step 112 **76.2%** (283) → picked.

### 7.2 Round 2: hard questions with hints

- Start: round 1's step 112. Data: **2,000 questions** = the **1,258 questions round 1 still failed** (0–3 of 8 correct), all hinted from round 1's
  hint record, + 742 random replay questions. 31 steps, ~20 minutes. Hints active on 52–59% of each step's questions.
- **Held-out:** step 24 75.9% (276 tokens), step 31 76.8% (284) → step 24 picked (within 1 point, fewer tokens).

### 7.3 Results

| Test (1,319 × 4) | Epoch 3 | GLM SFT | + GRPO round 1 | + GRPO round 2 |
|---|---|---|---|---|
| Accuracy | **82.2%** | 58.1% | 69.6% | 70.7% |
| Difference vs epoch 3 (95% CI) | — | −24.1 (−26.0 to −22.2) | −12.6 (−14.2 to −11.0) | −11.5 (−13.1 to −10.0) |
| Easy (879) | 93.9% | 72.8% | 84.8% | 85.8% |
| Hard (440) | 59.0% | 28.8% | 39.3% | 40.6% |
| pass@4 | 92.2% | 81.8% | 86.6% | 87.8% |
| Mean / median tokens | 384 / 213 | 262 / 234 | 280 / 234 | 277 / 222 |
| Mean tokens, wrong answers | 897 | 320 | 400 | 414 |
| Unfinished | 1.0% | 0.1% | 0.1% | 0.2% |
| Questions 0/4 correct | 103 | 240 | 177 | 161 |
| Elena | 0/8 | 0/8 | 0/8 | 0/8 |

**Verdict: both REJECTED.** Each failed the CI rule and the easy rule and passed the tokens rule.

**What it shows:**
- **RL repairs, slowly:** +11.5 points in one epoch, but a second round focused on hard questions with hints added only +1.1 points.
  The model levelled off around 70%, about 12 points below epoch 3.
- **Hard questions with hints didn't break through:** the distilled model's reasoning damage isn't a gap that hints can fill.
- **The token savings aren't worth it:** 277 vs 384 tokens costs 11.5 points of accuracy.

---

## 8. Conclusions

1. **GRPO with a verifiable, length-aware reward solves the overthinking problem.**
   - Accuracy 74.1% → **82.2%** (+8.1 points, CI +6.8 to +9.6).
   - Mean tokens 1,780 → **384** (−78%); median 1,158 → 213.
   - Unfinished answers 20.2% → **1.0%**.
   - Correct within 5× the reference: 19.4% → **75.8%**.
   - Hard questions 30.8% → **59.0%**.
2. **Fixing the model's failure to stop also raised accuracy:** most base failures were spirals that had already found the answer.
3. **Reward design matters, and each change was driven by a measured problem:**
   - The shortness bonus removed self-checking, which cost accuracy on easy questions. Removing it in epoch 3 gained +2.5 points.
   - Partial-solution hints with leak masking kept hard questions in the training signal.
   - A difficulty-weighted mix (hard questions plus 15% replay) focused epoch 3's compute where it mattered.
4. **Imitation can't replace learning from the model's own attempts.** A teacher 94% accurate on our questions made our 1B model
   24 points *worse*. RL recovered half of the loss, then levelled off. Imitating a strong model's short answers gave the 1B
   student the length but not the reasoning, and it lost the self-correction it had learned.
5. **Self-distillation is a safer way to compress but didn't pass:** −1.1 points for −19% tokens.
6. **Every later run was judged by rules fixed before the run**, on a test set used only once per model. Epoch 3 remains the final model.

---

## 9. Costs and compute

| Item | Value |
|---|---|
| Baselines (10 configurations) | 1× RTX 5090, ~23,500 tokens/s with vLLM; 3 configurations in ~20 min |
| GRPO epochs 1–3 | 2× A100 PCIe 40 GB (Vast.ai), ~30–55 s per step; ~$6 of a $10 budget |
| Teacher pilot + prompt test | ~$0.90 (OpenRouter) |
| GLM data generation | **$14.48** for 4,409 questions |
| GLM SFT | ~5 min; GRPO round 1 ~65 min; round 2 ~20 min (2× A100 40 GB, ~$3/hour) |
| Memory | peak ~29.5 GB per 40 GB GPU (vLLM 30% + training, micro-batch 2) |

---

## 10. Models (private, Hugging Face user MrFearless45)

| Repo | Model | Test accuracy |
|---|---|---|
| (epoch 3 repo; also local MLX `MiniCPM5-1B-GRPO-Epoch3-MLX`) | **GRPO epoch 3: final model** | **82.2%** |
| `minicpm5-1b-epoch3-glm-distill` | GLM-5.3 distilled | 58.1% |
| `minicpm5-1b-glm-distill-grpo` | GLM + GRPO round 1 (step 112) | 69.6% |
| `minicpm5-1b-glm-distill-grpo2` | GLM + GRPO round 2 (step 31; the test was run on step 24) | 70.7% (step 24) |

---

## 11. Suggested slide outline

1. **Title:** Teaching a 1B model to stop overthinking with GRPO
2. **The problem:** the James example (540 computed 11 times, never answered); 20% unfinished; 12× reference length
3. **Diagnosis:** 93% accurate when it finishes; 67% of spirals had the answer; accuracy falls with length
4. **Shortcuts that don't work:** thinking off (−7 points), prompting, word penalties
5. **GRPO explained:** group of 8, advantage = reward − group mean, one model in memory
6. **Reward design:** correctness first, a difficulty-aware allowance, the stop line; hints for questions the model can't solve
7. **Training curves:** accuracy up, tokens down (63.8% → 85%; 956 → 325 tokens)
8. **Epoch-by-epoch test table** and the scatter plot: accuracy vs mean tokens for all 9 models
9. **What we fixed between epochs:** bonus removal, hint leak masking, difficulty mix → +2.5 points
10. **Final result:** 74.1% → 82.2%, 1,780 → 384 tokens, unfinished 20% → 1%
11. **Attempts to go further:** self-distillation (close, rejected), GLM distillation (−24 points), GLM + GRPO (−12 points)
12. **Why imitation failed:** the imitation gap; confident but wrong; lost self-correction; the literature
13. **Methodology:** held-out checkpoint picks, pre-set acceptance rules, test set used once per model, leak audits
14. **Takeaways and future work:** on-policy beats off-policy for small models; future work: on-policy distillation (reverse KL, as MiniCPM's own pipeline uses), a penalty for long wrong answers

**Suggested chart:** a scatter plot of accuracy (y) vs mean tokens (x, log scale) with these points:
Base (1,780, 74.1), SFT checkpoint (1,076, 73.3), thinking off (686, 67.1), step 50 (502, 78.4), epoch 1 (393, 79.7),
epoch 2 (284, 79.7), **epoch 3 (384, 82.2)**, self-distill (311, 81.2), GLM SFT (262, 58.1), GLM+GRPO r1 (280, 69.6), r2 (277, 70.7).

---

## 12. Source files

| Path | What |
|---|---|
| `OBSERVATIONS.md` | the detailed baseline analysis (stage 1) |
| `results/gpu/all/summary.md` | all baseline models |
| `archive/box_snapshot/results/test_trained/` | test answers for step 50, 112, 224 and epoch 3 |
| `archive/box_snapshot/distill/distill.log` | self-distillation run and verdict |
| `results/glm_distill_run/` | GLM SFT, GRPO round 1 and 2: logs, held-out, test answers, Elena |
| `runs/glm_gen/`, `data/glm_review/` | GLM teacher data and the review |
| `core/grpo_reward.py`, `core/hints.py`, `grpo/train_grpo.py` | reward, hints, trainer |
| `core/compare_distill.py`, `glm_distill/pick_checkpoint.py` | acceptance rule and checkpoint pick |
