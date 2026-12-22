# Improving reasoning efficiency using GRPO: observations so far

**Model:** MiniCPM5-1B (OpenBMB) · **Dataset:** GSM8K · **Method:** GRPO with a verifiable reward
**Goal:** reduce the reasoning tokens the model uses while keeping accuracy the same or better.

This file collects everything measured and decided so far, for the presentation and for questions.
All numbers come from files in `results/` and can be regenerated with the scripts listed at the end.

---

## 1. The problem in one paragraph

MiniCPM5-1B (the final, released checkpoint) reasons in a `<think>` block before answering. On easy grade-school
math it often **reaches the correct answer and then keeps doubting it**: it re-reads the question, re-solves it and
writes "wait", "but", "let me re-check", often until it runs out of tokens without answering. On the GSM8K test set,
20% of its attempts never finish within 4,096 tokens, while the problems' reference solutions are about 100 tokens long.
When it does finish, it is right 93% of the time. **The problem is not reasoning ability. The model fails to stop
once it has the answer.**

**Problem statement (for the slide):**
> MiniCPM5-1B overthinks easy reasoning problems: on GSM8K it uses a median of 12× the reference-solution length,
> about half of its tokens are written after the correct answer has already appeared in its reasoning, and 20% of
> attempts never finish. We use GRPO with a verifiable reward (correct + finished, with a bonus for brevity) to teach
> it to commit once it has the answer: fewer tokens, with accuracy at least equal to the base model.

---

## 2. The model and its checkpoints

| Fact | Value |
|---|---|
| Architecture | Llama-style decoder, ~1.08B parameters, BF16 (2.16 GB), GQA (16 query / 2 KV heads), 131k context |
| Thinking switch | `enable_thinking=True/False` in the chat template |
| Recommended sampling | Thinking on: temp 0.9, top_p 0.95. Thinking off: temp 0.7, top_p 0.95 |
| Released 1B checkpoints | `MiniCPM5-1B` (final), `MiniCPM5-1B-SFT` (before RL/OPD), `MiniCPM5-1B-Base` (pre-trained only, no chat template) |

**How OpenBMB post-trained it** (from the model card; there is no MiniCPM5 paper):
1. **SFT:** 200B tokens of deep-thinking data + 200B of hybrid-thinking data → `MiniCPM5-1B-SFT`.
2. **RL to train domain "teacher" models.** Reasoning RL on DAPO-Math-17k, "inspired by JustRL" (JustRL = plain GRPO
   with binary rewards). The card doesn't name the algorithm. A two-stage length schedule: max response 30,720,
   then 38,912 tokens.
3. **On-policy distillation (OPD)** from those teachers into the 1B model → `MiniCPM5-1B` (final). It uses
   **per-token reverse KL as the advantage**, replacing the verification-based advantage.

There is **no RL-only 1B checkpoint**, so the comparison available to us is **SFT vs final (RL teachers + OPD)**.
OpenBMB's own length work targeted **truncation at 30–39k-token budgets on hard problems** (AIME/HMMT). Our target is
**efficiency at a ~4k budget on easy problems**, which their pipeline did not optimize.

---

## 3. What we ran

| # | Experiment | Where | Data | Results |
|---|---|---|---|---|
| A | GSM8K pilot, both checkpoints | Mac (MLX), 9 Dec 2026 | 10–20 GSM8K test questions, 1 attempt | `results/mac_gsm8k_pilot/` |
| B | Everyday-conversation pilot | Mac (MLX) | 30 random English prompts from WildChat-1M | `results/conv/` |
| D | **Full baselines** | RTX 5090 (vLLM), 15 Dec 2026 | **All 1,319 GSM8K test questions × 4 attempts × 3 configurations** | `results/gpu/baselines/` |
| E | Community distilled model, by hand | LM Studio | 4 prompts | (notes below) |

All runs: thinking on unless stated, temp 0.9 / top_p 0.95, **4,096-token budget**.

---

## 4. Findings

### 4.1 Main result: GSM8K test set (experiment D)

1,319 questions × 4 attempts = 5,276 attempts per configuration. An unfinished attempt counts as wrong.

| Configuration | **Overall accuracy** | pass@4 | Unfinished (hit 4,096) | Mean tokens | Median tokens | Mean tokens when correct | Hesitations per answer |
|---|---|---|---|---|---|---|---|
| SFT, thinking on | **73.3%** | 89.2% | 11.4% | 1,076 | 441 | 582 | 3.2 |
| **Final, thinking on** | **74.1%** | 86.0% | **20.2%** | **1,780** | **1,158** | **1,135** | **6.2** |
| Final, thinking off | **67.1%** | 85.3% | 6.8% | 686 | 268 | 365 | 0.0 |

- The final model is **only 0.8 points more accurate than SFT, but uses 65% more tokens** (1,780 vs 1,076), and
  **twice as many even on answers it gets right** (1,135 vs 582).
- It **fails to finish twice as often** (20.2% vs 11.4%).
- **Turning thinking off is short but costs 7 points of accuracy.** It isn't a free fix.
- Total tokens generated: SFT 5.7M, final 9.4M, final-no-think 3.6M.

**The "before" numbers for the project (final, thinking on): accuracy 74.1%, mean 1,780 tokens.**
Success = accuracy ≥ 74.1% with mean tokens far lower, ideally 500–1,000.

### 4.2 Accuracy when the model finishes

| | SFT, thinking on | Final, thinking on | Final, thinking off |
|---|---|---|---|
| Accuracy over finished attempts | 82.7% | **92.9%** | 72.0% |

The final model is the **better reasoner**. Its overall accuracy is pulled down almost entirely by the 20% of
attempts that spiral and score zero. **If it finished instead of spiraling, accuracy could rise above 74% while tokens
drop.** Both goals point the same way.

### 4.3 Longer means less accurate

| Attempt length | SFT accuracy (attempts) | Final accuracy (attempts) |
|---|---|---|
| ≤ 500 tokens | 91.8% (2,911) | **97.9%** (1,363) |
| 500–1,000 | 73.2% (936) | **96.0%** (1,088) |
| 1,000–2,000 | 65.3% (476) | **90.1%** (917) |
| 2,000–3,000 | 60.3% (199) | **86.0%** (479) |
| 3,000–4,095 | 51.3% (154) | **80.9%** (361) |
| Hit the 4,096 limit | 0.0% (600) | 0.1% (1,068) |

- Short attempts are the most accurate, so **length is a symptom of trouble, not extra care.**
- Only **46%** of the final model's attempts stay under 1,000 tokens, yet those are **96–98% accurate.**
  That supports a **500–1,000-token target** (5–10× the reference solution, generous for a 1B model).

### 4.4 These problems don't need this many tokens

| | SFT | Final | Final, no think |
|---|---|---|---|
| Attempts over 1,000 tokens | 27.1% | **53.5%** | 15.1% |
| Attempts over 2,000 tokens | 18.1% | **36.2%** | 10.2% |
| Attempts over 3,000 tokens | 14.3% | **27.1%** | 8.0% |
| Finished, but over 3,000 tokens | 2.9% | **6.9%** | 1.2% |
| Median length ÷ reference-solution length | 4.8× | **12.2×** | 2.9× |

GSM8K's reference solutions: **median 95 tokens, max 310** (MiniCPM tokenizer). For comparison, a 4B model
(Gemma, in LM Studio) solved the James question below in about 50 tokens.

### 4.5 About half the tokens come after the answer was already there

| | SFT | Final |
|---|---|---|
| Attempts where the correct number appears somewhere in the thinking | 84.5% | 90.0% |
| Tokens written after it first appears (median / mean) | 206 / 609 | **612 / 1,040** |
| **Share of all tokens written after the correct number first appeared** | 47.8% | **52.6%** |
| Unfinished attempts where the correct number had already appeared | 60% | **67%** (714 of 1,067) |

**Careful wording:** this row is *not* accuracy. It means the right number appeared somewhere in the reasoning
text, even if the model then doubted it and never committed. It's approximate: the number can occasionally appear
as an intermediate value or come from the question. The point is that **two-thirds of the final model's failures had
already found the answer.**

### 4.6 Hesitation words go with failure

Mean count of "wait / hmm / actually / let me re-check…" in the thinking, by outcome:

| Outcome | SFT | Final |
|---|---|---|
| Correct | 1.5 (median 349 tokens) | 4.0 (median 747 tokens) |
| Wrong but finished | 4.0 (773) | 6.9 (1,781) |
| Unfinished | 13.0 (4,096) | 13.8 (4,096) |

Hesitation words are a **symptom we measure, not something we penalize.** The reward never looks at specific
words. Penalizing "wait" would just teach the model synonyms.

### 4.7 Per question: how consistent is the model?

| Correct out of 4 attempts | SFT | Final | Final, no think |
|---|---|---|---|
| 4/4 | 717 | **808** | 608 |
| 1–3/4 (mixed) | 460 | 326 | 517 |
| 0/4 | 142 | 185 | 194 |

- The final model spiraled at least once on **440 questions**, and on all 4 attempts on **118**.
- **Mixed questions are what GRPO learns from** (section 6.3). The final model has plenty of them, which suggests
  the GSM8K **training** set will too (to be measured on the train split, not the test set).

### 4.8 Example: the James question (GSM8K test #3, answer 540)

> James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?

| Configuration | 4 attempts (tokens, correct?) |
|---|---|
| SFT, thinking on | 312 ✅, 344 ✅, 1,174 ❌, 255 ❌ |
| Final, thinking on | **4,096 ❌ (limit)**, 3,725 ❌, 1,838 ✅, 2,234 ✅ |
| Final, thinking off | 59 ✅, 242 ✅, 62 ✅, 154 ✅ |

In the Mac pilot, the final model's spiral on this question **computed 540 eleven times** (first at about 40% of
the trace) and each time went back to doubting the wording ("3 sprints 3 times a week… could be interpreted as…")
until the budget ran out. **This is a failure to commit, not to calculate.**

### 4.9 Everyday conversation rarely triggers it (experiment B)

30 random English, single-turn, non-code prompts from WildChat-1M (prompt text only):

| | SFT | Final |
|---|---|---|
| Never finished thinking | 2/30 | 1/30 |
| Hit the 4,096 limit | 3/30 | 2/30 |
| Repetition loop in the answer | 0/30 | 1/30 |
| Median thinking tokens | 199 | 248 |

Most conversational thinking is short (100–250 tokens) and closes normally. The issues seen there were answer
**quality** (hallucinations, mixed-language text in a Russian translation, one "Georgetown, Georgetown…" loop in
the answer), typical of a 1B model, **not reasoning spirals.** That's why the project uses math, where the problem
is large and measurable.

### 4.11 A community "distilled" version is short but overconfident (experiment E)

`MiniCPM5-1B-Claude-Opus-Fable5-Thinking` (GGUF, from LM Studio). Judging by the name, it's SFT on short
reasoning traces from a much bigger model (**off-policy distillation**). Its training data can't be verified.

| Prompt | Its answer | Correct? |
|---|---|---|
| James sprints (variant) | 540, 80 tokens | ✅ |
| Height ordering (Alice > Bob > Carol > Dave) | Carol | ✅ |
| Grocery store revenue (two days) | $135, Monday only | ❌ (should be $330: Monday $135 + Tuesday $195; the prompt itself had a flaw, "half of 15 apples" = 7.5) |

No spirals, but it commits to wrong answers. **Copying a big model's short style doesn't copy its judgment.**
This is the trade-off the project avoids: GRPO pays only for **correct** short answers, so the model learns to stop
when it actually has the answer, not to stop early in general. These are 4 anecdotes, not a measurement. If its
safetensors version exists, `eval_baselines.py` could measure it on the same 1,319 questions (about 5 minutes).

### 4.12 Mac pilot (experiment A), first evidence

Same 10 GSM8K questions, 1 attempt, 4,096 budget:

| | Accuracy | Never answered | Mean tokens | Hesitations / answer |
|---|---|---|---|---|
| SFT | 5/10 | 2/10 | 1,471 | 4.3 |
| Final | 5/10 | 4/10 | 2,431 | 9.9 |

Final over 20 questions: 65% accuracy, 6/20 never answered, median 2,180 tokens. Small samples; the GPU run
(4.1) supersedes it and agrees with it.

---

## 5. Conclusions

1. **The overthinking is real and large.** On GSM8K the final model uses 12× the reference-solution length
   (median), 27% of attempts exceed 3,000 tokens, and 20% never finish.
2. **It's a failure to commit, not to reason.** About half of all tokens come after the correct number first
   appears, and 67% of the final model's unfinished attempts had already found it. When it finishes, it's right 93%
   of the time.
3. **The later RL/OPD stage made it longer, not more accurate:** final vs SFT = +0.8 points accuracy, +65% tokens.
4. **The obvious shortcuts don't solve it.** Thinking off costs 7 points. Distillation-style short models
   commit to wrong answers. Prompting "be concise" was ruled out: in our testing it doesn't reliably work, and it
   gives no accuracy guarantee.
5. **The target is clear:** stay in thinking mode, keep accuracy ≥ 74.1%, cut mean tokens from 1,780 toward
   500–1,000. Since spirals are what lose accuracy, removing them should raise accuracy, not lower it.

---

## 6. Method: GRPO with a verifiable reward

### 6.1 How it works
For each training question, the model writes a **group of G attempts** (e.g. 8). Each attempt gets a reward. Each
attempt's **advantage = its reward − the group's average reward**. Attempts better than their siblings are made
more likely, worse ones less likely (with PPO-style clipping so each update stays small). **No critic network:**
the group average is the baseline.

### 6.2 The reward (a Python function, not a model)
```python
if hit_limit:                         reward = -1.0          # never finished
elif extract_answer(output) != gold:  reward =  0.0          # wrong
else:                                 reward =  1.0 + 0.2 * length_bonus(tokens)   # correct, shorter = a bit more
```
- The **length bonus applies only to correct answers**, so being short and wrong never pays.
- The **gold answer is used only here, for grading.** The model never sees it, never sees GSM8K's worked solutions,
  and is never trained on anyone else's text. It learns only from its own attempts.
- We **don't reward "the answer appeared in the thinking"** (that's an analysis metric). It would be easy to game by
  listing many numbers. Early stopping comes from the length bonus: among correct attempts, those that stop soon
  after reaching the answer score higher.
- **No specific word is penalized.**
- Planned bonus shape: full bonus up to ~500–1,000 tokens, shrinking after (tuned on the training split).

### 6.3 Why GRPO can learn even though the model often fails
GRPO needs the model to succeed **sometimes**, not always. Within one question's group, a committed correct attempt
scores high, a spiral scores −1, and the difference is what drives learning. **If all 8 attempts get the same reward,
the advantage is zero and the question teaches nothing.** So training uses questions with **mixed** results, chosen
from the GSM8K **train** split (7,473 questions), never the test set. RL strengthens behavior the model already shows
sometimes. Here it already finds 540; it just doesn't commit.

### 6.4 What's in GPU memory: one trainable model
| Component | Separate model? |
|---|---|
| Policy (MiniCPM5-1B being trained) + gradients + optimizer | **The only trained model** |
| vLLM copy for fast generation | Same weights, synced after each update |
| Reward | Python function |
| Reference model for the KL penalty | Not needed with **β = 0** |
| Critic | Not needed: the group average replaces it |

Compare: PPO needs 4 (policy, reference, reward model, critic), DPO 2, distillation/OPD 2 (student + teacher).

### 6.5 Design choices
- **Dr. GRPO loss:** removes per-answer length normalization, which in vanilla GRPO softens the penalty on long
  wrong answers. That's exactly the wrong bias for a length project.
- **β = 0 (no KL penalty):** common in recent reasoning RL (DAPO, JustRL); saves memory.
- **Verifiable reward, no learned reward model:** exact, can't be gamed by flattering text, costs nothing. Same
  setup as DeepSeek-R1 and JustRL used for math.
- **Arms:** B = final + GRPO (main), D = SFT + GRPO (does starting before RL/OPD matter?). The baselines above are
  arms A (final) and C (SFT).

---

## 7. Anticipated questions and the data that answers them

| Question | Answer | Evidence |
|---|---|---|
| Is the overthinking real? | Yes: 20% unfinished, 12× reference length, ~half of tokens after the answer appeared | §4.1, 4.4, 4.5 |
| Is it a math or arithmetic weakness? | No. It's 93% accurate when it finishes, and 67% of spirals had already found the answer | §4.2, 4.5, 4.8 |
| Didn't the earlier checkpoint do better? | SFT has similar accuracy at 40% fewer tokens, so the later RL/OPD stage added length | §4.1 |
| Why not just turn thinking off? | Short, but −7 points accuracy | §4.1 |
| Why not prompt it to be concise? | In our testing it doesn't reliably work, and there's no accuracy guarantee | §5 |
| Why not distill from a bigger model? | It copies the short style, not the judgment: short but overconfident | §4.11 |
| Why not penalize "wait"? | The model would learn synonyms. We reward outcome and length, not words | §4.6, 6.2 |
| Why GRPO and not PPO / DPO / SFT? | No critic or reward model; learns from its own attempts with an exact reward; fits one GPU | §6, §8 |
| Do you need a reward model? | No: GSM8K answers are verifiable | §6.2 |
| Where does the gold answer go? | Only into the reward check | §6.2 |
| What if the model can't solve a question? | All-same rewards give zero advantage, so those questions are filtered out | §6.3 |
| Won't it learn to be short and wrong? | Short-and-wrong scores 0, same as long-and-wrong; only correct answers get the length bonus | §6.2 |
| Doesn't OpenBMB already control length? | Their schedule targeted truncation at 30–39k tokens on hard problems, not efficiency on easy ones | §2 |
| Did training break other skills? | To be checked after training, e.g. a small MMLU-Pro run | §10 |

---

## 8. Concepts (for the theory questions)

**SFT:** train on fixed target text with cross-entropy. The model imitates whatever is in the data.

**PPO (RLHF):** sample answers, score with a **learned reward model**, estimate advantages with a **critic**, update
with clipping, and a KL penalty to a **reference** model. Four models.

**DPO:** learns from **pairs** (preferred vs rejected answer) with a closed-form loss; no sampling during training;
needs a reference model. Offline: it learns from answers someone else produced.

**GRPO:** PPO without the critic. Advantage = reward − group mean over G attempts at the same prompt. On-policy (learns
from the model's own current attempts). Works naturally with exact, programmatic rewards.

**Off-policy distillation:** the **teacher writes** the text; the student is **teacher-forced** on it and trained with
cross-entropy (−log P_student(teacher's token)) or forward KL to the teacher's distribution at each position. Cheap,
but the student only ever sees the teacher's states, never its own mistakes.

**On-policy distillation (OPD, what MiniCPM used):** the **student writes** the text; the teacher scores it in one
forward pass; per-token **reverse KL** (log p_student − log p_teacher) is used as the **RL advantage**. The student
learns on its own mistakes, with dense per-token feedback. OpenBMB computes it on the union of the student's and
teacher's top-k tokens.

**Forward vs reverse KL.** Convention: in KL(P ‖ Q), **P is the target, Q is the model.**
- **Forward KL = KL(target ‖ model):** averaged over the target's samples; the model must cover everywhere the target
  puts mass → **mass-covering** (may spread out).
- **Reverse KL = KL(model ‖ target):** averaged over the **model's own** samples → **mode-seeking** (commits to one
  good mode), and it can be estimated from model samples as log p_model(x) − log p_target(x). That's why
  on-policy methods use it.
- Which network is "student" or "teacher" doesn't define the name. What matters is which distribution the
  expectation is taken over.

**Single-pass scoring (causal mask):** feeding a whole sequence through a decoder once gives the next-token
distribution at every position simultaneously (position t sees only tokens ≤ t). So a teacher can score every token
of a student's answer in one forward pass. That's what makes OPD and GRPO's log-probability computations cheap.

---

## 9. Compute notes

| Item | Value |
|---|---|
| GPU used | RTX 5090 32 GB (Vast.ai), driver 580 / CUDA 13.0 |
| Software | vLLM 0.35, PyTorch 2.14 (cu130), transformers 5.25 |
| Issue found | vLLM's prebuilt FlashAttention kernel needs a newer driver ("PTX compiled with an unsupported toolchain") |
| Fix | Triton attention backend (`--attn TRITON_ATTN`, now the default in `eval_baselines.py`) |
| Throughput | ~23,500 generated tokens/s (330 questions/min with thinking on) |
| Full baseline time | ~20 minutes for 3 configurations × 5,276 attempts (~19M tokens) |
| Mac (M4, MLX) | ~45 tokens/s for one sequence (~26 each with two in parallel) |

**Training estimates (not yet measured):** ~1–1.5 min per GRPO step on a 5090 (32 questions × 8 attempts), so a
~50-step pilot takes ~1 h and a full 200–300-step run ~4–7 h. Steps get faster as answers get shorter.

**5090 vs A100 80 GB:** similar speed for a 1B model (generation is bandwidth-bound; the A100 is maybe 1.2–1.5×
faster at training). The A100's advantage is **memory**: full fine-tuning plus vLLM fit easily in 80 GB but are
tight in 32 GB. Plan: pilot on the 5090; if it runs out of memory or forces LoRA, move to the A100 80 GB
(80 GB rather than 40 GB, which barely helps).

---

## 10. Next steps

1. Write the reward function + unit tests and the GRPO training script (TRL GRPO trainer + vLLM, Dr. GRPO loss,
   β = 0); dry-run on the Mac.
2. On a GPU: run the eval on the GSM8K **train** split → keep questions with mixed results.
   Also add the remaining 2 × 2 control: **SFT, thinking off** (~3 min).
3. ~50-step GRPO pilot on the final model: reward ↑, length ↓, accuracy holding?
4. Full runs: arm B (final + GRPO) and arm D (SFT + GRPO).
5. Evaluate with the unchanged `eval_baselines.py` on the same 1,319 questions; plot **accuracy vs mean tokens**
   for all configurations; before/after traces (James, #3); a small MMLU-Pro regression check.

---

## 11. Caveats

- Everything uses a **4,096-token budget**. Unfinished traces are cut off, so we see that they spiral, not
  whether they would eventually have answered.
- "Correct number appears in the thinking" is a string match and approximate (§4.5).
- Conversation (30 prompts), riddle (2 attempts per checkpoint) and community-model (4 prompts) results are small
  and anecdotal; only the GSM8K baseline (§4.1–4.8) is a full measurement.
- The test set is used **only for evaluation**. Training data and reward tuning will come from the train split.

---

## Files

| Path | What |
|---|---|
| `results/gpu/baselines/{sft_think,final_think,final_nothink}.jsonl` | Every GSM8K test attempt, full text + metrics (`output.partition("</think>")` splits thinking and answer) |
| `results/gpu/baselines/summary.md` | Main table (§4.1) |
| `results/gpu/run.log` | GPU run log with throughput |
| `results/conv/`, `results/mac_gsm8k_pilot/` | Mac pilots (§4.9, 4.12) |
| `analyze_baselines.py` | Recomputes §4.3–4.5 from the GPU results (Mac, no GPU) |
| `eval_baselines.py`, `grading.py`, `test_grading.py`, `setup_gpu.sh` | GPU evaluation pipeline |
| `pilot.py`, `conv_pilot.py`, `sample_conv_prompts.py`, `progress.py` | Mac pilots and helpers |
