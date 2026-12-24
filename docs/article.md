# Wait, Let Me Think About That — Actually, Never Mind, I’m Good

*Cutting 78% of wasted reasoning tokens in a 1B model without killing its sanity checks.*

![GSM8K Test Set Leaderboard and Efficiency Trade-off](figures/fig1_pareto_gsm8k_test.png)

If you’ve ever watched a small reasoning model solve a simple grade-school math problem, you’ve probably seen this exact meltdown:

It figures out the right answer in 150 tokens. Then it freezes. *"Wait… let me double-check."* *"Actually, let me re-read the problem."* *"Hold on, did I miss something?"* Eleven re-checks later, it hits the 4,096-token limit and scores zero.

In my project **[Short-CoT](https://github.com/MrFearless45/Short-CoT)**, I started with `openbmb/MiniCPM5-1B` on GSM8K word problems and saw that exact paradox everywhere. When it actually finished its thought, it was **92.9% accurate**. Yet its overall score was only **74.1%**, because **20.2%** of its attempts timed out — and **two-thirds of those timeouts (714 out of 1,067) had already found the right answer** before spiraling into self-doubt. Over half of all its tokens (**52.6%**) were written *after* the correct number was already sitting on the page. In one trace for the classic James sprints problem (answer: 540), it literally computed **540 eleven times** and still ran out of tokens.

That led to the real lesson of this entire project: **hesitation is both the bug and the feature.** Too much hesitation traps a tiny model in an infinite loop. Zero hesitation makes it rush and blurt out wrong answers with total confidence. The whole game is finding just enough doubt to stay accurate — and knowing when to stop.

*(One quick note on evaluation: final headline numbers are on the full **1,319-question GSM8K test set**, 4 attempts each. For all intermediate experiments and ablations, I screened on a held-out **300-question validation split** due to limited compute and time, and only sent selected finalists to the full test set.)*

---

## 1. Teaching a 1B Model When to Stop with GRPO

The simplest shortcut — just turning thinking mode off — didn’t work. Accuracy dropped straight from `74.1%` to `67.1%`.

So instead, I used **GRPO** (Group Relative Policy Optimization), an approachable reinforcement learning method that doesn’t need a separate critic or reward model. The idea is dead simple: give the model **8 tries** at the same math problem, check which ones got the right answer, and gently nudge it toward the crisp winning attempts.

The reward rule ([`core/grpo_reward.py`](https://github.com/MrFearless45/Short-CoT/blob/main/core/grpo_reward.py)) stayed grounded in common sense:
- Wrong or unfinished? **0.**
- Right within a generous length budget (`5×` to `10×` the human worked solution, scaling up when a question is hard)? **1**, plus a tiny speed bonus in the early epochs for finishing well inside the budget.
- Right, but rambling past the budget? Gradually less reward down to `0.1` — so **being right and slow always beats being wrong and fast.**

I ran this for **three epochs** ([`grpo/train_grpo.py`](https://github.com/MrFearless45/Short-CoT/blob/main/grpo/train_grpo.py)):
- **Epoch 1 (112 steps):** The big cleanup. Mean length collapsed from `1,780 → 393` tokens (`−78%`), hesitations dropped from `6.2 → 0.8` per answer, and accuracy climbed to `79.7%`.
- **Epoch 2 (224 steps):** Added progressive **hints** ([`core/hints.py`](https://github.com/MrFearless45/Short-CoT/blob/main/core/hints.py)) on problems the model kept missing. Mean length fell even further to `284` tokens (`−84%`), accuracy held steady at `79.7%`.
- **Epoch 3 (52 steps):** Noticed the model was rushing slightly on easy questions, so I **turned the extra shortness bonus off (`--bonus 0`)**, made the hints leak-free (never showing a step with the final answer), and focused on a mix of harder problems with easy replay. Accuracy jumped to **`82.2%` (+8.1 pts over base)** at **`384` mean tokens (`−78%`)**.

Here’s the detail that stuck with me most: across all three epochs, raw token reduction hovered around the same `~78%`. What kept climbing steadily was **how many problems the model solved correctly inside the 5× reference budget** — going from just **`19.4%`** at the start to **`73.4%` → `76.8%` → `75.8%`** (a **+56.4-point jump**).

Still, Epoch 3 wasn’t perfect. On the hardest problems, it still occasionally "blabbered": answers under 300 tokens were **92% accurate**, while answers that stretched past 2,000 tokens crashed to **17%**.

---

## 2. *No Thoughts, Head Empty, 100% Confident* — The GLM-5.3 Collapse

Because hard problems were still spiraling into long wrong traces, I tried **off-policy distillation** next: have a much stronger model (**GLM-5.3**) write clean, short solutions, and fine-tune our Epoch 3 model to mimic them.

Out of the external teachers we tested (DeepSeek, Kimi, GLM-5.3), GLM-5.3 was the closest match to MiniCPM5-1B’s style — measured by **NLL** (Negative Log-Likelihood, basically how surprised the student is by the teacher’s wording: `0.86` for GLM-5.3 vs. `1.96` for Kimi and `2.64` for DeepSeek). Even so, it **completely backfired**.

Fine-tuning on GLM-5.3’s traces dropped accuracy on the full test set from **`82.2% → 58.1%` (−24.1 points)** at `262` tokens. Even **two full rounds of GRPO repair** afterward only dragged it back to **`70.7%`** — still worse than the rambling base model we started with. *(For comparison, fine-tuning Epoch 3 on its own cleanest answers — self-distillation — only slipped slightly to `81.2%`, still short of Epoch 3.)*

In hindsight — and this is purely my opinion, **not something I tested** — I think I see what went wrong. Grade-school math is effortless for a frontier model like GLM-5.3, so it solves problems cleanly in one shot with almost zero hesitation. When a tiny 1B model mimics those ultra-clean traces, it drops its habit of double-checking intermediate values. I can’t prove it without running the test, but I’ve always wondered: if those GLM traces had deliberately included a few sanity checks and step-by-step recaps, would the drop have been a manageable 5–10 points instead of a 24-point cliff?

---

## 3. Asking Its Big Brother: MiniCPM5-2B Responded Even Faster

Instead of guessing with another alien frontier model, I went one size up in the **exact same family**: `openbmb/MiniCPM5-2B`. Same pretraining style, same tokenizer, smarter at math.

There was just one funny catch: **base 2B also overthought.** On the held-out validation set, it scored `88.2%` while burning **`1,313` mean tokens** (`9.4%` unfinished). Even more surprising, our concise 1B student was actually *more* surprised by base 2B (`1.08` NLL) than by GLM-5.3 (`0.86`) — because the student had already learned not to ramble, while base 2B still did!

So I ran the exact same GRPO recipe on MiniCPM5-2B for just **half an epoch (56 steps)**. And it took off *way* faster than the 1B model:

![MiniCPM5-2B GRPO Curve and Teacher-Student NLL](figures/fig2_2b_compression_and_nll.png)

- **Step 15:** Peaked at **`94.1%`** accuracy (`+5.9 pts` over base 2B), `508` tokens, and `72.6%` correct within 5×.
- **Step 20:** `93.9%` accuracy at `350` tokens (`84.8%` within 5×).
- **Step 56 (just half an epoch!):** **`93.4%`** accuracy, **`164` mean tokens (`−87.5%`)**, **`0.0%` unfinished**, and **`92.0%` correct within 5× reference — a massive +66.8-point jump in half an epoch!**

Better yet, trimming 2B cut our 1B student’s NLL nearly in half: **`1.08 → 0.58`** (well below GLM-5.3’s `0.86`). Turns out same-family alone wasn’t enough — the teacher had to speak the same *concise* dialect too.

---

## 4. Off-Policy vs. On-Policy Distillation: 9 Mini-Experiments

With a concise, low-NLL, `93.4%`-accurate 2B teacher ready, I ran **9 mini-experiments** starting from our Epoch 3 1B model (`88.7%` val, `337` mean tokens) to answer two questions: *should the student copy the teacher’s text (**off-policy**) or write its own answers while getting live token-by-token feedback (**on-policy distillation / OPD**)?* — and *how much compression is too much?*

![2x2 Distillation Matrix and Teacher Length Spectrum](figures/fig3_distill_2x2_and_spectrum.png)

### Part A — The 2×2 Showdown (using `2B step 56` as teacher)
1. **Off-Policy SFT (`exp1`):** Memorized clean `step 56` traces → dropped **−12.8 pts** (`75.9%`, `140` tok).
2. **On-Policy OPD (`exp2`):** 1B wrote its own answers, 2B coached every token → **`82.2%`** (`150` tok). Only dropped half as much (**+6.3 pts over SFT**).
3. **Off-Policy → On-Policy (`exp3`):** Followed SFT with OPD → **recovered +6.1 pts** right back to **`82.0%`** (`153` tok).
4. **On-Policy → Off-Policy (`exp4`):** Followed OPD with SFT → **immediately crashed −6.2 pts** right back to **`76.0%`** (`152` tok).

The verdict from those first four runs couldn’t have been clearer: **off-policy SFT consistently hurt**, whether it ran first or last (just like GLM-5.3). On-policy coaching was clearly the better way to transfer knowledge, so every experiment after this stayed on-policy.

### Part B — Wait, Did We Compress the Teacher Too Hard?
In all four experiments above, 1B shrank from `337` down to `~140–153` tokens. Because the `step 56` 2B model is smarter and faster at arithmetic, it barely hesitated — and seemed to be dragging 1B past its own comfort zone. So I tested **both ends** of the 2B compression curve, plus the peak-accuracy middle point:

5. **OPD from `2B step 28` (217 tok):** Stepped accuracy up to **`84.8%`** (`96.3%` `pass@4`, `203` tok, `82.9%` ≤5×).
6. **OPD from uncompressed `base 2B` (1,313 tok):** Our hunch was right — highest pure-OPD accuracy of the bunch at **`86.7%`** (`90.0%` when finished!). The catch? Mean tokens blew back up nearly **3× to `870` tokens** (`3.7%` timeouts).
7. **OPD from `2B step 15` (508 tok, peak 2B acc `94.1%`):** The logical middle ground — yet it gave **no accuracy gain** over `step 28` (`84.7%` vs. `84.8%`) while more than doubling tokens (`203 → 499`).

### Part C — Bringing GRPO Back
At that point, pure OPD clearly wasn’t going to beat `88.7%` on its own — without a right/wrong correctness reward, matching a teacher’s soft probabilities softens `pass@1`. So I gave up on pure OPD and ran **GRPO back on top** with `--bonus 0` (no extra reward for shrinking under 5×):

8. **`exp5` (`step 28` OPD) + 56 steps GRPO (`exp9`):** Climbed right back up to **`87.4%` val** (`97.0%` `pass@4`, `282` tok, `83.2%` ≤5×) — just 1.3 pts shy of Epoch 3 while 16% shorter.
9. **`exp9` + 25 steps of Epoch-3-style hard-question mix (`exp10`):** Unlike the first time we ran Epoch 3, the hard-question copy didn’t click here — `pass@4` edged up to `97.3%`, but `pass@1` slipped back to `86.7%`.

### The Plot Twist on the Full Test Set
I sent `exp9` (`step 28` OPD + 0.5 ep GRPO) — published as [`MrFearless45/minicpm5-1b-opd2b-grpo`](https://huggingface.co/MrFearless45/minicpm5-1b-opd2b-grpo) — to the full **1,319 × 4 GSM8K test set**:
- **`pass@1`:** `80.8%` (still 1.4 pts behind Epoch 3’s `82.2%`, though **+10.1 pts** ahead of GLM-5.3 + GRPO’s `70.7%`)
- **Mean tokens:** **`323`** (16% shorter than Epoch 3’s `384`, `0.6%` unfinished)
- **`pass@4`:** **`93.1%`!**

![Breaking the 3-Epoch GRPO pass@4 Ceiling](figures/fig4_pass4_breakthrough.png)

For **three straight epochs of pure GRPO**, `pass@4` had hit a brick wall at **`92.2–92.3%`** (`101–103` test questions stuck at `0/4`). Coaching 1B with its big brother via OPD and then polishing with GRPO finally **cracked that ceiling — unlocking 12 brand-new unseen test questions (`103 → 91` unsolvable)**.

---

## Aftermath: Did It Forget Everything Else?

A classic worry with fine-tuning a small model purely on math is **catastrophic forgetting** — it gets great at GSM8K and quietly forgets how to answer everything else.

I did a quick, informal spot-check on questions outside math *(not an extensive benchmark, so take this with a pinch of salt!)*. What stood out was reassuring: **answer quality didn’t appear to degrade — the reasoning just got shorter.** Even more telling, the non-math questions the GRPO model got wrong were **the exact same ones the base model got wrong too**; it simply spent far fewer tokens (~78% less) getting to the same answer instead of rambling in circles.

My hunch is that this comes down to how GRPO works: unlike SFT, where the model is forced to overwrite its style by copying external text, GRPO only reinforces things from **its own attempts** — so it seems much gentler on knowledge outside the training set.

---

## Wrapping Up: If You’re Just Getting Into RL

1. **You don’t need a giant teacher to fix overthinking.** Simple on-policy GRPO turned a `74.1%` rambling 1B model into an **`82.2%`** crisp one (`−78%` tokens), and pushed 2B to **`+66.8` points within 5×** in half an epoch.
2. **Don’t let an RL-tuned small model blindly copy a bigger model’s text.** Off-policy SFT hurt every single time we ran it — whether the teacher was GLM-5.3 (`−24.1` pts) or same-family MiniCPM5-2B (`−12.8` pts and `−6.2` pts).
3. **Pure RL sharpens; distillation widens.** GRPO still wins on single-try accuracy (`82.2%` vs. `80.8%`), while same-family **OPD + GRPO** widened what the model could solve across 4 tries (`92.2% → 93.1%`).

All code, training configs, and full reports live in **[Short-CoT on GitHub](https://github.com/MrFearless45/Short-CoT)**, and all three models are on Hugging Face:
- [`MrFearless45/minicpm5-1b-grpo-epoch3`](https://huggingface.co/MrFearless45/minicpm5-1b-grpo-epoch3) — Best `pass@1` (**82.2%** test, `384` tok)
- [`MrFearless45/minicpm5-1b-opd2b-grpo`](https://huggingface.co/MrFearless45/minicpm5-1b-opd2b-grpo) — Best `pass@4` (**93.1%** test, `80.8%` `pass@1`, `323` tok)
- [`MrFearless45/minicpm5-2b-grpo-step56`](https://huggingface.co/MrFearless45/minicpm5-2b-grpo-step56) — Concise 2B (**93.4%** val, `164` tok, `0.0%` unfinished)
