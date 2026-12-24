---
language:
- en
license: apache-2.0
base_model: openbmb/MiniCPM5-1B
tags:
- reasoning
- distillation
- on-policy-distillation
- grpo
- gsm8k
- short-cot
- minicpm
datasets:
- openai/gsm8k
library_name: transformers
---

# MiniCPM5-1B-OPD2B-GRPO (Short-CoT)

A **MiniCPM5-1B** checkpoint trained via **same-family On-Policy Distillation (OPD)** from a GRPO-trimmed `MiniCPM5-2B` teacher (`checkpoint-28`, `217` mean tokens, `92.7%` val) followed by **0.5 epoch (56 steps) of `--bonus 0` GRPO**.

This model **broke the 3-epoch pure-GRPO `pass@4` ceiling on GSM8K test** (`92.2%` → **`93.1%`**, unlocking 12 brand-new unseen test questions) while using **16% fewer tokens** than GRPO Epoch 3 (`323` vs. `384`).

- **Origin:** Started from [`MrFearless45/minicpm5-1b-grpo-epoch3`](https://huggingface.co/MrFearless45/minicpm5-1b-grpo-epoch3) (base: [`openbmb/MiniCPM5-1B`](https://huggingface.co/openbmb/MiniCPM5-1B)), coached by GRPO-trimmed [`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B) (`step28`)
- **Code & full reports:** [Short-CoT on GitHub](https://github.com/MrFearless45/Short-CoT)
- **Article:** *Wait, Let Me Think About That — Actually, Never Mind, I’m Good* *(link once live on Hugging Face Blog)*
- **Sibling checkpoints:** [`MrFearless45/minicpm5-1b-grpo-epoch3`](https://huggingface.co/MrFearless45/minicpm5-1b-grpo-epoch3) (best `pass@1`: 82.2%) · [`MrFearless45/minicpm5-2b-grpo-step56`](https://huggingface.co/MrFearless45/minicpm5-2b-grpo-step56) (concise 2B: 93.4% val @ 164 tok)

## Benchmark Results (GSM8K Test Set, 1,319 × 4 = 5,276 attempts)

Evaluated with thinking mode enabled (`enable_thinking=True`), `temperature=0.9`, `top_p=0.95`, `max_tokens=4096`:

| Model | pass@1 | pass@4 | 0/4 unsolvable | Unfinished | Mean tokens | Median | ≤5× ref |
|---|---|---|---|---|---|---|---|
| `openbmb/MiniCPM5-1B` (base) | 74.1% | 86.0% | 185 | 20.2% | 1,780 | 1,158 | 19.4% |
| `minicpm5-1b-grpo-epoch3` | **82.2%** | 92.2% | 103 | 1.0% | 384 | 213 | 75.8% |
| **`minicpm5-1b-opd2b-grpo` (this model)** | 80.8% | **93.1% (+0.9)** | **91 (−12)** | **0.6%** | **323 (−82%)** | **183** | **76.1%** |

## Training Summary
1. **Start:** `MrFearless45/minicpm5-1b-grpo-epoch3`.
2. **Stage 1 — On-Policy Distillation (1 epoch):** TRL `DistillationTrainer` (`beta=1.0`, full-vocabulary reverse-KL, `lr=2e-6`, colocated vLLM) against frozen `bf16` MiniCPM5-2B (`step28`) on 6,647 GSM8K train questions where 2B scored ≥3/4 plain correct (`84.8%` val, `96.3%` pass@4, `203` tok).
3. **Stage 2 — GRPO Polish (0.5 epoch / 56 steps):** Dr. GRPO with `--bonus 0`, `lr=1e-6`, no hints (`87.4%` val, `97.0%` pass@4 → `80.8%` test, `93.1%` pass@4).

## Quick Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "MrFearless45/minicpm5-1b-opd2b-grpo"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto")

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "A farmer loads 100 bags of lemons weighing 8 kg each onto a 900 kg truck. How many more kg can still be loaded? Put the final answer after 'Answer:'."}],
    tokenize=False, add_generation_prompt=True, enable_thinking=True,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=1024, temperature=0.9, top_p=0.95, do_sample=True)
print(tok.decode(out[0], skip_special_tokens=False))
```
