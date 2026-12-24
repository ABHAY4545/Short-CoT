---
language:
- en
license: apache-2.0
base_model: openbmb/MiniCPM5-2B
tags:
- reasoning
- grpo
- reinforcement-learning
- gsm8k
- short-cot
- minicpm
datasets:
- openai/gsm8k
library_name: transformers
---

# MiniCPM5-2B-GRPO-Step56 (Short-CoT)

A **MiniCPM5-2B** checkpoint fine-tuned with just **0.5 epoch (56 steps)** of verifiable **Dr. GRPO** to cut reasoning tokens by **−87.5%** (`1,313 → 164` tokens, `1.27×` median GSM8K reference length) while boosting held-out accuracy by **+5.2 points** (`88.2% → 93.4%`) and eliminating truncation (`9.4% → 0.0%`).

Built as a concise, same-family teacher for MiniCPM5-1B distillation (cutting 1B student NLL on 2B traces nearly in half from `1.083` → `0.582`).

- **Origin:** Fine-tuned from [`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B) for 0.5 epoch (56 steps) of Dr. GRPO on GSM8K train
- **Code & full reports:** [Short-CoT on GitHub](https://github.com/MrFearless45/Short-CoT)
- **Article:** *Wait, Let Me Think About That — Actually, Never Mind, I’m Good* *(link once live on Hugging Face Blog)*
- **Sibling checkpoints:** [`MrFearless45/minicpm5-1b-grpo-epoch3`](https://huggingface.co/MrFearless45/minicpm5-1b-grpo-epoch3) · [`MrFearless45/minicpm5-1b-opd2b-grpo`](https://huggingface.co/MrFearless45/minicpm5-1b-opd2b-grpo)

## Held-Out Validation Results (300 GSM8K questions × 4 = 1,200 attempts)

Evaluated with thinking mode enabled (`enable_thinking=True`), `temperature=0.9` (`1.0` for base 2B), `top_p=0.95`, `max_tokens=4096`:

| Model | Val Acc | Unfinished | Mean tokens | Median tokens | Med / Ref | ≤2× ref | ≤5× ref | 1B Student NLL |
|---|---|---|---|---|---|---|---|---|
| `openbmb/MiniCPM5-2B` (base) | 88.2% | 9.4% | 1,313 | 780 | 8.80× | 2.2% | 25.2% | 1.083 |
| **`minicpm5-2b-grpo-step56` (this model)** | **93.4% (+5.2)** | **0.0%** | **164 (−87.5%)** | **115** | **1.27×** | **79.2%** | **92.0%** | **0.582** |

## Training Summary
- **Algorithm:** Dr. GRPO (`beta=0`, `G=8`, batch `64 × 8`, `lr=1e-6`, `bonus=0.1`, TRL + colocated vLLM) for 56 steps (0.5 epoch, ~89 min on 1× A100-SXM4-80GB).
- **Note on weight precision:** Saved in `fp32` (~9.4 GB) directly from training; load with `dtype="bfloat16"` for ~4.7 GB inference.

## Quick Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "MrFearless45/minicpm5-2b-grpo-step56"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "Harry owns 3 geckos, 2 iguanas, and 4 snakes. Feeding costs $15/mo per gecko, $5/mo per iguana, $10/mo per snake. Yearly total? Put the final answer after 'Answer:'."}],
    tokenize=False, add_generation_prompt=True, enable_thinking=True,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=1024, temperature=0.9, top_p=0.95, do_sample=True)
print(tok.decode(out[0], skip_special_tokens=False))
```
