---
language:
- en
license: apache-2.0
base_model: openbmb/MiniCPM5-1B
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

# MiniCPM5-1B-GRPO-Epoch3 (Short-CoT)

A **MiniCPM5-1B** checkpoint fine-tuned with 3 epochs of verifiable **Dr. GRPO** to eliminate reasoning overthinking on grade-school math word problems (GSM8K) while **increasing** accuracy.

- **Origin:** Fine-tuned from [`openbmb/MiniCPM5-1B`](https://huggingface.co/openbmb/MiniCPM5-1B) on GSM8K train (7,173 questions)
- **Code & full reports:** [Short-CoT on GitHub](https://github.com/MrFearless45/Short-CoT)
- **Article:** *Wait, Let Me Think About That — Actually, Never Mind, I’m Good* *(link once live on Hugging Face Blog)*
- **Sibling checkpoints:** [`MrFearless45/minicpm5-1b-opd2b-grpo`](https://huggingface.co/MrFearless45/minicpm5-1b-opd2b-grpo) (best `pass@4`: 93.1%, 323 tok) · [`MrFearless45/minicpm5-2b-grpo-step56`](https://huggingface.co/MrFearless45/minicpm5-2b-grpo-step56) (concise 2B: 93.4% val @ 164 tok)

## Benchmark Results (GSM8K Test Set, 1,319 × 4 = 5,276 attempts)

Evaluated with thinking mode enabled (`enable_thinking=True`), `temperature=0.9`, `top_p=0.95`, `max_tokens=4096`:

| Model | pass@1 | pass@4 | Unfinished | Mean tokens | Median tokens | ≤5× ref | Hesitations/ans |
|---|---|---|---|---|---|---|---|
| `openbmb/MiniCPM5-1B` (base) | 74.1% | 86.0% | 20.2% | 1,780 | 1,158 | 19.4% | 6.2 |
| **`minicpm5-1b-grpo-epoch3` (this model)** | **82.2% (+8.1)** | **92.2%** | **1.0%** | **384 (−78%)** | **213** | **75.8%** | **1.2** |
| `minicpm5-1b-opd2b-grpo` | 80.8% | 93.1% | 0.6% | 323 (−82%) | 183 | 76.1% | 0.7 |

## Training Summary & Notes
- **Algorithm:** Dr. GRPO (`beta=0`, DAPO clip-higher `0.2 / 0.28`, `G=8`, batch `64 × 8`, `lr=1e-6`, TRL + colocated vLLM).
- **Reward:** Verifiable GSM8K correctness + difficulty-scaled length allowance (`5×–10×` reference); shortness bonus set to `0` in Epoch 3 with a difficulty-weighted hard-question mix and gold-masked progressive hints.
- **Data:** 7,173 GSM8K train questions (300 held out for validation; GSM8K test set never used during training or selection).
- **Out-of-domain note (informal):** A small, non-extensive spot-check on non-math prompts showed reasoning remained concise without obvious catastrophic forgetting — missed questions matched the base model's misses, just reached in fewer tokens. Treat as anecdotal rather than a formal benchmark.

## Quick Usage (Transformers / vLLM)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "MrFearless45/minicpm5-1b-grpo-epoch3"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto")

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "James runs 3 sprints 3 times a week, 60 meters each. How many meters does he run a week? Put the final answer after 'Answer:'."}],
    tokenize=False, add_generation_prompt=True, enable_thinking=True,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=1024, temperature=0.9, top_p=0.95, do_sample=True)
print(tok.decode(out[0], skip_special_tokens=False))
```
