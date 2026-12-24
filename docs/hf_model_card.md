---
language:
- en
license: apache-2.0
base_model:
- openbmb/MiniCPM5-1B
- openbmb/MiniCPM5-2B
tags:
- reasoning
- grpo
- on-policy-distillation
- gsm8k
- short-cot
- minicpm
datasets:
- openai/gsm8k
library_name: transformers
---

# Short-CoT

All three checkpoints from the **Short-CoT** experiment live together in this repo, because they tell one connected story: cutting reasoning overthinking in small thinking models (**MiniCPM5-1B** & **MiniCPM5-2B** on GSM8K) using **GRPO** and **On-Policy Distillation (OPD)**.

- **Code & full reports:** [Short-CoT on GitHub](https://github.com/ABHAY4545/Short-CoT)
- **Article:** *Wait, Let Me Think About That — Actually, Never Mind, I’m Good* *(link once live on Hugging Face Blog)*

## Checkpoints in This Repo

| Subfolder | Origin (Base Model) | Training Recipe | Headline Result |
|---|---|---|---|
| `minicpm5-1b-grpo-epoch3/` | [`openbmb/MiniCPM5-1B`](https://huggingface.co/openbmb/MiniCPM5-1B) | 3 epochs verifiable Dr. GRPO (`--bonus 0` in Ep 3, leak-free hints, hard mix) | **82.2%** GSM8K test (**+8.1**), `384` mean tok (**−78%**) |
| `minicpm5-1b-opd2b-grpo/` | `minicpm5-1b-grpo-epoch3` | 1 ep On-Policy Distillation (`2B step28`) + 0.5 ep GRPO (`--bonus 0`) | **93.1% `pass@4`** (12 new questions vs. Ep 3), `80.8%` `pass@1`, `323` tok |
| `minicpm5-2b-grpo-step56/` | [`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B) | 0.5 epoch (56 steps) Dr. GRPO (`bonus=0.1`) — saved in `fp32` | **93.4%** held-out val (**+5.2**), `164` tok (**−87.5%**), `0.0%` cut |

---

## Benchmarks

### MiniCPM5-1B — Full GSM8K Test Set (1,319 × 4 = 5,276 attempts)

`enable_thinking=True`, `temperature=0.9`, `top_p=0.95`, `max_tokens=4096`:

| Model | pass@1 | pass@4 | 0/4 unsolvable | Unfinished | Mean tok | Median | ≤5× ref | Hesit |
|---|---|---|---|---|---|---|---|---|
| `openbmb/MiniCPM5-1B` (base) | 74.1% | 86.0% | 185 | 20.2% | 1,780 | 1,158 | 19.4% | 6.2 |
| **`minicpm5-1b-grpo-epoch3`** | **82.2%** | 92.2% | 103 | 1.0% | 384 | 213 | 75.8% | 1.2 |
| **`minicpm5-1b-opd2b-grpo`** | 80.8% | **93.1%** | **91 (−12)** | **0.6%** | **323** | **183** | **76.1%** | **0.7** |

*(For reference: GLM-5.3 off-policy SFT dropped to `58.1%`, and GLM-5.3 + 2 rounds GRPO only reached `70.7%`.)*

### MiniCPM5-2B — Held-Out Validation Split (300 × 4 = 1,200 attempts)

| Model | Val Acc | Unfinished | Mean tok | Med / Ref | ≤5× ref | 1B Student NLL |
|---|---|---|---|---|---|---|
| `openbmb/MiniCPM5-2B` (base) | 88.2% | 9.4% | 1,313 | 8.80× | 25.2% | 1.083 |
| **`minicpm5-2b-grpo-step56`** | **93.4%** | **0.0%** | **164 (−87.5%)** | **1.27×** | **92.0%** | **0.582** |

---

## Quick Usage (`transformers`)

Pass `subfolder=` to load any of the three checkpoints from this repo:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "MrFearless45/Short-CoT"
subfolder = "minicpm5-1b-grpo-epoch3"  # or "minicpm5-1b-opd2b-grpo" / "minicpm5-2b-grpo-step56"

tok = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, subfolder=subfolder, dtype=torch.bfloat16, device_map="auto"
)

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "James runs 3 sprints 3 times a week, 60 meters each. How many meters does he run a week? Put the final answer after 'Answer:'."}],
    tokenize=False, add_generation_prompt=True, enable_thinking=True,
)
out = model.generate(
    **tok(prompt, return_tensors="pt").to(model.device),
    max_new_tokens=1024, temperature=0.9, top_p=0.95, do_sample=True,
)
print(tok.decode(out[0], skip_special_tokens=False))
```

*(Note: `minicpm5-2b-grpo-step56` is saved in `fp32` (~9.4 GB); loading with `dtype=torch.bfloat16` keeps inference memory at ~4.7 GB.)*

## Notes & Data
- **Training data:** 7,173 GSM8K train questions (`openai/gsm8k`); 300 held out for validation and checkpoint selection; the 1,319-question test set was never used during training or selection.
- **Out-of-domain note (informal):** A small, non-extensive spot-check on non-math prompts showed GRPO reasoning remained concise without obvious catastrophic forgetting — missed questions matched the base model's misses, just reached in fewer tokens. Treat as anecdotal rather than a formal benchmark.
- **Reproducibility:** Full training/distillation code, reward functions, unit tests, and experiment logs live in [Short-CoT on GitHub](https://github.com/ABHAY4545/Short-CoT).
