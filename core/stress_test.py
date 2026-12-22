"""Qualitative check (not part of the acceptance rule): 8 attempts at the Elena 4-week problem, a harder-than-GSM8K
multi-step question. Correct answer 15.22248 km (week 1 = 3.28 km; x (1 + 1.1 + 1.21 + 1.331)). Graded strictly.
Usage: python elena_check.py MODEL_DIR [MODEL_DIR ...]"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import sys
from grading import PROMPT_SUFFIX, extract_answer, split_think

Q = ("Elena follows a progressive 4-week training plan, working out 3 times a week. In Week 1, every session begins "
     "with a 0.4-kilometer warm-up jog. On Mondays and Wednesdays, she runs 5 sprints of 75 meters each, followed by a "
     "0.35-kilometer cooldown jog. On Fridays, she increases her Monday sprint count by 40%, increases her sprint "
     "length by 20%, and skips the cooldown jog. At the start of each new week, she increases her total weekly running "
     "distance by 10% compared to the previous week. After 4 weeks, what is the total distance Elena runs in kilometers?")
GOLD = 15.22248

if len(sys.argv) > 2:  # one process per model: vLLM does not free GPU memory on del
    import subprocess
    for m in sys.argv[1:]:
        subprocess.run([sys.executable, __file__, m])
    sys.exit(0)

from vllm import LLM, SamplingParams
for m in sys.argv[1:]:
    llm = LLM(model=m, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.5, seed=0)
    tok = llm.get_tokenizer()
    chat = tok.apply_chat_template([{"role": "user", "content": Q + PROMPT_SUFFIX}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    out = llm.generate([{"prompt_token_ids": tok.encode(chat, add_special_tokens=False)}],
                       SamplingParams(n=8, temperature=0.9, top_p=0.95, max_tokens=3000), use_tqdm=False)[0]
    res = []
    for c in out.outputs:
        _, ans, closed = split_think(c.text)
        p = extract_answer(ans) if closed and c.finish_reason == "stop" else None
        res.append((len(c.token_ids), p, p is not None and abs(float(p) - GOLD) < 1e-4))
    print(f"ELENA {m}: correct {sum(r[2] for r in res)}/8, finished {sum(r[1] is not None for r in res)}/8, "
          f"tokens {sorted(r[0] for r in res)}, answers {[r[1] for r in res]}", flush=True)
    del llm
