"""Answer extraction and per-response metrics for GSM8K. Shared by eval and (later) the GRPO reward."""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import re

PROMPT_SUFFIX = "\nPut the final answer after 'Answer:'."

# Diagnostic only (never used as a reward): words that typically start a second-guess.
HESITATION = re.compile(
    r"\b(wait|hmm+|but wait|actually|alternatively|let me (?:re)?check|let me reconsider|"
    r"hold on|let's double[- ]check|on second thought)\b",
    re.I,
)

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def gold_answer(gsm8k_answer: str) -> str:
    return normalize(gsm8k_answer.split("####")[-1])


def normalize(s):
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    m = re.search(_NUM, s)
    if not m:
        return None
    v = m.group(0).replace(",", "")
    try:
        f = float(v)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def split_think(text: str, close: str = "</think>"):
    """Return (reasoning, answer_part, closed). `close` ends the reasoning block
    ('</think>' for most models, '<channel|>' for Gemma 4)."""
    if close in text:
        think, _, ans = text.partition(close)
        for tag in ("<think>", "<|channel>thought", "<|channel>"):
            think = think.replace(tag, "")
        return think, ans, True
    return text, "", False


def extract_answer(answer_part: str):
    """Pull the final number from the visible answer: 'Answer:' line, then \\boxed{}, then last number."""
    if not answer_part or not answer_part.strip():
        return None
    m = re.findall(r"answer\s*(?:is)?\s*[:：]\s*\**\s*\$?\s*(" + _NUM + ")", answer_part, re.I)
    if m:
        return normalize(m[-1])
    m = re.findall(r"\\boxed\{([^{}]*)\}", answer_part)
    if m:
        return normalize(m[-1])
    nums = re.findall(_NUM, answer_part)
    return normalize(nums[-1]) if nums else None


def repeated_line_ratio(text: str) -> float:
    lines = [l.strip().lower() for l in text.splitlines() if len(l.strip()) > 20]
    return 0.0 if not lines else round(1 - len(set(lines)) / len(lines), 4)


def score(text: str, gold: str, thinking: bool, finish_reason: str, n_tokens: int, tokenizer=None, close: str = "</think>") -> dict:
    """Metrics for one response. finish_reason: 'stop' or 'length'. `close` = tag ending the reasoning."""
    hit_limit = finish_reason == "length"
    if thinking:
        think, ans, closed = split_think(text, close)
        finished = closed and bool(ans.strip()) and not hit_limit
    else:
        think, ans, closed = "", text, True
        finished = not hit_limit
    pred = extract_answer(ans) if finished else None
    think_tokens = len(tokenizer.encode(think, add_special_tokens=False)) if (tokenizer and thinking) else None
    return dict(
        pred=pred,
        correct=pred is not None and gold is not None and float(pred) == float(gold),
        finished=finished,
        hit_limit=hit_limit,
        closed_think=closed,
        tokens=n_tokens,
        think_tokens=think_tokens,
        hesitations=len(HESITATION.findall(think)),
        repeat_ratio=repeated_line_ratio(think),
    )
