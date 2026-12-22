"""Reward for GRPO: correct answers within a per-question length allowance score 1, longer correct answers
score gradually less, wrong or unfinished answers score 0.

All lengths are in tokens and are measured against `ref` = the GSM8K worked solution's length (for a hinted
question, only the part of the solution that was not revealed).

    p          = share of this question's group (G attempts) that is correct
    allowance  = (base + extra * (1 - p)) * ref          5x when all correct ... 10x when almost none are
    stop       = max(stop_mult * ref, stop_min)          generation is cut here; = unfinished (0)
                 (10x the reference, but never below 1,500 tokens: a short worked solution does not mean the
                  question is easy to read)

    wrong / unfinished                -> 0
    correct, tokens <= allowance      -> 1 + bonus * (1 - tokens / allowance)     shorter = a little more (<= 1.1)
    correct, allowance < tokens       -> falls linearly from 1 to `floor` at `stop`

A correct answer always scores at least `floor` > 0, so it always beats a wrong one, and the bonus is small
next to correctness, so no length saving is worth risking the answer.
The gold answer is used only here, to grade. Nothing rewards "being wrong but short".
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
from dataclasses import dataclass

from grading import extract_answer, split_think


@dataclass
class RewardConfig:
    base: float = 5.0        # allowance multiple when the whole group is correct
    extra: float = 5.0       # added allowance as the group's success rate drops to 0
    stop_mult: float = 10.0  # stop line: stop_mult x ref ...
    stop_min: int = 1500     # ... but never fewer than this many tokens
    bonus: float = 0.1       # extra reward for a correct answer well inside the allowance
    floor: float = 0.1       # reward of a correct answer right at the stop line
    min_ref: int = 20        # never use a reference shorter than this (very short hinted remainders)


def is_correct(text: str, gold: str, truncated: bool) -> bool:
    """Same grading as the evaluation: reasoning must close, then a number after it must equal gold."""
    if truncated:
        return False
    _, ans, closed = split_think(text)
    if not closed or not ans.strip():
        return False
    pred = extract_answer(ans)
    return pred is not None and gold is not None and float(pred) == float(gold)


def allowance_mult(p: float, cfg: RewardConfig) -> float:
    return cfg.base + cfg.extra * (1.0 - p)


def stop_tokens(ref: int, cfg: RewardConfig) -> int:
    """Per-question generation limit; also used by train_grpo.py to cut generation there."""
    return int(max(cfg.stop_mult * max(ref, cfg.min_ref), cfg.stop_min))


def length_factor(tokens: int, allow: float, stop: float, cfg: RewardConfig) -> float:
    if tokens <= allow:
        return 1.0 + cfg.bonus * (1.0 - tokens / allow)
    if tokens > stop:
        return 0.0
    return 1.0 - (1.0 - cfg.floor) * (tokens - allow) / max(stop - allow, 1.0)


def correct_flags(texts, n_tokens, truncated, golds, refs, cfg: RewardConfig = RewardConfig()) -> list[bool]:
    # an attempt that reached its question's stop line is unfinished, whatever it says
    truncated = [tr or n >= stop_tokens(r, cfg) for tr, n, r in zip(truncated, n_tokens, refs)]
    return [is_correct(t, g, tr) for t, g, tr in zip(texts, golds, truncated)]


def count_groups(pairs) -> dict:
    """pairs = (key, correct) for every attempt of the batch, from every GPU."""
    groups = {}
    for k, c in pairs:
        g = groups.setdefault(k, dict(n=0, correct=0))
        g["n"] += 1
        g["correct"] += int(c)
    return groups


def group_rewards(texts, n_tokens, truncated, golds, refs, keys, cfg: RewardConfig = RewardConfig(),
                  correct=None, groups=None):
    """Score a batch. Attempts with the same `key` (question id) form one group.

    `correct` / `groups` may be passed in when a group's attempts are spread over several GPUs (the counts must
    then come from all of them). Returns (rewards, groups), groups[key] = dict(n, correct, p, allowance_tokens,
    stop_tokens).
    """
    if correct is None:
        correct = correct_flags(texts, n_tokens, truncated, golds, refs, cfg)
    if groups is None:
        groups = count_groups(zip(keys, correct))
    rewards = []
    for k, c, n, ref in zip(keys, correct, n_tokens, refs):
        g = groups[k]
        ref = max(ref, cfg.min_ref)
        g["p"] = g["correct"] / g["n"]
        g["allowance_tokens"] = allowance_mult(g["p"], cfg) * ref
        g["stop_tokens"] = stop_tokens(ref, cfg)
        rewards.append(length_factor(n, g["allowance_tokens"], g["stop_tokens"], cfg) if c else 0.0)
    return rewards, groups
