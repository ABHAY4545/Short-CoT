"""Partial-solution hints (QuestA-style) for questions the model cannot solve well yet.

The hint shown the next time a question comes up depends on how many of its G = 8 attempts were correct
the last time it was seen:

    correct last time    share of the worked solution's steps shown
          0                  3/4
          1                  1/2
          2                  1/3
          3                  1/5
        >= 4                 none (plain question)

At least one step is shown whenever a hint is due, and the last step (which states the answer) is never shown,
so very short solutions get coarser hints. Questions are always plain the first time, and always plain at test time.
Once half the attempts succeed, the group's correct-vs-wrong contrast is strong enough to learn from unaided.

Two options added for epoch 3:
- shift = k: hint k levels less than the table (shift 1: 0 correct -> 1/2, 1 -> 1/3, 2 -> 1/5, 3 -> none), because the
  model the hint level was measured on is older than the one being trained.
- gold given: a hint never shows a step that states the final answer. The shown steps stop before the first step
  containing the gold number (in 7% of epoch-2 hints an intermediate step already stated it); if that leaves
  nothing, the question is asked plain.
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import json
import re
from pathlib import Path

HINT_SHARE = {0: 3 / 4, 1: 1 / 2, 2: 1 / 3, 3: 1 / 5}  # key = attempts correct last time
NO_HINT_FROM = 4


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def states_gold(step: str, gold) -> bool:
    """True if any number in the step equals the gold answer."""
    if gold is None:
        return False
    try:
        g = float(str(gold).replace(",", ""))
    except ValueError:
        return False
    for m in NUM.findall(step):
        try:
            if float(m.replace(",", "").rstrip(".")) == g:
                return True
        except ValueError:
            pass
    return False


def revealed_steps(n_steps: int, last_correct: int | None, shift: int = 0) -> int:
    if last_correct is not None:
        last_correct += shift
    share = HINT_SHARE.get(last_correct) if last_correct is not None else None
    if not share or n_steps < 2:
        return 0
    return min(max(1, int(share * n_steps)), n_steps - 1)


def hinted_question(question: str, steps: list[str], last_correct: int | None, shift: int = 0,
                    gold=None) -> tuple[str, float]:
    """Returns (question text with hint, share of the worked solution revealed, by characters)."""
    k = revealed_steps(len(steps), last_correct, shift)
    if gold is not None:
        for i in range(k):
            if states_gold(steps[i], gold):
                k = i
                break
    if k == 0:
        return question, 0.0
    shown = steps[:k]
    frac = sum(len(s) for s in shown) / max(sum(len(s) for s in steps), 1)
    hint = "\n".join(shown)
    return f"{question}\n\nThe solution starts like this:\n{hint}", frac


class HintState:
    """Correct count from the last visit, per question that still needs a hint (fewer than 4 of 8 correct).
    Saved next to the checkpoints so a resumed run keeps it."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.last: dict[str, int] = {}
        if path and path.exists():
            self.last = json.loads(path.read_text())

    def get(self, key) -> int | None:
        """None = no hint due."""
        return self.last.get(str(key))

    def update(self, key, n_correct: int, n: int):
        # scale to 8 attempts so a different group size keeps the same thresholds
        c = round(n_correct * 8 / n)
        if c >= NO_HINT_FROM:
            self.last.pop(str(key), None)
        else:
            self.last[str(key)] = c

    def counts(self) -> dict[int, int]:
        c = {k: 0 for k in HINT_SHARE}
        for v in self.last.values():
            c[v] += 1
        return c

    def save(self, path: Path | None = None):
        p = path or self.path
        if p:
            p.write_text(json.dumps(self.last))
