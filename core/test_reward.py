"""Unit tests for grpo_reward.py and hints.py. Run: python test_reward.py"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
from grpo_reward import RewardConfig, allowance_mult, group_rewards, is_correct, stop_tokens
from hints import hinted_question, revealed_steps

CFG = RewardConfig()
OK = "<think>48/2=24, 48+24=72</think>\nAnswer: 72"
WRONG = "<think>48+48=96</think>\nAnswer: 96"
OPEN = "<think>48/2=24, so 72... wait"


def test_is_correct():
    assert is_correct(OK, "72", False)
    assert not is_correct(WRONG, "72", False)
    assert not is_correct(OPEN, "72", False)          # reasoning never closed
    assert not is_correct(OK, "72", True)             # cut off by the generation limit


def test_allowance():
    assert allowance_mult(1.0, CFG) == 5.0
    assert allowance_mult(0.0, CFG) == 10.0
    assert [round(allowance_mult(k / 8, CFG), 3) for k in range(1, 8)] == [9.375, 8.75, 8.125, 7.5, 6.875, 6.25, 5.625]


def test_stop_line():
    assert stop_tokens(50, CFG) == 1500      # short worked solution: never below 1,500
    assert stop_tokens(150, CFG) == 1500     # 10x = 1,500
    assert stop_tokens(300, CFG) == 3000     # long worked solution: 10x


def test_group_rewards():
    ref = 100
    # 8 attempts, 4 correct -> p = 0.5 -> allowance 7.5x = 750 tokens; stop = max(10 x 100, 1500) = 1500
    texts = [OK, OK, OK, OK, WRONG, WRONG, OPEN, OPEN]
    toks = [150, 750, 1125, 1500, 300, 300, 1500, 1500]
    trunc = [False] * 6 + [True, True]
    r, g = group_rewards(texts, toks, trunc, ["72"] * 8, [ref] * 8, ["q"] * 8, CFG)
    assert g["q"]["correct"] == 3 and g["q"]["p"] == 3 / 8    # the 1,500-token answer hit the stop line
    r, g = group_rewards(texts, [150, 750, 1125, 1499, 300, 300, 1500, 1500], trunc, ["72"] * 8, [ref] * 8,
                         ["q"] * 8, CFG)
    assert g["q"]["correct"] == 4 and g["q"]["p"] == 0.5
    assert abs(r[0] - (1 + 0.1 * (1 - 150 / 750))) < 1e-9     # short and correct: bonus, 1.08
    assert r[1] == 1.0                                         # exactly at the allowance: 1
    assert abs(r[2] - 0.55) < 1e-9                             # halfway from 750 to 1500: 1 - 0.9 * 0.5
    assert 0.1 <= r[3] < 0.11                                  # just inside the stop line: about the floor
    assert r[4:] == [0.0] * 4                                  # wrong and unfinished score 0
    assert r[0] > r[1] > r[2] > r[3] > r[4]                    # shorter correct > longer correct > wrong


def test_bonus_is_small():
    # the best possible bonus never makes up for a wrong answer elsewhere: max correct reward is 1.1
    r, _ = group_rewards([OK], [1], [False], ["72"], [100], ["a"], CFG)
    assert 1.09 < r[0] <= 1.1


def test_per_prompt_stop():
    from train_grpo import per_prompt_params

    class SP:
        def __init__(self, m): self.max_tokens = m
        def clone(self): return SP(self.max_tokens)

    out = per_prompt_params(SP(4096), 3, [1500, 3000, 5000])
    assert [o.max_tokens for o in out] == [1500, 3000, 4096]
    one = SP(4096)
    assert per_prompt_params(one, 2, None) is one and per_prompt_params(one, 2, [1500]) is one


def test_groups_are_separate():
    r, g = group_rewards([OK, WRONG, OK, OK], [100] * 4, [False] * 4, ["72"] * 4, [50] * 4, ["a", "a", "b", "b"], CFG)
    assert g["a"]["p"] == 0.5 and g["b"]["p"] == 1.0
    assert g["a"]["allowance_tokens"] == 7.5 * 50 and g["b"]["allowance_tokens"] == 5 * 50


def test_hints():
    from hints import HintState
    steps = ["s1", "s2", "s3", "s4", "s5", "s6"]
    assert [revealed_steps(6, c) for c in (None, 0, 1, 2, 3, 4)] == [0, 4, 3, 2, 1, 0]   # less help as count rises
    assert [revealed_steps(3, c) for c in (0, 1, 2, 3)] == [2, 1, 1, 1]                 # short: coarse, >= 1 step
    assert revealed_steps(2, 0) == 1                                                   # never the last step
    assert revealed_steps(1, 0) == 0                                                   # nothing to reveal
    q, frac = hinted_question("Q?", steps, 1)
    assert "s3" in q and "s4" not in q and 0 < frac < 1
    assert hinted_question("Q?", steps, None) == ("Q?", 0.0)
    h = HintState()
    h.update(7, 0, 8); assert h.get(7) == 0
    h.update(7, 2, 8); assert h.get(7) == 2
    h.update(7, 4, 8); assert h.get(7) is None                                         # 4 of 8: no more hints
    h.update(9, 1, 4); assert h.get(9) == 2                                            # other group sizes scale


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
