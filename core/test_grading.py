"""Run: python test_grading.py  (no GPU needed)"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
from grading import extract_answer, gold_answer, normalize, score, split_think


def test_normalize():
    assert normalize("$70,000") == "70000"
    assert normalize("18.00") == "18"
    assert normalize("3.5") == "3.5"
    assert normalize("-4") == "-4"
    assert normalize("25%") == "25"
    assert normalize("no number") is None


def test_gold():
    assert gold_answer("Janet sells ... <<16-3-4=9>>9 ...\n#### 18") == "18"
    assert gold_answer("... #### 1,000") == "1000"


def test_extract():
    assert extract_answer("So the profit is $70,000.\n\nAnswer: $70,000") == "70000"
    assert extract_answer("**Answer:** 18") == "18"
    assert extract_answer("The answer is: 42 dollars") == "42"
    assert extract_answer("Thus \\boxed{3} is it") == "3"
    assert extract_answer("She makes 9 * 2 = 18 dollars") == "18"
    assert extract_answer("Answer: 5 apples, which is 2 more than 3") == "5"
    assert extract_answer("") is None


def test_split_think():
    think, ans, closed = split_think("let me think\n</think>\n\nAnswer: 4")
    assert closed and "Answer: 4" in ans and "let me think" in think
    assert split_think("wait wait wait")[2] is False


def test_score():
    r = score("Wait, hmm.\n</think>\nAnswer: 18", "18", True, "stop", 10)
    assert r["correct"] and r["finished"] and r["hesitations"] == 2
    r = score("Wait... still going", "18", True, "length", 4096)
    assert not r["finished"] and r["hit_limit"] and not r["correct"]
    # an answer number inside the reasoning must not count if the model never finished
    r = score("so it is 18, but wait", "18", True, "length", 4096)
    assert not r["correct"]
    r = score("Answer: 18", "18", False, "stop", 5)
    assert r["correct"] and r["finished"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
