"""GLM distillation: choose the epoch-1 or epoch-2 checkpoint on the 300 held-out questions (data/val.jsonl, never trained on).

Rule, fixed BEFORE the run: the checkpoint with the higher held-out accuracy wins; if the two are within 1 point,
the one with fewer mean tokens wins. Only the winner is run on the test set (testing both and keeping the better
one would overstate the result).
Usage: python glm_distill/pick_checkpoint.py results/val_glm/e1.jsonl results/val_glm/e2.jsonl [results/val_glm/epoch3.jsonl]
Prints the table, then a last line: PICK <e1|e2>
"""
import json
import statistics as st
import sys
import pathlib as _pl
from collections import defaultdict


def summary(path):
    byq = defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        byq[r["idx"]].append(r)
    assert len(byq) == 300, f"{path}: expected 300 held-out questions, got {len(byq)}"
    rows = [x for v in byq.values() for x in v]
    return dict(acc=st.mean(st.mean(x["correct"] for x in v) for v in byq.values()), tok=st.mean(x["tokens"] for x in rows),
                unf=st.mean(not x["finished"] for x in rows))


def main():
    e1, e2 = summary(sys.argv[1]), summary(sys.argv[2])
    ref = summary(sys.argv[3]) if len(sys.argv) > 3 else None
    print(f"{'held-out (300 x 4)':20}{'accuracy':>10}{'tokens':>9}{'unfinished':>12}")
    n1, n2 = (_pl.Path(x).stem for x in sys.argv[1:3])
    for name, s in (("epoch 3 (start)", ref), (n1, e1), (n2, e2)):
        if s:
            print(f"{name:20}{s['acc']:10.1%}{s['tok']:9.0f}{s['unf']:12.1%}")
    if abs(e1["acc"] - e2["acc"]) < 0.01:
        pick, why = ("e1", "accuracy within 1 point; fewer tokens") if e1["tok"] < e2["tok"] else ("e2", "accuracy within 1 point; fewer tokens")
    else:
        pick, why = ("e1", "higher accuracy") if e1["acc"] > e2["acc"] else ("e2", "higher accuracy")
    print(f"reason: {why}")
    print(f"PICK {n1 if pick == 'e1' else n2}")


if __name__ == "__main__":
    main()
