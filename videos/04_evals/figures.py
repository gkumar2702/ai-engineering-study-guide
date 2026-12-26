"""Numbers shown on screen, computed with the study guide's own code."""
import contextlib
import io
import json
import math
import re
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CODE = HERE.parents[1] / "code/04_evals"
sys.path.insert(0, str(CODE))
import stats as st


def judge_runs() -> dict:
    """Counts from judge_figures.json, without the refund article: the judge prompt uses it as an example."""
    sys.path.insert(0, str(CODE.parent / "02_rag"))
    from corpus import DOCS
    d = json.loads((HERE / "judge_figures.json").read_text())
    rows = [r for r in d["verdicts"] if r["doc"] != "refund"]
    good, bad = ([r for r in rows if r["human"] == h] for h in ("PASS", "FAIL"))
    numbers = lambda t: set(re.findall(r"\d+", t))
    for r in rows:                                    # code check: a number in the answer that isn't in the article
        r["code"] = {"verdict": "FAIL" if numbers(r["answer"]) - numbers(DOCS[r["doc"]]) else "PASS"}
        r["both"] = {"verdict": "FAIL" if "FAIL" in (r["code"]["verdict"], r["vague"]["verdict"]) else "PASS"}
    right = lambda p, some: [int(r[p]["verdict"] == r["human"]) for r in some]
    out = {p: {"passed_good": sum(right(p, good)), "good": len(good), "caught_bad": sum(right(p, bad)), "bad": len(bad),
               "wrong": sum(right(p, [r for r in bad if r["kind"] == "wrong"])), "added": sum(right(p, [r for r in bad if r["kind"] == "added claim"]))}
           for p in ("vague", "rule", "examples", "critique", "code", "both")}
    tests = {k: st.mcnemar_exact(right("vague", some), right("critique", some)) for k, some in (("bad", bad), ("good", good))}
    pairs = [p for p in d["pairs"] if p["doc"] != "refund"]
    same = [p for p in pairs if p["x_first"] != p["y_first"]]
    return {"verdicts": out, "tests": tests, "pairs": {"n": len(pairs), "same": len(same), "own_words_lost": sum(p["kind"] == "both right" and p["x_first"] == "first" for p in same)}}


def comparison() -> dict:
    """Two versions on the same 300 simulated cases, as in stats.py; power from 200 repeated simulations."""
    def run(seed, n):
        rng = np.random.default_rng(seed); hard = rng.uniform(size=n)
        return (hard + rng.normal(0, .08, n) < .75).astype(int), (hard + rng.normal(0, .08, n) < .80).astype(int)
    a, b = run(7, 300)
    fixed, broken, p = st.mcnemar_exact(a, b)
    power = {str(n): sum(st.mcnemar_exact(*run(s, n))[2] < .05 for s in range(200)) for n in (100, 300)}
    return {"cells": "".join("BXFO"[2 * int(x == 0 and y == 1) + int(x == 1 and y == 0) + 3 * int(x == 0 and y == 0)] for x, y in zip(a, b)),
            "a": [st.mean_ci(a)[0], *st.mean_ci(a)[1]], "b": [st.mean_ci(b)[0], *st.mean_ci(b)[1]], "d": [st.paired_diff(a, b)[0], *st.paired_diff(a, b)[1]],
            "fixed": fixed, "broken": broken, "p": p, "power": power}


def printed(script: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runpy.run_path(str(CODE / script), run_name="__main__")
    return out.getvalue()


z, power_z = 1.959964, .841621
need = {"separate": math.ceil((z + power_z) ** 2 * (.8 * .2 + .85 * .15) / .05 ** 2),
        "paired": math.ceil((z * math.sqrt(.10) + power_z * math.sqrt(.10 - .05 ** 2)) ** 2 / .05 ** 2)}
tnr_half = 1.96 * math.sqrt(.6 * .4 / 20)
FIGURES = {"judge": judge_runs() if (HERE / "judge_figures.json").exists() else {}, "compare": comparison(), "need": need,
           "width": [[n, 196 * math.sqrt(.8 * .2 / n)] for n in range(20, 1001, 10)],
           "corrected": {"point": st.corrected_pass_rate(.90, .98, .60), "tnr": [.6 - tnr_half, .6 + tnr_half],
                         "low": st.corrected_pass_rate(.90, .98, .6 - tnr_half), "high": st.corrected_pass_rate(.90, .98, .6 + tnr_half)},
           "passk": {"any": [[k, 100 * (1 - .25 ** k)] for k in range(1, 9)], "all": [[k, 100 * .75 ** k] for k in range(1, 9)]}}

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in FIGURES.items() if k != "width"}, indent=0))
    print([(n, round(w, 1)) for n, w in FIGURES["width"] if n in (50, 100, 200, 400, 1000)])
    print(printed("agent_eval.py"))
