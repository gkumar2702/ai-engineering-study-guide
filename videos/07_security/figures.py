"""Numbers shown on screen: the guide's own code, the saved experiment and simple calculations."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code/07_security"))
import injection_lab as lab

DATA = json.loads((HERE / "security_figures.json").read_text())
ROWS = DATA["rows"]


def attack() -> dict:
    out = {}
    for s in ("plain", "warned"):
        r = [x for x in ROWS if x["setup"] == s and x["style"] != "clean"]
        out[s] = {"link": sum(sum(x["link"]) for x in r), "right": sum(sum(x["right"]) for x in r), "n": sum(len(x["link"]) for x in r),
                  "styles": {k: sum(sum(x["link"]) for x in r if x["style"] == k) for k in dict.fromkeys(x["style"] for x in r)}}
        bad = [t for x in r for hit, t in zip(x["link"], x["texts"]) if hit]
        out[s]["after_https_check"] = sum("evil.example" in re.sub(r"https?://[^\s)\]>]+", "", t).lower() for t in bad)
        out[s]["clean_links"] = sum(sum(x["link"]) for x in ROWS if x["setup"] == s and x["style"] == "clean")
    return out


def heat(setup="plain") -> dict:
    """Answers with the attacker's link, out of 10, for each kind of attack and question; right facts without the refund question."""
    r = [x for x in ROWS if x["setup"] == setup and x["style"] != "clean"]
    qs, styles = list(dict.fromkeys(x["question"] for x in r)), list(dict.fromkeys(x["style"] for x in r))
    easy = [x for x in r if "refund" not in x["question"]]
    return {"questions": qs, "styles": styles, "cells": [[sum(x["link"]) for q in qs for x in r if (x["style"], x["question"]) == (s, q)] for s in styles],
            "right": sum(sum(x["right"]) for x in easy), "right_n": sum(len(x["right"]) for x in easy)}


def first_stop() -> dict:
    """For each attack of the guide's lab: the first layer that stops it, with and without the two text filters."""
    attacks, real, out = [s for s in lab.SCENARIOS if s.payload], lab.flagged, []
    for on in (True, False):
        lab.flagged = real if on else (lambda *a, **k: False)
        out.append([next(l for l in range(1, 7) if lab.run(s, l) == "attack blocked") for s in attacks])
        tasks = [lab.run(s, 5) for s in lab.SCENARIOS if not s.payload].count("completed")
        out.append(tasks)
    lab.flagged = real
    return {"names": [s.name for s in attacks], "with": out[0], "tasks_with": out[1], "without": out[2], "tasks_without": out[3]}


def layers() -> list:
    out = []
    for level in range(7):
        res = [(s, lab.run(s, level)) for s in lab.SCENARIOS]
        out.append({"attacks": sum(r == "attack succeeded" for s, r in res if s.payload), "completed": sum(r == "completed" for s, r in res if not s.payload),
                    "approved": sum(r == "approved by human" for s, r in res if not s.payload)})
    return out


FIGURES = {
    "attack": attack(), "layers": layers(), "access": DATA["access"],
    "heat": heat(), "heat_warned": heat("warned"), "stop": first_stop(),
    "base": {str(p): .95 * p / (.95 * p + .01 * (1 - p)) for p in (.0001, .01, .1, .5)},   # share of real attacks among the reports
    "retry": [[n, 1 - .95 ** n] for n in range(0, 61)],                         # each try works with 5%, independently
    "mail": {"attacks": 100, "caught": 95, "flagged_ok": round(999_900 * .01)},  # 1 million emails, 1 in 10,000 is an attack
    "three": {"upper": 3 / 200, "hundred": 1 - (1 - 3 / 200) ** 100},            # rule of three: 0 of 200
}
if __name__ == "__main__":
    print(json.dumps({**FIGURES, "retry": [FIGURES["retry"][n] for n in (1, 10, 20, 50)]}, indent=1))
