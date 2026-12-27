"""The numbers that the scenes use: measured by interp_figures.py, see interp_figures.json."""
import json
from pathlib import Path

D = json.loads((Path(__file__).parent / "interp_figures.json").read_text())
drop = lambda d, *keys: {k: v for k, v in d.items() if k not in keys}
germany = lambda rows: next(r for r in rows if r["country"] == "Germany")
steer, ind = D["steer"]["steer"], D["induction"]
FIGURES = {
    "shapley": D["shapley"],
    "words": drop(D["words"], "rows", "lens_rank") | {"germany": germany(D["words"]["rows"]), "lens_first": sorted(D["words"]["lens_first_layer"])},
    "contrast": drop(D["contrast"], "rows") | {"germany": germany(D["contrast"]["rows"])},
    "probe": {"layers": D["steer"]["layers"], "bag": D["steer"]["bag_of_words_test"]},
    "steer": {"rows": [drop(r, "texts") for r in steer["rows"]], "norm": steer["norm"], "activation": steer["activation_norm"]},
    "patch": {k: D["patching"][k] for k in ("heads", "s2", "end", "clean_diff", "corrupt_diff", "small", "looks_at")} | {"grid": D["patching"]["grids"][0]},
    "induction": ind,
    "superposition": D["superposition"],
    "sae": D["sae"],
    "hint": drop(D["hint"], "rows") | {"hand": D["hand"]},
}

if __name__ == "__main__":
    print(json.dumps(FIGURES, indent=1))
