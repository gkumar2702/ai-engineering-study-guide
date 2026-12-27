"""The numbers that the scenes use: measured by framework_figures.py, see framework_figures.json."""
import json
from pathlib import Path

DATA = json.loads((Path(__file__).parent / "framework_figures.json").read_text())
FIGURES = {k: v for k, v in DATA.items() if k in ("crash", "email", "ledger", "handoff", "chunks", "overhead")}
FIGURES["hidden"] = {"dspy": {k: v for k, v in DATA["hidden"]["dspy"].items() if k.endswith("tokens")}}
FIGURES["dspy"] = {k: ({m: n for m, n in v.items() if m != "answers"} if isinstance(v, dict) else v)
                   for k, v in DATA.get("dspy", {}).items() if k != "demos"}

if __name__ == "__main__":
    print(json.dumps(FIGURES, indent=1))
