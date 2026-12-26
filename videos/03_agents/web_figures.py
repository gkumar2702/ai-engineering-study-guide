"""Measurements for chapters 9 and 10, made with the guide's own code and a local test site.

Needs transformers for the token counts. Writes web_figures.json, which figures.py reads.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/ai-engineering-videos/hf"))
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(HERE.parents[1] / "code/03_agents"))
import bot_verify as B
import robots
import web_agent as W
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
count = lambda text: len(tok(text).input_ids)

# the run of web_agent.py: one HTML page, its markdown copy, one blocked page, llms.txt twice
server, site = W.start_site()
agent = W.Agent()
html = agent.fetch(site + "/docs/refunds.html")[0]
md = agent.markdown_for(site + "/docs/refunds.html")
assert agent.fetch(site + "/admin/users")[0] is None
for _ in range(2):
    agent.answer_context(site, "How long do refunds take to reach my card?")
server.shutdown()

status = B.analyse(B.simulate_logs())[0]
bots = {k: v for k, v in status.items() if k != "not a declared AI bot"}
out = {"html": count(html), "markdown": count(md), "stats": agent.stats,
       "bots": sum(bots.values()), "spoofed": sum(v for k, v in bots.items() if k.startswith("spoofed")),
       "expected": [robots.decide(t, 200, b, p).allowed for _, t, b, p in robots.CASES],
       # answers of CPython's own Lib/urllib/robotparser.py, 26 December 2026
       "python": {"3.12.16": None, "3.14.11": None}}
prior = HERE / "web_figures.json"
if prior.exists():
    out["python"] = json.loads(prior.read_text())["python"]
prior.write_text(json.dumps(out, indent=1))
print(out)
