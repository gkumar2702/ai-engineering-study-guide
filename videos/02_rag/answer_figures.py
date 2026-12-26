"""Real answers from a small open model (Qwen2.5-1.5B-Instruct, Apache 2.0), with and without the instructions. Writes answer_figures.json."""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/ai-engineering-videos/hf"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code/02_rag"))
from corpus import DOCS

SYSTEM = re.search(r'SYSTEM = """(.*?)"""', (HERE.parents[1] / "code/02_rag/rag_answer.py").read_text(), re.S)[1]
CAN = ["How long do refunds take, and what if I paid with a gift card?", "What does error E1044 mean?", "Can I return an e-book?", "My item arrived broken. What should I do?", "How do I reset my password?",
       "Can I cancel my order?", "How long does express shipping take?", "Is there a warranty on electronics?", "What does E2210 mean?", "Within how many days can I ask for a refund?"]
CANT = ["Do you ship to Antarctica?", "Do you offer a student discount?", "Where is your office?", "Can I pay in instalments?", "What are your opening hours?",
        "Do you have a phone number I can call?", "Who founded the company?", "Can I change my delivery address after ordering?", "Do you sell refurbished laptops?", "How much does express shipping cost?"]
top = json.loads((HERE / "answer_sources.json").read_text())
name = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to("mps").eval()


def reply(system, q):
    sources = "\n".join(f"[{i}] {DOCS[d]}" for i, d in enumerate(top[q], 1))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": f"<sources>\n{sources}\n</sources>\n\nQuestion: {q}"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("mps")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=90, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


out = {s: {q: reply(p, q) for q in CAN + CANT} for s, p in {"plain": "You are a helpful customer support assistant.", "rules": SYSTEM}.items()}
(HERE / "answer_figures.json").write_text(json.dumps({"model": name, "can": CAN, "cant": CANT, "sources": top, "replies": out}, indent=1, ensure_ascii=False))
