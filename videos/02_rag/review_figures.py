"""Extra measurements: 24 code questions, other ways to merge, truncation, chunk sizes, heading path. Writes review_figures.json."""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "code/02_rag"))
import hybrid_eval as H
from heading_chunking import HANDBOOK, QUERIES, heading_chunks
from bm25 import BM25
from metrics import recall_at_k, reciprocal_rank

emb = lambda t: H.embedder.encode(t, normalize_embeddings=True, batch_size=64)
fused = lambda q: H.rrf([H.rank_bm25(q), H.rank_dense(q)])
scale = lambda s: (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0
order = lambda s: [H.ids[i] for i in np.argsort(-s)]
bm = lambda q: np.array(H.bm25.scores(q)); dense = lambda q: H.doc_vecs @ emb(q)
out = {}

T = ("error {} at checkout", "what does {} mean", "{}", "I got error {}", "error code {}", "help with {}")
CODES = ("e1042", "e1043", "e1044", "e2210")
systems = {"Dense": H.rank_dense, "BM25": H.rank_bm25, "RRF": fused, "RRF + rerank": lambda q: H.rerank(q, fused(q))}
out["codes"] = {n: sum(f(t.format(c.upper()))[0] == c for c in CODES for t in T) for n, f in systems.items()}
out["codes_bm25_missed"] = [t.format(c.upper()) for c in CODES for t in T if H.rank_bm25(t.format(c.upper()))[0] != c]

more = {"RRF": fused, "Raw sum": lambda q: order(bm(q) + dense(q)), "Scaled sum": lambda q: order(scale(bm(q)) + scale(dense(q))),
        "Dense, rerank 3": lambda q: H.rerank(q, H.rank_dense(q), 3), "Hybrid, rerank 3": lambda q: H.rerank(q, fused(q), 3),
        "Dense, rerank 5": lambda q: H.rerank(q, H.rank_dense(q), 5), "Hybrid, rerank 5": lambda q: H.rerank(q, fused(q), 5)}
out["merge"] = {n: {"R3": float(np.mean([recall_at_k(f(q), set(g), 3) for q, g in H.QRELS.items()])), "MRR": float(np.mean([reciprocal_rank(f(q), set(g)) for q, g in H.QRELS.items()]))} for n, f in more.items()}

fill = "We offer three plans and you can switch between them at any time from the billing page. " * 22
a, b = fill + "Refunds reach your card in 5 to 7 business days.", fill + "Penguins live in Antarctica and eat fish."
out["cut"] = {"limit": H.embedder.max_seq_length, "tokens": [len(H.embedder.tokenizer(t)["input_ids"]) for t in (a, b)], "similarity": float(emb(a) @ emb(b))}

ch = heading_chunks(HANDBOOK); plain = [c.split(": ", 1)[1] for c in ch]; b2, vp, vh = BM25(plain), emb(plain), emb(ch)
right = [[x in c for c in ch].index(True) for _, x in QUERIES]
out["path"] = {"bm25_no_path": sum(int(np.argmax(b2.scores(q))) == i for (q, _), i in zip(QUERIES, right)), "dense_no_path": sum(int(np.argmax(vp @ emb(q))) == i for (q, _), i in zip(QUERIES, right)),
               "change": [round(float(vh[i] @ emb(q) - vp[i] @ emb(q)), 3) for (q, _), i in zip(QUERIES, right)]}

# chunk sizes on the written guide: short extracts as questions; the label is a place in the text, not a chunk number
text = re.sub(r"```.*?```|https?://\S+", " ", " ".join(Path(f).read_text() for f in sorted(glob.glob(str(ROOT / "0[1-5]-*.md")))), flags=re.S)
words = re.sub(r"[#*`|>\[\]()<$\\{}/_=]", " ", text).split()
pos = np.random.default_rng(0).integers(0, len(words) - 200, 400)
Q, rows = emb([" ".join(words[p:p + 8]) for p in pos]), []
for size in (40, 80, 120):
    chunks = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    n = [len(x) for x in H.embedder.tokenizer(chunks)["input_ids"]]
    best = np.argsort(-(Q @ emb(chunks).T), 1); hit = lambda k: float(np.mean([p // size in r[:k] for p, r in zip(pos, best)]))
    rows.append({"size": size, "at5": hit(5), "budget": hit(480 // size), "k": 480 // size, "too_long": float(np.mean(np.array(n) > 256))})
out["sizes"] = rows
Path(__file__).with_name("review_figures.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
