import math, re
from collections import Counter

STOPWORDS = {"a", "an", "the", "i", "my", "is", "it", "to", "of", "and", "or", "can", "do",
             "does", "what", "how", "if", "on", "in", "we", "you", "your", "until", "has", "been"}

def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]

class BM25:
    """Okapi BM25. k1 limits how much repeated terms count; b controls length normalization."""
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lens) / len(docs)
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        out = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            for t in tokenize(query):
                if t in tf:
                    num = tf[t] * (self.k1 + 1)
                    den = tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    s += self.idf[t] * num / den
            out.append(s)
        return out

if __name__ == "__main__":
    from corpus import DOCS
    ids, texts = list(DOCS), list(DOCS.values())
    bm25 = BM25(texts)
    for q in ["what does E1042 mean", "my parcel came broken"]:
        s = bm25.scores(q)
        top = sorted(range(len(s)), key=lambda i: -s[i])[:3]
        print(q, "->", [(ids[i], round(s[i], 2)) for i in top])
