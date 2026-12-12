"""Agent memory in two layers.

ShortTermMemory: the conversation itself. When it passes a token budget, the oldest
turns are replaced by a summary (compaction) and the most recent turns stay verbatim.
LongTermMemory: facts saved across sessions, recalled by embedding similarity.

Run: python memory.py      Needs: pip install numpy sentence-transformers
"""
import numpy as np
from sentence_transformers import SentenceTransformer


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)          # about 4 characters per English token


class ShortTermMemory:
    def __init__(self, budget_tokens: int, keep_recent: int, summarize):
        self.budget, self.keep_recent, self.summarize = budget_tokens, keep_recent, summarize
        self.summary = ""                   # running summary of compacted turns
        self.turns: list[dict] = []

    def add(self, role: str, text: str) -> None:
        self.turns.append({"role": role, "content": text})
        if self.tokens() > self.budget and len(self.turns) > self.keep_recent:
            old, self.turns = self.turns[:-self.keep_recent], self.turns[-self.keep_recent:]
            self.summary = self.summarize(self.summary, old)    # an LLM call in production

    def tokens(self) -> int:
        return estimate_tokens(self.summary) + sum(estimate_tokens(t["content"]) for t in self.turns)

    def as_messages(self) -> list[dict]:
        prefix = [{"role": "user", "content": f"Summary of earlier conversation: {self.summary}"},
                  {"role": "assistant", "content": "Understood."}] if self.summary else []
        return prefix + self.turns


class LongTermMemory:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.facts: list[str] = []
        self.vecs = np.empty((0, 384), dtype="float32")

    def save(self, fact: str) -> None:
        v = self.model.encode([fact], normalize_embeddings=True)
        sims = self.vecs @ v[0] if len(self.facts) else np.array([])
        if len(sims) and sims.max() > 0.7:                   # same topic: the newer fact replaces the old one
            i = int(sims.argmax()); self.facts[i] = fact; self.vecs[i] = v[0]
        else:
            self.facts.append(fact); self.vecs = np.vstack([self.vecs, v])

    def recall(self, query: str, k: int = 2, min_score: float = 0.3) -> list[tuple[str, float]]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.vecs @ q
        top = np.argsort(-sims)[:k]
        return [(self.facts[i], round(float(sims[i]), 2)) for i in top if sims[i] >= min_score]


def toy_summarize(previous: str, turns: list[dict]) -> str:
    """Stand-in for an LLM summary: keep the first 6 words of each user turn."""
    notes = [" ".join(t["content"].split()[:6]) for t in turns if t["role"] == "user"]
    return "; ".join(filter(None, [previous] + notes))


if __name__ == "__main__":
    stm = ShortTermMemory(budget_tokens=60, keep_recent=2, summarize=toy_summarize)
    chat = [("user", "Hi, I am planning a trip to Japan in April with my partner."),
            ("assistant", "Great. Do you want cities, nature, or both?"),
            ("user", "Mostly food and temples, we have about ten days in total."),
            ("assistant", "Kyoto and Osaka fit that well; Tokyo for two or three days."),
            ("user", "What is a good budget per day for two people?")]
    for role, text in chat:
        stm.add(role, text)
        print(f"after {role:9} turn: {stm.tokens():3} tokens, {len(stm.turns)} verbatim turns")
    print("summary:", stm.summary)

    ltm = LongTermMemory()
    for fact in ["User is vegetarian.", "User lives in Bengaluru.", "User prefers window seats.",
                 "User is vegetarian and avoids eggs."]:          # the last one updates the first
        ltm.save(fact)
    print("stored facts:", ltm.facts)
    print("recall 'choose seats on the flight':", ltm.recall("choose seats on the flight"))
    # A task phrased as an action rarely matches a stored preference...
    print("recall 'book a restaurant in Kyoto':", ltm.recall("book a restaurant in Kyoto"))
    # ...so agents first rewrite it into "which user facts matter here?" (an LLM call in production)
    print("recall 'user food and diet preferences':", ltm.recall("user food and diet preferences"))
