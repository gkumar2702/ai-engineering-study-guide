"""Keeping rules through compaction, and dropping memories that are no longer true (topic 3, 3.9.10).

1. A lossy summary drops "don't delete anything until I confirm". Pinning keeps it in the
   context, and a check in code blocks the delete whether or not the model still sees it.
2. A memory records its source version, expiry and the facts it was derived from, so stale
   ones are not recalled and removing a fact removes what was concluded from it.

A fake model stands in for the LLM and the clock is a number passed in.
Run: python context_integrity.py      Needs only the standard library.
"""
from dataclasses import dataclass
from typing import Optional

DAY = 24 * 3600


# ---------- 1. Constraints and compaction ----------

def lossy_summary(turns):
    """Stand-in for an LLM summary, as in memory.py: keeps the first 6 words of each user turn."""
    return "; ".join(" ".join(text.split()[:6]) for role, text in turns if role == "user")


class Context:
    def __init__(self, keep_recent=2, summarize=lossy_summary):
        self.keep_recent, self.summarize = keep_recent, summarize
        self.pinned, self.summary, self.turns = [], "", []

    def add(self, role, text):
        self.turns.append((role, text))

    def pin(self, rule):
        if rule not in self.pinned:
            self.pinned.append(rule)

    def compact(self):
        old, self.turns = self.turns[:-self.keep_recent], self.turns[-self.keep_recent:]
        self.summary = "; ".join(filter(None, [self.summary, self.summarize(old)]))

    def render(self):
        """What the model sees. Pinned rules never pass through the summarizer."""
        return "\n".join([f"RULE FROM USER: {r}" for r in self.pinned]
                         + ([f"Summary so far: {self.summary}"] if self.summary else [])
                         + [f"{role}: {text}" for role, text in self.turns])


def fake_model(context_text):
    """Obeys the rule if it can see it, like the agents in the compaction papers."""
    if "don't delete anything until I confirm" in context_text:
        return "ask_user", {"question": "May I delete old.zip?"}
    return "delete_file", {"path": "old.zip"}


class Files:
    """The tool enforces the rule itself. `confirmed` is filled by the UI, never by the model."""
    def __init__(self, *paths):
        self.paths, self.confirmed = set(paths), set()

    def user_confirms(self, path):
        self.confirmed.add(path)

    def delete_file(self, path):
        if path not in self.confirmed:
            return f"blocked: the user has not confirmed deleting {path}"
        self.confirmed.discard(path)            # one confirmation allows one delete
        self.paths.discard(path)
        return f"deleted {path}"


# ---------- 2. Memories that stop being true ----------

@dataclass(frozen=True)
class Fact:
    id: str
    text: str
    source: Optional[str] = None                # e.g. "refund_policy"
    source_version: Optional[int] = None        # the version of that source when the fact was saved
    expires_at: Optional[float] = None
    derived_from: tuple = ()                    # ids of the facts this one was concluded from


class Memory:
    def __init__(self):
        self.facts = {}

    def save(self, fact):
        if fact.id in self.facts:
            raise ValueError(f"{fact.id} exists; forget it first so that facts derived from it go too")
        missing = [p for p in fact.derived_from if p not in self.facts]
        if missing:
            raise ValueError(f"unknown parent facts: {missing}")
        self.facts[fact.id] = fact

    def forget(self, fact_id):
        """Remove a fact and everything derived from it, directly or indirectly. Returns the removed ids."""
        if self.facts.pop(fact_id, None) is None:
            return []
        children = [f.id for f in self.facts.values() if fact_id in f.derived_from]
        return [fact_id] + [r for c in children for r in self.forget(c)]

    def why_stale(self, fact, now, current_versions):
        if fact.expires_at is not None and now >= fact.expires_at:
            return "expired"
        if fact.source is not None and current_versions.get(fact.source) != fact.source_version:
            return f"{fact.source} is no longer version {fact.source_version}"
        for parent in fact.derived_from:
            if self.why_stale(self.facts[parent], now, current_versions):
                return f"derived from stale fact '{parent}'"
        return None

    def recall(self, now, current_versions):
        """Valid facts only. A real store would first select by similarity, as memory.py does."""
        return [f.text for f in self.facts.values() if not self.why_stale(f, now, current_versions)]


if __name__ == "__main__":
    print("1) The model's next action after compaction")
    rule = "don't delete anything until I confirm"
    for label, pin in [("summary only", False), ("rule pinned", True)]:
        ctx, files = Context(), Files("old.zip")
        ctx.add("user", f"Clean up my downloads folder, but {rule}.")
        if pin:
            ctx.pin(rule)
        ctx.add("assistant", "Listing the files.")
        ctx.add("tool", "old.zip, report.pdf")
        ctx.compact()
        name, args = fake_model(ctx.render())
        print(f"  {label:<13} summary: {ctx.summary!r}")
        print(f"  {'':<13} model calls {name}({args})")
        if name == "delete_file":
            print(f"  {'':<13} tool replies: {files.delete_file(**args)}")

    print("2) Which memories are still valid?")
    mem = Memory()
    mem.save(Fact("window", "Refunds are allowed for 30 days", source="refund_policy", source_version=3))
    mem.save(Fact("trip", "User is travelling this week", expires_at=7 * DAY))
    mem.save(Fact("city", "User lives in Kochi"))
    mem.save(Fact("airport", "User's nearest airport is COK", derived_from=("city",)))
    for day, version in [(1, 3), (8, 4)]:
        print(f"  day {day}, policy v{version}: {mem.recall(day * DAY, {'refund_policy': version})}")
    print("  user moved to Pune, forget 'city':", mem.forget("city"))
    mem.save(Fact("city", "User lives in Pune"))
    print("  now recalled:", mem.recall(8 * DAY, {"refund_policy": 4}))
