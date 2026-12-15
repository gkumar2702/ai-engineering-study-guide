"""Fixed-size chunking vs heading-aware chunking on a Markdown document.

Fixed-size chunking cuts every N words, ignoring structure, so a chunk can start in the
middle of one section and end in the next, and the sentence that answers a question can
lose the heading that says what it is about. Heading-aware chunking splits at headings
first, packs paragraphs up to a size limit with about 15% overlap, and puts the heading
path at the start of every chunk.

Production systems use 400-800 tokens per chunk; this demo uses a short document, so the
limits are in words and scaled down (60 words).
"""
import re
from bm25 import BM25

HANDBOOK = """# Help centre

## Plans and billing
We offer three plans: Starter, Team and Business. Prices are listed per seat per month.
You can switch plans at any time from the Billing page.

When you upgrade, the new price applies immediately and we charge the difference for the rest of the cycle. When you downgrade, the change starts at the next billing date.

## Refunds
Annual plans can be cancelled for a full refund within 14 days of purchase. After 14 days, the plan stays active until the end of the term and is not refunded.

The money goes back to the original payment method. It usually arrives in 5 to 7 business days, and card issuers can take up to 10.

## Account security
Turn on two-step verification from the Security page. We support authenticator apps and hardware keys, but not SMS codes.

If you lose your second factor, use one of the ten recovery codes you saved at setup. Each code works once.

## Data export
Admins can export all workspace data as JSON from Settings. The export link is emailed and expires after 24 hours.

Exports larger than 5 GB are split into parts of 1 GB each.
"""

def fixed_size_chunks(text: str, size: int = 60, overlap: float = 0.15) -> list[str]:
    """Windows of `size` words, each starting `size * (1 - overlap)` words after the last."""
    words = text.split()
    step = max(1, int(size * (1 - overlap)))
    chunks, i = [], 0
    while True:
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            return chunks
        i += step

def heading_chunks(text: str, max_words: int = 60, overlap: float = 0.15) -> list[str]:
    """Split at Markdown headings, pack paragraphs up to max_words, repeat the last
    ~15% of words at the start of the next chunk in the same section, and prefix each
    chunk with its heading path (for example 'Help centre > Refunds')."""
    chunks, path = [], []
    sections = re.split(r"^(#{1,6} .+)$", text, flags=re.M)
    body_for = {}
    order = []
    for part in sections:
        m = re.match(r"^(#{1,6}) (.+)$", part.strip())
        if m:
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
            key = " > ".join(path)
            order.append(key)
            body_for[key] = ""
        elif order:
            body_for[order[-1]] += part
    for key in order:
        paragraphs = [" ".join(p.split()) for p in body_for[key].split("\n\n") if p.strip()]
        current: list[str] = []
        for para in paragraphs:
            words = para.split()
            if current and len(current) + len(words) > max_words:
                chunks.append(f"{key}: " + " ".join(current))
                keep = max(1, int(len(current) * overlap))
                current = current[-keep:]
            current += words
        if current:
            chunks.append(f"{key}: " + " ".join(current))
    return chunks

# Each query: (question, a phrase the retrieved chunk must contain to answer it)
QUERIES = [
    ("how long does a refund take to arrive", "5 to 7 business days"),
    ("can I get my money back on an annual plan", "within 14 days"),
    ("what happens to the price when I downgrade", "next billing date"),
    ("I lost my second factor for two-step verification", "recovery codes"),
    ("how long is the data export link valid", "expires after 24 hours"),
    ("can I use SMS codes for account security", "not SMS codes"),
]

def evaluate(name: str, chunks: list[str]) -> int:
    bm25 = BM25(chunks)
    hits = 0
    print(f"{name}: {len(chunks)} chunks")
    for q, answer in QUERIES:
        scores = bm25.scores(q)
        top = max(range(len(chunks)), key=lambda i: scores[i])
        hit = answer in chunks[top]
        hits += hit
        print(f"  {'hit ' if hit else 'MISS'} {q!r} -> chunk {top}: {chunks[top][:70]}...")
    print(f"  top-1 hit rate: {hits}/{len(QUERIES)}\n")
    return hits

if __name__ == "__main__":
    fixed = fixed_size_chunks(HANDBOOK)
    heading = heading_chunks(HANDBOOK)
    print("Chunk 1 of each method:")
    print("  fixed:  ", fixed[1])
    print("  heading:", heading[1], "\n")
    evaluate("Fixed-size (60 words, 15% overlap)", fixed)
    evaluate("Heading-aware (max 60 words, 15% overlap)", heading)
