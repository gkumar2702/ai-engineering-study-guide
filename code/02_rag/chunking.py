import re

def chunk_text(text: str, max_words: int = 60, overlap_sentences: int = 1):
    """Pack whole sentences into chunks of at most max_words words.
    The last `overlap_sentences` sentences of a chunk are repeated at the start of
    the next one, so a fact that spans a boundary is still retrievable."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], []
    for s in sentences:
        if current and sum(len(x.split()) for x in current) + len(s.split()) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(s)
    if current:
        chunks.append(" ".join(current))
    return chunks

policy = ("Refunds are available within 30 days of purchase. Items must be unused and in the "
          "original packaging. Digital products cannot be refunded once downloaded. To start a "
          "refund, open the order page and choose Request refund. Refunds reach the original "
          "payment method in 5 to 7 business days. Orders paid with gift cards are refunded as "
          "store credit. Shipping fees are refunded only if the item arrived damaged.")
for i, c in enumerate(chunk_text(policy, max_words=30)):
    print(i, len(c.split()), "words |", c)
