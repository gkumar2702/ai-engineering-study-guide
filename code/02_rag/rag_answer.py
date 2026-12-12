"""Answer a question from retrieved chunks, with numbered citations and an "I don't know" path.

Run: python rag_answer.py
Needs: pip install anthropic numpy sentence-transformers, and ANTHROPIC_API_KEY set.
"""
from anthropic import Anthropic

from corpus import DOCS
from hybrid_eval import hybrid_search

client = Anthropic()  # reads ANTHROPIC_API_KEY

SYSTEM = """Answer the customer's question using only the numbered sources.
Cite every claim with its source number in square brackets, like [2].
If the sources do not contain the answer, reply exactly: I don't know based on the help articles."""


def answer(question: str, k: int = 3) -> str:
    doc_ids = hybrid_search(question, k)
    sources = "\n".join(f"[{i}] {DOCS[d]}" for i, d in enumerate(doc_ids, start=1))
    resp = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=300,
        system=SYSTEM,
        messages=[{
            "role": "user",
            "content": f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}",
        }],
    )
    return next(b.text for b in resp.content if b.type == "text")


if __name__ == "__main__":
    print(answer("How long do refunds take, and what if I paid with a gift card?"))
    print(answer("Do you ship to Antarctica?"))   # not in the sources: expect "I don't know"
