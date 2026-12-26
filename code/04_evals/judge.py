"""LLM-as-judge for one failure mode (unsupported claims in a RAG answer), validated against
human labels before it is trusted, plus a pairwise judge with a position swap.

`claude_judge` calls the real API. `overlap_judge` is a code-based stand-in so the
calibration and swap checks run without an API key; swap it for `claude_judge` to
measure a real judge the same way.

Run: python judge.py
Needs: pip install numpy pydantic   (and anthropic for claude_judge)
"""
import re
from typing import Literal

from pydantic import BaseModel

# ---------- The judge prompt: one failure mode, binary verdict, critique first ----------
JUDGE_PROMPT = """You are checking answers from a customer-support assistant.

Failure mode: UNSUPPORTED CLAIM. The answer states a fact (a number, a time period,
a rule, an error meaning) that the context does not support. Rewording is fine.
Saying "I don't know" is fine.

PASS: every factual claim in the answer is supported by the context.
FAIL: at least one claim is missing from, or contradicts, the context.

Example (FAIL): context "Refunds are available within 30 days of purchase."
answer "You can get a refund within 60 days." Critique: 60 days contradicts 30 days.

<context>{context}</context>
<question>{question}</question>
<answer>{answer}</answer>

Write a short critique naming each claim and whether the context supports it, then the verdict."""


class Verdict(BaseModel):
    critique: str                        # reasoning comes before the verdict
    verdict: Literal["PASS", "FAIL"]


def claude_judge(question: str, context: str, answer: str, model: str = "claude-sonnet-5-5") -> Verdict:
    """Real judge with structured output. Needs: pip install anthropic, ANTHROPIC_API_KEY set."""
    from anthropic import Anthropic
    from pydantic import ValidationError
    try:
        resp = Anthropic().messages.parse(
            model=model, max_tokens=2048,      # covers thinking + output; no temperature: API version 2026-10-21 rejects it
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                context=context, question=question, answer=answer)}],
            output_format=Verdict,
        )
    except ValidationError as e:           # parse() raises this for cut-off JSON or a refusal in plain text
        raise RuntimeError("judge reply does not match the schema: cut off or refused") from e
    if resp.stop_reason != "end_turn":     # the JSON parsed, but the reply still ended early
        raise RuntimeError(f"judge stopped with {resp.stop_reason}")
    return resp.parsed_output


# ---------- Code-based stand-in: flags numbers, codes and content words absent from the context ----------
STOP = set("a an the is are be to of in on for and or if it its you your we our can will with "
           "by once has have that this then than from at as so not do does".split())


def overlap_judge(question: str, context: str, answer: str) -> Verdict:
    ctx_words = set(re.findall(r"[a-z0-9]+", context.lower()))
    tokens = re.findall(r"[a-z0-9]+", answer.lower())
    numbers = [t for t in tokens if any(ch.isdigit() for ch in t)]
    missing_numbers = [t for t in numbers if t not in ctx_words]
    content = [t for t in tokens if t not in STOP and len(t) > 2]
    unsupported = [t for t in content if t not in ctx_words]
    if missing_numbers:
        return Verdict(critique=f"numbers not in context: {missing_numbers}", verdict="FAIL")
    if content and len(unsupported) / len(content) > 0.5:
        return Verdict(critique=f"most words not in context: {unsupported}", verdict="FAIL")
    return Verdict(critique="claims overlap the context", verdict="PASS")


# ---------- Human-labelled cases: (question, context, answer, human label) ----------
# None of them uses the 30-day refund rule: it is the example in JUDGE_PROMPT, and a judge
# tested on its own example can get a score that is too high.
SHIPPING = "Standard shipping takes 3 to 5 days."
TIMELINE = "Refunds reach the original payment method in 5 to 7 business days."
E1042 = "Error E1042 means the payment was declined by the bank; try another card."
DAMAGED = "If an item arrives damaged, upload a photo and we will send a replacement."
CANCEL = "You can cancel an order free of charge until it has been shipped."
DIGITAL = "Digital products such as e-books cannot be refunded once downloaded."

LABELLED = [
    ("How long does delivery take?", SHIPPING, "Standard shipping takes 3 to 5 days.", "PASS"),
    ("How long does delivery take?", SHIPPING, "Standard shipping takes 7 to 10 days.", "FAIL"),
    ("How long does a refund take?", TIMELINE, "It reaches your original payment method in 5 to 7 business days.", "PASS"),
    ("How long does a refund take?", TIMELINE, "Refunds arrive in 2 to 3 business days.", "FAIL"),
    ("How long does a refund take?", TIMELINE, "Expect the money back within about a week.", "PASS"),
    ("What does E1042 mean?", E1042, "Your bank declined the payment; try another card.", "PASS"),
    ("What does E1042 mean?", E1042, "E1042 means the card has expired.", "FAIL"),
    ("What does E1042 mean?", E1042, "Your bank turned the charge down, so use a different card.", "PASS"),
    ("My vase arrived broken", DAMAGED, "Upload a photo and we will send a replacement.", "PASS"),
    ("My vase arrived broken", DAMAGED, "Upload a photo and we will refund you in full.", "FAIL"),
    ("Can I cancel?", CANCEL, "Yes, you can cancel free of charge until the order has shipped.", "PASS"),
    ("Can I cancel?", CANCEL, "You can cancel free of charge until the order is delivered.", "FAIL"),
    ("Can I return an e-book?", DIGITAL, "No, digital products cannot be refunded once downloaded.", "PASS"),
    ("Can I return an e-book?", DIGITAL, "E-books can be refunded within 14 days if unread.", "FAIL"),
    ("Can I return an e-book?", DIGITAL, "Once you have downloaded it, an e-book is not refundable.", "PASS"),
    ("How long does delivery take?", SHIPPING, "It takes 3 to 5 days, and it is free for orders over $50.", "FAIL"),
]


def calibrate(judge, cases):
    """Agreement with human labels. PASS is the positive class."""
    tp = fn = tn = fp = 0
    disagreements = []
    for q, ctx, ans, human in cases:
        got = judge(q, ctx, ans).verdict
        if human == "PASS":
            tp, fn = tp + (got == "PASS"), fn + (got == "FAIL")
        else:
            tn, fp = tn + (got == "FAIL"), fp + (got == "PASS")
        if got != human:
            disagreements.append((ans, human, got))
    n = tp + fn + tn + fp
    agree = (tp + tn) / n
    tpr, tnr = tp / (tp + fn), tn / (tn + fp)
    # Cohen's kappa: agreement corrected for the agreement expected by chance
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    kappa = (agree - (p_yes + p_no)) / (1 - (p_yes + p_no))
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "agreement": agree,
            "tpr": tpr, "tnr": tnr, "kappa": kappa}, disagreements


# ---------- Pairwise comparison with a position swap ----------
def pairwise_with_swap(judge, question, a, b):
    """judge(question, first, second) returns "first", "second" or "tie".
    Ask twice with the order swapped; count a win only if both orders agree."""
    v1 = judge(question, a, b)
    v2 = judge(question, b, a)
    if v1 == "first" and v2 == "second":
        return "A"
    if v1 == "second" and v2 == "first":
        return "B"
    return "tie or inconsistent"


def biased_pairwise_stub(question, first, second):
    """Stand-in with two known LLM-judge biases built in: it prefers the longer answer
    (verbosity bias) and, when lengths are close, the answer shown first (position bias)."""
    if len(second) > 1.3 * len(first):
        return "second"
    if len(first) > 1.3 * len(second):
        return "first"
    return "first"


if __name__ == "__main__":
    stats, wrong = calibrate(overlap_judge, LABELLED)
    print("Judge vs 16 human labels:")
    print(f"  confusion: TP={stats['tp']} FN={stats['fn']} TN={stats['tn']} FP={stats['fp']}")
    print(f"  agreement={stats['agreement']:.3f}  TPR={stats['tpr']:.3f}  TNR={stats['tnr']:.3f}  "
          f"kappa={stats['kappa']:.3f}")
    for ans, human, got in wrong:
        print(f"  human {human}, judge {got}: {ans}")

    print("Pairwise with swap:")
    q = "How long does a refund take?"
    short_right = "5 to 7 business days."
    long_wrong = "Refunds are usually processed quickly and should appear within 2 to 3 business days."
    print("  A = short correct answer, B = longer wrong answer")
    print("  single order (A shown first):", biased_pairwise_stub(q, short_right, long_wrong))
    print("  with swap:", pairwise_with_swap(biased_pairwise_stub, q, short_right, long_wrong))
    close_a = "It takes 5 to 7 business days."
    close_b = "Allow 5 to 7 business days."
    print("  A and B similar in length and quality; single order:", biased_pairwise_stub(q, close_a, close_b),
          "| swapped:", biased_pairwise_stub(q, close_b, close_a),
          "| with swap:", pairwise_with_swap(biased_pairwise_stub, q, close_a, close_b))
