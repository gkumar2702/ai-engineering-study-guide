"""Does a DSPy optimizer help a real, small model? Qwen2.5-1.5B-Instruct runs on this computer.

Task: customer message -> intent (refund, track, cancel, other) and order number. A prediction counts only if both
are right. 24 examples for the optimizer, 60 other messages for the test. All messages are invented.
"""
import collections
import random
import time
from typing import Literal

import dspy

R, T, C, O = "refund", "track", "cancel", "other"
TRAIN = [
    ("My shoes arrived with a hole in them. Order A2210.", R, "A2210"), ("B1187 is too small, how do I send it back?", R, "B1187"),
    ("I paid twice for C4402, please fix that", R, "C4402"), ("The jacket is not the color from the photo. A7031", R, "A7031"),
    ("Can I get my money back?", R, "none"), ("Half of the package D5518 was empty", R, "D5518"),
    ("Is A3345 already on the way?", T, "A3345"), ("The app says delivered, but there is nothing at my door. B9020", T, "B9020"),
    ("When will C1276 be here?", T, "C1276"), ("D8841 should have come on Monday", T, "D8841"),
    ("I haven't heard anything about my package for a week", T, "none"), ("Which day does the courier bring A6604?", T, "A6604"),
    ("I ordered the wrong size, stop B3071 before you ship it", C, "B3071"), ("Please don't send C9913, I found it cheaper", C, "C9913"),
    ("I changed my mind about D2050, it's not shipped yet", C, "D2050"), ("I clicked by mistake, I don't want the order", C, "none"),
    ("A1450 was ordered by my son, please stop it", C, "A1450"), ("Take B7762 out of the system before it goes out", C, "B7762"),
    ("Do you have these boots in size 45?", O, "none"), ("How do I change my password?", O, "none"),
    ("I need the invoice for C3308 for my taxes", O, "C3308"), ("Please change the address of D6619 to Park Street 12", O, "D6619"),
    ("Do you ship to Norway?", O, "none"), ("Can A5127 be wrapped as a gift?", O, "A5127"),
]
TEST = [
    ("The zipper of the bag from A1001 broke on the first day", R, "A1001"), ("I want my money back for B2002", R, "B2002"),
    ("You charged me 98 dollars for C3003, but it costs 49", R, "C3003"), ("D4004 came in the wrong color", R, "D4004"),
    ("The mug in A1015 arrived in pieces", R, "A1015"), ("I'd like to return B2016", R, "B2016"),
    ("These headphones don't work. What now?", R, "none"), ("C3017 has a stain on it, I can't wear this", R, "C3017"),
    ("I sent D4018 back two weeks ago, where is my money?", R, "D4018"), ("Refund please, A1019", R, "A1019"),
    ("You sent me two left shoes in B2020", R, "B2020"), ("The lamp from C3021 flickers, I don't want to keep it", R, "C3021"),
    ("How do I send something back?", R, "none"), ("D4022 smells of smoke. I want to give it back", R, "D4022"),
    ("One of the three shirts in A1023 is missing", R, "A1023"),
    ("Where is A1005?", T, "A1005"), ("B2006 still isn't here", T, "B2006"), ("Has C3007 left your warehouse?", T, "C3007"),
    ("My neighbor got their package today, but D4008 didn't come", T, "D4008"), ("Will A1024 arrive before Friday?", T, "A1024"),
    ("The tracking page for B2025 shows an error", T, "B2025"), ("What's the status of C3026?", T, "C3026"),
    ("I'm waiting for my order since last Tuesday", T, "none"), ("The driver says he delivered D4027, but I was home all day", T, "D4027"),
    ("Is A1028 stuck in customs?", T, "A1028"), ("How long does B2029 still take?", T, "B2029"),
    ("C3030 was promised for yesterday", T, "C3030"), ("Can you tell me where my parcel is?", T, "none"),
    ("Did you already send D4031?", T, "D4031"), ("The link to follow A1032 doesn't open", T, "A1032"),
    ("Cancel C3009 now", C, "C3009"), ("I don't need D4010 anymore, please don't ship it", C, "D4010"),
    ("Stop A1033, I ordered it twice", C, "A1033"), ("I bought B2034 by accident ten minutes ago", C, "B2034"),
    ("Is it too late to call off C3035?", C, "C3035"), ("I no longer want the desk, it hasn't been sent yet", C, "none"),
    ("Please delete order D4036", C, "D4036"), ("My plans changed. A1037 is not needed", C, "A1037"),
    ("Hold on, don't send B2038! I picked the wrong model", C, "B2038"), ("Can I still withdraw C3039? It says processing", C, "C3039"),
    ("I want to undo the order I just made", C, "none"), ("D4040: please don't pack it, I don't want it", C, "D4040"),
    ("My daughter ordered A1041 without asking me. Stop it please", C, "A1041"), ("Kill order B2042 before it ships", C, "B2042"),
    ("We found another gift, so C3043 can be dropped", C, "C3043"),
    ("Do you sell gift cards?", O, "none"), ("What are your opening hours?", O, "none"), ("I can't log in to my account", O, "none"),
    ("Can I get a receipt for A1044?", O, "A1044"), ("Is this jacket waterproof?", O, "none"),
    ("Please send B2045 to my office and not to my home", O, "B2045"), ("Do you have a store in Berlin?", O, "none"),
    ("Can you put a card with my name into C3046?", O, "C3046"), ("Which size should I take if I'm 180 tall?", O, "none"),
    ("Is there a discount for students?", O, "none"), ("How do I wash the sweater from D4047?", O, "D4047"),
    ("Do you accept PayPal?", O, "none"), ("I'd like to work for you", O, "none"),
    ("Can I add socks to A1048?", O, "A1048"), ("Your website is very slow today", O, "none"),
]
assert len(TRAIN) == 24 and len(TEST) == 60 and collections.Counter(x[1] for x in TEST) == {R: 15, T: 15, C: 15, O: 15}


class Route(dspy.Signature):
    """Classify a customer message for a support system."""
    message: str = dspy.InputField()
    intent: Literal["refund", "track", "cancel", "other"] = dspy.OutputField()
    order_id: str = dspy.OutputField(desc="order id like A1001, or 'none'")


class Local:
    """A model on this computer as an engine for DSPy 3.5. It always takes the most probable token."""

    def __init__(self, name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.torch, self.tok = name, torch, AutoTokenizer.from_pretrained(name)
        self.net = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("mps").eval()
        self.seen, self.calls, self.prompt_tokens = {}, 0, []

    def complete(self, request):
        from dspy.lm15 import Message, Response, TextPart, Usage
        text_of = lambda parts: parts if isinstance(parts, str) else "".join(p.text for p in parts if isinstance(p, TextPart))
        messages = [{"role": "system", "content": text_of(request.system)}] if request.system else []
        messages += [{"role": m.role, "content": text_of(m.parts)} for m in request.messages]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to("mps")
        n = ids["input_ids"].shape[1]
        if text not in self.seen:
            with self.torch.no_grad():
                out = self.net.generate(**ids, max_new_tokens=60, do_sample=False, temperature=None, top_p=None, top_k=None)
            self.seen[text] = self.tok.decode(out[0][n:], skip_special_tokens=True)
            self.calls += 1
        self.prompt_tokens.append(n)
        return Response(id=None, model=self.name, message=Message.assistant([TextPart(self.seen[text])]),
                        finish_reason="stop", usage=Usage(input_tokens=n, output_tokens=0, total_tokens=n))


def examples(rows):
    return [dspy.Example(message=m, intent=i, order_id=o).with_inputs("message") for m, i, o in rows]


def exact(example, pred, trace=None) -> bool:
    return pred.intent == example.intent and pred.order_id == example.order_id


def score(program, rows, lm) -> dict:
    lm.prompt_tokens, right, intent, broken, answers = [], 0, 0, 0, []
    for ex in rows:
        try:
            p = program(message=ex.message)
            ok, i, o = exact(ex, p), p.intent, p.order_id
        except Exception as e:                         # an answer that doesn't fit the format
            ok, i, o, broken = False, type(e).__name__, "", broken + 1
        right, intent = right + ok, intent + (i == ex.intent)
        answers.append([ex.message, ex.intent, ex.order_id, str(i), str(o)])
    return {"right": right, "intent_right": intent, "of": len(rows), "broken": broken,
            "prompt_tokens": round(sum(lm.prompt_tokens) / len(lm.prompt_tokens)), "answers": answers}


def main(limit: int | None = None) -> dict:
    lm = Local()
    dspy.configure(lm=dspy.BaseLM(lm.name, cache=False, engine=lm))
    train, test, result = examples(TRAIN), examples(TEST)[:limit], {}
    base = dspy.Predict(Route)
    start = time.time()
    result["no examples"] = score(base, test, lm)
    result["s_per_call"] = round((time.time() - start) / len(test), 2)
    if limit:
        return result
    # four examples chosen by chance, twice
    for seed in (1, 2):
        program = dspy.Predict(Route)
        program.demos = random.Random(seed).sample(train, 4)
        result[f"4 random examples, seed {seed}"] = score(program, test, lm)
    # the optimizer: tries several sets of examples, and keeps the one with the best score on the 24 messages
    before = lm.calls
    opt = dspy.BootstrapFewShotWithRandomSearch(metric=exact, max_bootstrapped_demos=4, max_labeled_demos=4,
                                                num_candidate_programs=2, num_threads=1)
    best = opt.compile(base, trainset=train)
    result["optimizer_calls"] = lm.calls - before
    result["candidates"] = [round(float(c["score"]), 1) for c in best.candidate_programs]
    result["optimized"] = score(best, test, lm)
    result["demos"] = [dict(d) for d in best.demos]
    result["minutes"] = round((time.time() - start) / 60, 1)
    return result


if __name__ == "__main__":
    print(main(6))
