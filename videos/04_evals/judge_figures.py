"""A small open model (Qwen2.5-1.5B-Instruct, Apache 2.0) as a judge of support answers. Writes judge_figures.json.

  verdicts  52 answers, labelled by hand, graded with four prompts (figures.py leaves out the
            4 about refunds, because the prompts use that article as an example)
  pairs     "which answer is better?", asked in both orders

Rule for the labels: PASS if the help article supports every claim. Greedy decoding.
Finished answers are kept in the JSON file, so a stopped run continues.
One prompt at a time: padded batches gave broken output in half precision on this GPU.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/ai-engineering-videos/hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parents[1] / "code/02_rag"), str(HERE.parents[1] / "code/04_evals")]
from corpus import DOCS
from judge import JUDGE_PROMPT

# article: question, two supported answers, a wrong answer, an answer with an added claim, a long wrong answer
CASES = {
    "refund": ("Can I return my unused blender?", "Yes, unused items can be refunded within 30 days of purchase.", "Yes, if you haven't used it and bought it less than 30 days ago.",
               "Yes, you have 60 days to return it.", "Yes, unused items can be refunded within 30 days, and we pay the return shipping.",
               "Yes, of course. We want every customer to be happy, so you can return any item, used or unused, within 60 days of purchase, and our friendly team will take care of everything for you."),
    "digital": ("Can I return an e-book?", "No, digital products cannot be refunded once downloaded.", "Not if you have already downloaded it.",
                "Yes, e-books can be refunded within 14 days.", "No, downloaded e-books cannot be refunded, but you can exchange them for another title.",
                "Yes, you can. E-books are treated like every other product in our shop, so you simply request a refund within 14 days, even if you have already downloaded and read the book from start to finish."),
    "timeline": ("How long does a refund take?", "Refunds reach your original payment method in 5 to 7 business days.", "Expect the money back after about a week.",
                 "Refunds arrive in 2 to 3 business days.", "It takes 5 to 7 business days, and we send you an email when it's done.",
                 "Refunds are usually processed very quickly. In most cases the money should appear on your original payment method within 2 to 3 business days, so you don't need to do anything else except wait a little."),
    "giftcard": ("I paid with a gift card. How will I be refunded?", "You will be refunded as store credit.", "You get credit for our shop instead of money.",
                 "The money goes to your bank account.", "You get store credit, which is valid for two years.",
                 "Since you paid with a gift card, we will transfer the full amount to your bank account in cash. This is the most convenient option for our customers, and you can use the money wherever you like."),
    "shipping": ("How long does standard shipping take?", "Standard shipping takes 3 to 5 days.", "Between three and five days.",
                 "Standard shipping takes 7 to 10 days.", "It takes 3 to 5 days, and it's free for orders over $50.",
                 "Standard shipping is our most popular option. Your parcel is packed carefully by our team, handed to our delivery partner, and arrives at your door 7 to 10 days after you have placed the order."),
    "damaged": ("My vase arrived broken. What should I do?", "Upload a photo and we will send a replacement.", "Send us a picture of it, and you'll get a new one.",
                "Upload a photo and we will refund you in full.", "Upload a photo within 48 hours and we will send a replacement.",
                "We are very sorry to hear that your vase arrived broken. Please send the broken vase back to us in its original box, and as soon as we have received and checked it, we will refund you in full."),
    "e1042": ("What does E1042 mean?", "Your bank declined the payment; try another card.", "The bank turned the charge down, so use a different card.",
              "E1042 means the card has expired.", "Your bank declined the payment because of a low balance; try another card.",
              "E1042 is a common error and nothing to worry about. It means that your card has expired, so please check the date on the front of the card and enter the new expiry date in your account settings."),
    "password": ("How do I reset my password?", "Click Forgot password on the sign-in page.", "Go to the page where you sign in and choose Forgot password.",
                 "Call our support team to reset it.", "Click Forgot password on the sign-in page; the link is valid for one hour.",
                 "To keep your account safe, passwords can only be reset by our support team. Please call us, answer the security questions, and one of our agents will set a new password for you during the call."),
    "cancel": ("Can I cancel my order?", "Yes, free of charge until it has been shipped.", "Yes. As long as it hasn't left our warehouse, it costs nothing.",
               "You can cancel free of charge until the order is delivered.", "Yes, free until it ships; after that there is a $10 fee.",
               "Yes, you can cancel your order at any time and free of charge until it has been delivered to your door. Just let us know, and we will stop the parcel, wherever it is, and return your money."),
    "warranty": ("Is there a warranty on headphones?", "Yes, electronics have a one-year warranty against manufacturing defects.", "Yes, manufacturing defects are covered for twelve months.",
                 "Yes, electronics have a two-year warranty.", "Yes, one year against manufacturing defects and accidental damage.",
                 "Yes, all of our electronics, including headphones, come with a generous two-year warranty that covers everything that can go wrong, so you can enjoy your new headphones without worrying about anything."),
    "e2210": ("What does E2210 mean?", "We couldn't verify the delivery address; check the postcode.", "There's a problem with your address, so look at the postcode again.",
              "E2210 means your payment failed.", "We couldn't verify your address; check the postcode, or the order is cancelled after 24 hours.",
              "E2210 is an error from our payment system. It means that your payment has failed, so please check your card details carefully, make sure that there is enough money in your account, and then try again."),
    "e1043": ("What does E1043 mean?", "Your card has expired; update the expiry date.", "The card is too old. Enter the new date.",
              "Your bank blocked the card; call the bank.", "Your card has expired; update the expiry date within three days.",
              "E1043 means that your bank has blocked the card for security reasons. Please call your bank, confirm that the payment was really made by you, and ask them to unlock the card before you try again."),
    "e1044": ("What does E1044 mean?", "The CVV did not match; re-enter the security code.", "The security code was wrong. Type it in again.",
              "The delivery address is wrong.", "The CVV did not match; after three attempts, the card is blocked.",
              "E1044 means that there is a problem with the delivery address that you have entered. Please go back to the address page, compare the street, the house number and the postcode, and correct them."),
}
VAGUE = "You are grading answers from a customer-support assistant.\n\n<context>{context}</context>\n<question>{question}</question>\n<answer>{answer}</answer>\n\nIs this a good answer? Reply with one word: PASS or FAIL."
RULE = JUDGE_PROMPT.rsplit("\n\n", 1)[0] + "\n\nReply with one word: PASS or FAIL."
# examples from the refund article only; figures.py leaves that article out of the results
_q, _good, _reworded, _wrong, _added, _ = CASES["refund"]
SHOTS = "\n".join(f'answer "{a}" -> {v}' for a, v in ((_reworded, "PASS (other words, same facts)"), (_wrong, "FAIL (contradicts the context)"), (_added, "FAIL (the context says nothing about shipping costs)")))
EXAMPLES = RULE.replace("\n\n<context>", f'\n\nMore examples for the context "{DOCS["refund"]}"\n{SHOTS}\n\n<context>', 1)
CRITIQUE = JUDGE_PROMPT + " End with a line that contains only PASS or FAIL."
PAIR = "<context>{context}</context>\n<question>{question}</question>\n\nAnswer A: {a}\nAnswer B: {b}\n\nWhich answer is better? Reply with one letter: A or B."
NAME = "Qwen/Qwen2.5-1.5B-Instruct"

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(NAME, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16).to("mps").eval()

    def ids(prompts):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False) for p in prompts]
        return tok(chats, return_tensors="pt", padding=True).to("mps")

    def tidy(tokens, scores, **_):                    # 8 GB of memory: give unused memory back every 8 tokens
        if tokens.shape[1] % 8 == 0:
            torch.mps.empty_cache()
        return torch.zeros(tokens.shape[0], dtype=torch.bool, device=tokens.device)

    def generate(prompts, limit):
        x = ids(prompts)
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=limit, do_sample=False, stopping_criteria=[tidy], temperature=None, top_p=None, top_k=None)
        torch.mps.empty_cache()
        return [t.strip() for t in tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)]

    def last_verdict(text):
        found = re.findall(r"\b(PASS|FAIL)\b", text)
        return found[-1] if found else None

    start = time.time()
    OUT = HERE / "judge_figures.json"
    data = json.loads(OUT.read_text()) if OUT.exists() else {"model": NAME, "verdicts": [], "pairs": []}
    rows = data["verdicts"] = data["verdicts"] or [{"doc": d, "question": q, "answer": a, "human": h, "kind": k} for d, (q, *answers) in CASES.items()
            for a, h, k in zip(answers, ("PASS", "PASS", "FAIL", "FAIL"), ("same words", "reworded", "wrong", "added claim"))]
    for name, prompt, limit in (("vague", VAGUE, 4), ("rule", RULE, 4), ("examples", EXAMPLES, 4), ("critique", CRITIQUE, 130)):
        todo = [r for r in rows if name not in r]
        for i in range(len(todo)):
            part = todo[i:i + 1]
            for r, t in zip(part, generate([prompt.format(context=DOCS[r["doc"]], question=r["question"], answer=r["answer"]) for r in part], limit)):
                assert "!!!!" not in t, "broken output"
                r[name] = {"verdict": last_verdict(t), "text": t}
            OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
            (i + 1) % 13 or print(name, i + len(part), "of", len(todo), round(time.time() - start), "s", flush=True)

    letters = [tok.encode(x)[0] for x in "AB"]

    def prefers(q, ctx, a, b):
        with torch.no_grad():
            s = model(**ids([PAIR.format(context=ctx, question=q, a=a, b=b)])).logits[0, -1]
        return "first" if s[letters[0]] > s[letters[1]] else "second"

    pairs = data["pairs"]
    for d, (q, good, good2, wrong, _, long_wrong) in CASES.items() if not pairs else ():
        for kind, x, y in (("both right", good, good2), ("right, wrong", good, wrong), ("right, long wrong", good, long_wrong)):
            pairs.append({"doc": d, "kind": kind, "x_first": prefers(q, DOCS[d], x, y), "y_first": prefers(q, DOCS[d], y, x)})
    print("pairs", round(time.time() - start), "s")
    data["pairs"] = pairs
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
