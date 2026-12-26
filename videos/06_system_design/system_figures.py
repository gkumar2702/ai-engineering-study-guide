"""Experiments for the topic 6 video; results are saved in system_figures.json.

Run one or more parts: python system_figures.py [storm] [jitter] [slots] [breaker] [hedge] [tenants] [router]
All parts except router are simulations. router uses all-MiniLM-L6-v2 and questions that were written and labelled by hand.
"""
import heapq
import json
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "system_figures.json"
sys.path.insert(0, str(HERE.parents[1] / "code/06_system_design"))


# --- a server that stops for 10 seconds, and clients that try again ------------------------------------------
def storm_run(policy: str, seed: int, rate=80, capacity=100, outage=(20, 30), timeout=2.0, tries=3, end=180) -> list:
    """Share of the customers arriving in each second who get an answer. The server works through a waiting line in
    order, also on requests whose client has already given up. Policies: none, fixed, jitter, budget, breaker, and
    deadline (jitter, but the server drops requests that are too old)."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate * end)
    born = np.sort(rng.uniform(0, end, n))
    todo = [(t, i, 0) for i, t in enumerate(born)]                 # (time, customer, attempt)
    heapq.heapify(todo)
    line, done, gave_up = deque(), np.zeros(n, bool), []
    step, t, credit, tokens = 1 / capacity, 0.0, 0, 0.0
    fails, open_until, trial = 0, 0.0, False
    waiting = deque()                                              # attempts in order of their time-out
    answered = set()
    sent = np.zeros(end + 60)
    while t < end + 30:
        while todo and todo[0][0] <= t:
            at, i, k = heapq.heappop(todo)
            if policy == "breaker" and at < open_until:
                continue                                           # not sent: the customer sees a prepared message
            if policy == "breaker" and open_until and fails:       # after the pause: one trial at a time
                if trial:
                    continue
                trial = True
            line.append((at, i, k)); waiting.append((at + timeout, i, k)); sent[int(at)] += 1
            if k == 0:
                tokens = min(tokens + .1, 50)
        if line and not outage[0] <= t < outage[1]:
            while policy == "deadline" and len(line) > 1 and t - line[0][0] > timeout:
                line.popleft()                                     # too old: dropped without work
            at, i, k = line.popleft()
            if t - at <= timeout:
                done[i] = True; answered.add((i, k)); fails, trial, open_until = 0, False, 0.0
        while waiting and waiting[0][0] <= t:
            _, i, k = waiting.popleft()
            if (i, k) in answered:
                continue
            fails += 1
            if policy == "breaker" and (trial or fails >= 20):
                open_until, trial = t + 5, False
            if policy == "none" or k + 1 >= tries:
                continue
            if policy in ("budget", "breaker"):
                if tokens < 1:
                    continue
                tokens -= 1
            wait = .5 * 2 ** k if policy == "fixed" else rng.uniform(0, .5 * 2 ** k)
            heapq.heappush(todo, (t + wait, i, k + 1))
        t += step
    sec = born.astype(int)
    return [[float(done[sec == s].mean()) for s in range(end)], sent[:end].tolist()]


def storm() -> dict:
    out = {}
    with ProcessPoolExecutor(3) as ex:
        for p in ("none", "fixed", "jitter", "budget", "breaker", "deadline"):
            runs = list(ex.map(storm_run, [p] * 9, range(9)))
            ok = np.mean([r[0] for r in runs], 0)
            back = [next((s for s in range(30, 170) if min(r[0][s:s + 10]) > .9), None) for r in runs]
            out[p] = {"ok": [round(float(v), 3) for v in ok], "sent": np.mean([r[1] for r in runs], 0).round(1).tolist(), "recovered_at": back}
            print(p, "recovered at", back, "answered after 30 s", round(float(ok[30:].mean()), 3), "max sent/s", max(out[p]["sent"]))
    return out


def jitter() -> dict:
    """1,000 clients fail at the same moment and retry three times: how many requests arrive in each 100 ms?"""
    rng = np.random.default_rng(0)
    out = {}
    for name in ("fixed", "jitter"):
        t, times = np.zeros(1000), []
        for k in range(3):
            t = t + (np.full(1000, .5 * 2 ** k) if name == "fixed" else rng.uniform(0, .5 * 2 ** k, 1000))
            times.append(t.copy())
        out[name] = np.histogram(np.concatenate(times), bins=np.arange(0, 3.75, .1) - 1e-9)[0].tolist()
        print(name, "busiest 100 ms", max(out[name]))
    return out


# --- how many connections for 69.4 requests a second? ----------------------------------------------------------
def slots_run(args) -> list:
    slots, seed = args
    rng = np.random.default_rng(seed)
    rate, mean, sigma, n = 2_000_000 / 1440 * 3 / 60, .6 + 299 / 50, .4, 250_000        # about one hour
    arrive = np.cumsum(rng.exponential(1 / rate, n))
    serve = rng.lognormal(np.log(mean) - sigma ** 2 / 2, sigma, n)
    free = [0.0] * slots
    heapq.heapify(free)
    wait = np.empty(n)
    for i in range(n):
        start = max(arrive[i], heapq.heappop(free))
        wait[i] = start - arrive[i]
        heapq.heappush(free, start + serve[i])
    w = wait[20_000:]
    return [slots, float((w > 0).mean()), float(w.mean()), float(np.percentile(w, 95))]


def slots() -> list:
    sizes = [450, 460, 470, 480, 490, 500, 520, 550]
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(slots_run, [(s, k) for s in sizes for k in range(3)]))
    out = [[s, *[round(float(np.mean([r[c] for r in rows if r[0] == s])), 3) for c in (1, 2, 3)]] for s in sizes]
    for r in out:
        print("slots", r[0], "must wait", r[1], "mean wait", r[2], "p95 wait", r[3])
    return out


# --- the guide's gateway with other breaker pauses and other outages, many seeds ---------------------------------------------------
def breaker_run(args) -> list:
    import gateway
    cooldown, seed = args
    gateway.CircuitBreaker.__init__.__defaults__ = (5, cooldown)
    stop = 40 + np.random.default_rng(seed).uniform(15, 75)              # outages of 15 to 75 seconds
    real = gateway.FakeProvider
    gateway.FakeProvider = lambda *a, outages=(): real(*a, outages=((40, stop),) if outages else ())
    try:
        gw, n = gateway.simulate(seed, 170.0)
    finally:
        gateway.FakeProvider = real
    ev = gw.breakers["sonnet/api"].events
    closed = [t for t, s in ev if s == "closed" and t >= stop]
    failed = sum(1 for a, b in zip(ev, ev[1:]) if a[1] == "half_open" and b[1] == "open")
    return [cooldown, closed[0] - stop if closed else None, failed]


def breaker() -> dict:
    jobs = [(c, s) for c in (3.0, 10.0, 30.0) for s in range(200)]
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(breaker_run, jobs, chunksize=20))
    out = {}
    for c in (3.0, 10.0, 30.0):
        r = [x for x in rows if x[0] == c]
        late = [x[1] for x in r if x[1] is not None]
        out[str(int(c))] = {"late_mean": round(float(np.mean(late)), 2), "late_p95": round(float(np.percentile(late, 95)), 1),
                            "failed_trials": round(float(np.mean([x[2] for x in r])), 2), "n": len(late)}
        print(c, out[str(int(c))])
    return out


def hedge() -> dict:
    """Send a second request when the first takes longer than a limit. 4 in 100 requests are five times slower."""
    rng = np.random.default_rng(1)
    n = 400_000
    def draw():
        return rng.lognormal(np.log(.6), .25, n) * np.where(rng.random(n) < .04, 5, 1)
    a, b = draw(), draw()
    out = {"none": [round(float(np.percentile(a, q)), 2) for q in (50, 95, 99)] + [0]}
    for limit in (.8, 1.0, 1.2):
        t = np.where(a > limit, np.minimum(a, limit + b), a)
        out[str(limit)] = [round(float(np.percentile(t, q)), 2) for q in (50, 95, 99)] + [round(float((a > limit).mean()), 4)]
    print(out)
    return out


def tenants() -> dict:
    """Three customers share 100 requests a second. From second 20 to 50, one of them sends ten times as much."""
    out = {}
    for limited in (False, True):
        rng = np.random.default_rng(2)
        line, waits, refused, bucket = deque(), {"A": [], "B": [], "C": []}, 0, 40.0
        end, step = 100, .01
        per = {k: [[] for _ in range(end)] for k in waits}
        for k in range(end * 100 * 2):
            t = k * step
            if t < end:
                bucket = min(40.0, bucket + 40 * step)
                for who, r in (("A", 20), ("B", 20), ("C", 200 if 20 <= t < 50 else 20)):
                    for _ in range(rng.poisson(r * step)):
                        if limited and who == "C":
                            if bucket < 1:
                                refused += 1
                                continue
                            bucket -= 1
                        line.append((t, who))
            if line:
                at, who = line.popleft()
                if at < end:
                    per[who][int(at)].append(t - at)
        out["limited" if limited else "shared"] = {k: [round(float(np.mean(v)), 2) if v else 0 for v in per[k]] for k in per} | {"refused": refused}
        r = out["limited" if limited else "shared"]
        print("limited" if limited else "shared", "worst average wait of A", max(r["A"]), "refused", refused)
    return out


# --- router: the rules of the written guide on new questions -------------------------------------------------------
# easy: one fact or one action. hard: several conditions, a calculation, or a judgement.
EASY_SHORT = ["what is your phone number", "is my order on its way", "do you sell gift cards", "how do I log out",
              "which countries do you ship to", "can I pay by card", "where do I enter a voucher", "how do I delete my account",
              "are you open on Sunday", "is express delivery available"]
EASY_LONG = ["hello, I hope you are well, I ordered some shoes last week and I just wanted to ask where I can see my order",
             "sorry to bother you again, but could you please tell me what your opening hours are during the week",
             "my daughter gave me one of your gift cards for my birthday and I would like to know where to enter the code",
             "I am not very good with computers, so could you please explain how I can reset my password",
             "good morning, I moved to a new flat last month and I would like to change my delivery address please",
             "thank you for the quick delivery, everything was great, how can I download the invoice for my records",
             "I have been a customer for many years and I love your shop, do you also deliver to Portugal",
             "hi there, I was looking at the blue jacket on your website and wondered if you accept PayPal",
             "I just installed your app on my new phone, and now I would like to turn off the notifications",
             "we are planning a party in June and I wanted to ask if you offer gift wrapping for presents"]
HARD_SHORT = ["is a gift returnable without a receipt", "why was I charged twice", "does the warranty cover water damage",
              "refund to a closed account?", "which plan suits a team of 7", "can I return half of a set",
              "my refund is too low", "is this charge legal", "cancel, but keep my discount", "combine two vouchers and a refund"]
HARD_LONG = ["I returned two of the five items, used a 10 percent voucher and paid for shipping, how much money do I get back",
             "my parcel was delivered to a neighbour who says he never got it, and the refund period ends tomorrow, what are my options",
             "I bought a laptop on sale, it broke after 13 months, and the seller says only the battery is covered, is that right",
             "I upgraded in the middle of the month and downgraded a week later, please check whether the invoice is correct",
             "your agent promised me free shipping in the chat, but the invoice shows 12 euros, what can you do about it",
             "I need the order in two different countries on two different days with one invoice for my company",
             "compare the yearly plan with the monthly plan if I expect to stop using it in about seven months",
             "the item was damaged, I already threw away the box, and your policy asks for photos of it, what now",
             "please write a reply to my landlord that explains why the delivery damaged the door and who pays for it",
             "my account was blocked after a chargeback that my bank made by mistake, how do we solve this"]


def router() -> list:
    from sentence_transformers import SentenceTransformer
    import router_eval as guide
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    known = m.encode(guide.QUERIES, normalize_embeddings=True)
    rows = [(q, h, k) for qs, h, k in ((EASY_SHORT, 0, "easy, short"), (EASY_LONG, 0, "easy, long"), (HARD_SHORT, 1, "hard, short"), (HARD_LONG, 1, "hard, long")) for q in qs]
    sims = m.encode([r[0] for r in rows], normalize_embeddings=True) @ known.T
    share = guide.NEEDS_STRONG[np.argsort(-sims, axis=1)[:, :5]].mean(1)
    out = [{"q": q, "hard": h, "kind": k, "length": len(q) > 55, "words": bool(guide.keyword_rule(q)), "knn": round(float(s), 1)} for (q, h, k), s in zip(rows, share)]
    for how in ("length", "words", "knn"):
        big = [r[how] if how != "knn" else r["knn"] >= .6 for r in out]
        print(how, "hard sent to the small model", sum(r["hard"] and not b for r, b in zip(out, big)), "easy sent to the large one", sum(not r["hard"] and b for r, b in zip(out, big)),
              {k: sum(b for r, b in zip(out, big) if r["kind"] == k) for k in dict.fromkeys(r["kind"] for r in out)})
    old = guide.knn_scores()
    print("guide's own questions: length wrong", sum((len(q) > 55) != h for q, h in zip(guide.QUERIES, guide.NEEDS_STRONG)), "knn .6 wrong", int(((old >= .6) != guide.NEEDS_STRONG).sum()))
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["storm", "jitter", "slots", "breaker", "hedge", "tenants", "router"]
    for p in parts:
        r = globals()[p]()
        d = json.loads(OUT.read_text()) if OUT.exists() else {}      # read just before writing
        d[p] = r
        OUT.write_text(json.dumps(d))
