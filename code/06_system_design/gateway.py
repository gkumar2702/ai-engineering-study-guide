"""A mini LLM gateway: per-tenant rate limits (token bucket), a token budget check, an exact
cache, a router that sends hard prompts to a strong model and easy ones to a cheap model,
retries with exponential backoff and jitter, a circuit breaker per provider, and a fallback
chain across providers. Ends with a simulated two-minute run that includes a 30-second outage.

Providers are fakes with seeded latencies and errors, and time is simulated (each request
carries its own clock), so the run is reproducible and takes about a second.
Run: python gateway.py
Needs: pip install numpy
"""
import hashlib
import math
import random
import re
from collections import Counter, defaultdict

import numpy as np

PRICE = {"sonnet": (2.00, 10.00), "haiku": (0.10, 0.50)}       # USD per million input, output tokens


class TokenBucket:
    """Holds up to `capacity` tokens and refills at `rate` per second. A request takes one token."""
    def __init__(self, rate: float, capacity: float):
        self.rate, self.capacity = rate, capacity
        self.tokens, self.last = capacity, 0.0

    def try_acquire(self, now: float, n: float = 1.0) -> bool:
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False


class CircuitBreaker:
    """closed: calls pass. After `threshold` failures in a row: open, calls are skipped.
    After `cooldown_s`: half-open, one trial call; success closes it, failure opens it again."""
    def __init__(self, threshold: int = 5, cooldown_s: float = 10.0):
        self.threshold, self.cooldown = threshold, cooldown_s
        self.failures, self.opened_at, self.state = 0, 0.0, "closed"
        self.trial_in_flight = False
        self.events: list[tuple[float, str]] = []

    def _set(self, state: str, now: float) -> None:
        if state != self.state:
            self.state = state
            self.events.append((round(now, 1), state))

    def allow(self, now: float) -> bool:
        if self.state == "open" and now - self.opened_at >= self.cooldown:
            self._set("half_open", now)
        if self.state == "half_open":
            if self.trial_in_flight:
                return False                      # only one trial call at a time
            self.trial_in_flight = True
        return self.state != "open"

    def record(self, ok: bool, now: float) -> None:
        self.trial_in_flight = False
        if ok:
            self.failures = 0
            self._set("closed", now)
            return
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.threshold:
            self.opened_at = now
            self._set("open", now)


class ProviderError(Exception):
    def __init__(self, status: int, latency: float, retry_after: float | None = None):
        super().__init__(status)
        self.status, self.latency, self.retry_after = status, latency, retry_after

    @property
    def retryable(self) -> bool:
        return self.status in (408, 409, 429) or self.status >= 500


class FakeProvider:
    def __init__(self, name: str, median_latency_s: float, error_rate: float, rng: random.Random,
                 outages: tuple = ()):
        self.name, self.median, self.error_rate, self.rng, self.outages = name, median_latency_s, error_rate, rng, outages

    def call(self, prompt: str, now: float):
        if any(start <= now < end for start, end in self.outages):
            raise ProviderError(529, latency=0.3)                      # overloaded_error
        if self.rng.random() < self.error_rate:
            status = self.rng.choice([429, 500, 529])
            raise ProviderError(status, latency=0.2, retry_after=1.0 if status == 429 else None)
        latency = self.median * math.exp(self.rng.gauss(0, 0.3))
        return f"[{self.name}] answer", latency, len(prompt) // 4 + 500, 250


def backoff_s(attempt: int, rng: random.Random, retry_after: float | None, base: float = 0.5,
              cap: float = 8.0) -> float:
    """Full jitter: a random wait between 0 and base * 2^attempt, capped; never less than retry-after."""
    delay = rng.uniform(0, min(cap, base * 2 ** attempt))
    return max(delay, retry_after or 0.0)


class Gateway:
    def __init__(self, providers, chains, tenant_limits, rng, max_input_tokens=8000, max_retries=2,
                 deadline_s=20.0):
        self.providers, self.chains, self.rng = providers, chains, rng
        self.breakers = {name: CircuitBreaker() for name in providers}
        self.buckets = {t: TokenBucket(rate, burst) for t, (rate, burst) in tenant_limits.items()}
        self.max_input_tokens, self.max_retries, self.deadline_s = max_input_tokens, max_retries, deadline_s
        self.cache: dict[str, str] = {}
        self.stats, self.served_by = Counter(), Counter()
        self.latency: list[tuple[float, float]] = []                   # (arrival time, seconds)
        self.cost = defaultdict(float)

    @staticmethod
    def route(prompt: str) -> str:
        hard = len(prompt) > 300 or re.search(r"\b(why|compare|dispute|contract|explain)\b", prompt.lower())
        return "strong" if hard else "cheap"

    def handle(self, tenant: str, prompt: str, now: float) -> str:
        if len(prompt) // 4 > self.max_input_tokens:                  # rough estimate: 4 characters per token
            return self._count("rejected: over token budget")
        if not self.buckets[tenant].try_acquire(now):
            return self._count("rejected: tenant rate limit (429)")
        route = self.route(prompt)
        key = hashlib.sha256(f"{tenant}|{route}|{' '.join(prompt.lower().split())}".encode()).hexdigest()
        if key in self.cache:
            self.latency.append((now, 0.005))
            return self._count("served from cache")
        elapsed = 0.0
        for i, name in enumerate(self.chains[route]):
            if elapsed > self.deadline_s:                         # checked before taking a breaker's trial slot
                return self._count("failed: deadline exceeded")
            if not self.breakers[name].allow(now + elapsed):
                self.stats["skipped provider: breaker open"] += 1
                continue
            for attempt in range(self.max_retries + 1):
                try:
                    text, lat, tin, tout = self.providers[name].call(prompt, now + elapsed)
                except ProviderError as e:
                    elapsed += e.latency
                    self.breakers[name].record(False, now + elapsed)
                    self.stats[f"provider error {e.status}"] += 1
                    if not e.retryable or attempt == self.max_retries or not self.breakers[name].allow(now + elapsed):
                        break                                         # give up on this provider
                    self.stats["retries"] += 1
                    elapsed += backoff_s(attempt, self.rng, e.retry_after)
                    if elapsed > self.deadline_s:
                        break                                         # out of time: the next loop step reports it
                    continue
                elapsed += lat
                self.breakers[name].record(True, now + elapsed)
                p_in, p_out = PRICE[name.split("/")[0]]
                self.cost[tenant] += (tin * p_in + tout * p_out) / 1e6
                self.cache[key] = text
                self.served_by[name] += 1
                self.latency.append((now, elapsed))
                return self._count("served by fallback provider" if i else "served by first-choice provider")
        if elapsed > self.deadline_s:
            return self._count("failed: deadline exceeded")
        return self._count("failed: no provider available")

    def _count(self, outcome: str) -> str:
        self.stats[outcome] += 1
        return outcome


EASY = ["where is my order", "how do I reset my password", "what are your opening hours",
        "how long do refunds take", "do you ship to Canada", "how do I change my email",
        "can I cancel my order", "what does error E1042 mean"]
HARD = ["compare the premium and basic plans for a team of 40",
        "explain why my refund was declined and what I can do",
        "I want to dispute a charge from last month on my contract",
        "why was I charged twice for one order"]


def simulate(seed: int = 5, duration_s: float = 120.0):
    rng = random.Random(seed)
    providers = {
        "sonnet/api": FakeProvider("sonnet/api", 1.2, 0.02, rng, outages=((40, 70),)),
        "sonnet/bedrock": FakeProvider("sonnet/bedrock", 1.4, 0.02, rng),
        "haiku/api": FakeProvider("haiku/api", 0.4, 0.02, rng),
        "haiku/bedrock": FakeProvider("haiku/bedrock", 0.5, 0.02, rng),
    }
    chains = {"strong": ["sonnet/api", "sonnet/bedrock", "haiku/api"],
              "cheap": ["haiku/api", "haiku/bedrock"]}
    limits = {"acme": (4.0, 8), "globex": (2.0, 4), "initech": (0.5, 2)}      # requests/s, burst
    traffic = {"acme": 3.0, "globex": 1.5, "initech": 1.5}                    # arrival rate, requests/s
    gw = Gateway(providers, chains, limits, rng)
    arrivals = []
    for tenant, rate in traffic.items():
        t = 0.0
        while (t := t + rng.expovariate(rate)) < duration_s:
            r = rng.random()
            prompt = rng.choice(HARD) if r < 0.25 else ("x " * 20_000 if r > 0.995 else rng.choice(EASY))
            if rng.random() < 0.7:                    # most requests mention a specific order
                prompt += f" (order A{rng.randint(1000, 9999)})"
            arrivals.append((t, tenant, prompt))
    for t, tenant, prompt in sorted(arrivals):
        gw.handle(tenant, prompt, t)
    return gw, len(arrivals)


if __name__ == "__main__":
    gw, n = simulate()
    print(f"{n} requests from 3 tenants over 120 s; sonnet/api returns 529 from t=40 s to t=70 s")
    print("Outcomes:")
    for outcome, count in sorted(gw.stats.items(), key=lambda kv: -kv[1]):
        print(f"  {outcome:<36} {count}")
    print("Served by:", dict(gw.served_by))
    print("Circuit breaker on sonnet/api:", gw.breakers["sonnet/api"].events)
    lat = np.array([s for _, s in gw.latency])
    during = np.array([s for t, s in gw.latency if 40 <= t < 70])
    print(f"Latency of answered requests: p50 {np.percentile(lat, 50):.2f} s, p95 {np.percentile(lat, 95):.2f} s; "
          f"during the outage p95 {np.percentile(during, 95):.2f} s")
    print("Cost by tenant:", {t: round(c, 4) for t, c in gw.cost.items()})
