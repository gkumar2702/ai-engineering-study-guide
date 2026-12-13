"""Unit tests for the gateway parts. Run: pytest -q test_gateway.py"""
import random

import pytest

from gateway import CircuitBreaker, FakeProvider, Gateway, ProviderError, TokenBucket, backoff_s


def test_token_bucket_allows_burst_then_refills():
    b = TokenBucket(rate=1.0, capacity=3)
    assert [b.try_acquire(0.0) for _ in range(4)] == [True, True, True, False]   # burst of 3
    assert b.try_acquire(0.5) is False                                           # half a token so far
    assert b.try_acquire(1.0) is True                                            # one token refilled


def test_circuit_breaker_opens_half_opens_and_closes():
    cb = CircuitBreaker(threshold=3, cooldown_s=10)
    for t in (1, 2, 3):
        cb.record(False, t)
    assert cb.state == "open" and not cb.allow(5)
    assert cb.allow(13) and cb.state == "half_open"          # cooldown over: one trial call
    assert not cb.allow(13.1)                                # a second caller waits for the trial
    cb.record(False, 13.5)
    assert cb.state == "open"                                # trial failed: open again
    assert cb.allow(24)
    cb.record(True, 24.5)
    assert cb.state == "closed"


def test_backoff_respects_cap_and_retry_after():
    rng = random.Random(0)
    assert all(0 <= backoff_s(a, rng, None) <= min(8, 0.5 * 2 ** a) for a in range(10) for _ in range(50))
    assert backoff_s(0, rng, retry_after=3.0) >= 3.0


def test_retryable_statuses():
    assert ProviderError(429, 0.1).retryable and ProviderError(529, 0.1).retryable
    assert not ProviderError(400, 0.1).retryable


class AlwaysFails(FakeProvider):
    def __init__(self, name, status):
        super().__init__(name, 1.0, 0.0, random.Random(0))
        self.status, self.calls = status, 0

    def call(self, prompt, now):
        self.calls += 1
        raise ProviderError(self.status, latency=0.1)


def make_gateway(primary):
    rng = random.Random(1)
    providers = {"sonnet/api": primary, "sonnet/bedrock": FakeProvider("sonnet/bedrock", 1.0, 0.0, rng)}
    return Gateway(providers, {"strong": ["sonnet/api", "sonnet/bedrock"], "cheap": ["sonnet/api"]},
                   {"t1": (100.0, 100), "t2": (100.0, 100)}, rng)


def test_falls_back_after_retries_on_overload():
    primary = AlwaysFails("sonnet/api", 529)
    gw = make_gateway(primary)
    assert gw.handle("t1", "explain my bill", now=0.0) == "served by fallback provider"
    assert primary.calls == 3                                 # first try + 2 retries


def test_does_not_retry_bad_request():
    primary = AlwaysFails("sonnet/api", 400)
    gw = make_gateway(primary)
    gw.handle("t1", "explain my bill", now=0.0)
    assert primary.calls == 1


def test_cache_is_scoped_per_tenant():
    gw = make_gateway(FakeProvider("sonnet/api", 1.0, 0.0, random.Random(2)))
    assert gw.handle("t1", "explain my bill", 0.0).startswith("served by")
    assert gw.handle("t1", "Explain  my bill", 1.0) == "served from cache"   # normalized
    assert gw.handle("t2", "explain my bill", 2.0) != "served from cache"    # other tenant


@pytest.mark.parametrize("prompt,route", [("where is my order", "cheap"),
                                          ("compare the two plans", "strong"),
                                          ("a" * 400, "strong")])
def test_router(prompt, route):
    assert Gateway.route(prompt) == route
