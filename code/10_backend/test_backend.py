"""Tests for the job queue, webhooks and load balancer: pytest -q test_backend.py"""
import json

from jobs import MAX_ATTEMPTS, LEASE_S, Queue, Receiver, sign, simulate
from load_balancing import simulate as balance


def test_a_job_is_claimed_by_one_worker_until_its_lease_expires():
    q = Queue()
    q.enqueue("k", {}, "only", now=0)
    assert q.claim(0) is not None
    assert q.claim(1) is None                       # leased to the first worker
    assert q.claim(LEASE_S + 1) is not None         # lease expired: picked up again


def test_duplicate_enqueue_with_the_same_key_is_ignored():
    q = Queue()
    for _ in range(3):
        q.enqueue("k", {}, "same", now=0)
    assert q.db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1


def test_job_is_dead_lettered_after_max_attempts():
    import random
    q, rng, now = Queue(), random.Random(0), 0.0
    q.enqueue("k", {}, "bad", now=0)
    for _ in range(MAX_ATTEMPTS):
        while (job := q.claim(now)) is None:
            now += 1
        q.fail(job[0], job[3], "boom", now, rng)
    assert q.stats()["dead"] == 1


def test_idempotent_effects_survive_worker_crashes():
    s = simulate(idempotent=True)
    assert s["effects"] == s["done"]
    assert simulate(idempotent=False)["effects"] > s["done"]


def test_webhook_receiver_rejects_tampering_replay_and_duplicates():
    r, now = Receiver(), 1_800_000_000
    body = json.dumps({"id": "evt_9", "amount": 10})
    h = sign(body, now)
    assert r.handle(body, h, now) == "200 processed"
    assert r.handle(body, h, now + 1) == "200 duplicate, ignored"
    assert r.handle(body.replace("10", "1000"), h, now).startswith("400")
    assert r.handle(body, h, now + 3600) == "400 timestamp too old"


def test_least_connections_beats_random_at_high_load():
    assert balance("least connections", 0.85, n=10_000)[1] < balance("random", 0.85, n=10_000)[1]
