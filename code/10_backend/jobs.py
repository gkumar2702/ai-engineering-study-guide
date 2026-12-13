"""A database-backed job queue and signed webhooks, in simulated time.

Queue: producers enqueue jobs (deduplicated by an idempotency key). Workers claim a job atomically and hold a
lease; if a worker crashes, the lease expires and another worker picks the job up again (at-least-once
delivery). Failures retry with exponential backoff and full jitter; after MAX_ATTEMPTS a job goes to the
dead-letter state. Side effects are keyed by job id so a job that runs twice has its effect once.
Webhooks: the sender signs "timestamp.body" with HMAC-SHA256 (Stripe-style header); the receiver checks the
signature, rejects old timestamps, and ignores event ids it has already processed.
Run: python jobs.py
"""
import hashlib
import hmac
import json
import random
import sqlite3

MAX_ATTEMPTS, LEASE_S = 5, 30

SCHEMA = """
CREATE TABLE jobs (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL, key TEXT UNIQUE,
                   status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0,
                   run_at REAL NOT NULL, lease_until REAL, last_error TEXT);
CREATE INDEX jobs_ready ON jobs(status, run_at);
CREATE TABLE effects (job_id INTEGER, what TEXT);                 -- e.g. emails sent, charges made
CREATE UNIQUE INDEX effects_once ON effects(job_id, what);
"""


class Queue:
    def __init__(self, idempotent_effects: bool = True):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.db.executescript(SCHEMA if idempotent_effects else SCHEMA.replace("CREATE UNIQUE INDEX effects_once ON effects(job_id, what);", ""))
        self.idempotent = idempotent_effects

    def enqueue(self, kind: str, payload: dict, key: str, now: float) -> None:
        self.db.execute("INSERT OR IGNORE INTO jobs (kind, payload, key, run_at) VALUES (?, ?, ?, ?)",
                        (kind, json.dumps(payload), key, now))      # a producer retry with the same key is a no-op

    def claim(self, now: float):
        """Atomically take one ready job (or one whose lease expired). Postgres: SELECT ... FOR UPDATE SKIP LOCKED."""
        return self.db.execute(
            """UPDATE jobs SET status = 'running', attempts = attempts + 1, lease_until = ?
               WHERE id = (SELECT id FROM jobs
                           WHERE (status = 'queued' AND run_at <= ?) OR (status = 'running' AND lease_until < ?)
                           ORDER BY run_at LIMIT 1)
               RETURNING id, kind, payload, attempts""", (now + LEASE_S, now, now)).fetchone()

    def complete(self, job_id: int) -> None:
        self.db.execute("UPDATE jobs SET status = 'done', lease_until = NULL WHERE id = ?", (job_id,))

    def fail(self, job_id: int, attempts: int, error: str, now: float, rng: random.Random) -> None:
        if attempts >= MAX_ATTEMPTS:
            self.db.execute("UPDATE jobs SET status = 'dead', last_error = ? WHERE id = ?", (error, job_id))
        else:
            delay = rng.uniform(0, min(300, 2 * 2 ** attempts))      # full jitter, capped
            self.db.execute("UPDATE jobs SET status = 'queued', run_at = ?, last_error = ? WHERE id = ?",
                            (now + delay, error, job_id))

    def effect(self, job_id: int, what: str) -> None:
        self.db.execute(f"INSERT {'OR IGNORE ' if self.idempotent else ''}INTO effects VALUES (?, ?)", (job_id, what))

    def stats(self) -> dict:
        s = dict(self.db.execute("SELECT status, count(*) FROM jobs GROUP BY status").fetchall())
        s["effects"] = self.db.execute("SELECT count(*) FROM effects").fetchone()[0]
        s["attempts"] = self.db.execute("SELECT sum(attempts) FROM jobs").fetchone()[0]
        return s


def simulate(idempotent: bool, seed: int = 0) -> dict:
    """200 'send receipt' jobs; the email API fails 20% of the time (always for 3 bad addresses);
    workers crash 5% of the time after sending but before marking the job done."""
    rng = random.Random(seed)
    q = Queue(idempotent)
    for i in range(200):
        q.enqueue("send_receipt", {"order": i, "email": "bounce@invalid" if i in (5, 77, 150) else f"u{i}@example.com"},
                  key=f"receipt-{i}", now=0)
        if rng.random() < 0.1:
            q.enqueue("send_receipt", {"order": i}, key=f"receipt-{i}", now=0)     # duplicate submit, ignored
    now = 0.0
    while now < 3600:
        job = q.claim(now)
        if job is None:
            now += 1
            continue
        job_id, _, payload, attempts = job
        p = json.loads(payload)
        if p["email"].endswith("@invalid") or rng.random() < 0.2:
            q.fail(job_id, attempts, "email API error", now, rng)
        else:
            q.effect(job_id, "email sent")
            if rng.random() < 0.05:
                pass                                     # worker crashed: job stays 'running' until its lease expires
            else:
                q.complete(job_id)
        now += 0.2
    return q.stats()


# ---- webhooks -----------------------------------------------------------------------------------------
SECRET = b"whsec_test_only"
TOLERANCE_S = 300


def sign(body: str, ts: int, secret: bytes = SECRET) -> str:
    return f"t={ts},v1={hmac.new(secret, f'{ts}.{body}'.encode(), hashlib.sha256).hexdigest()}"


class Receiver:
    def __init__(self):
        self.seen: set[str] = set()

    def handle(self, body: str, header: str, now: int) -> str:
        parts = dict(kv.split("=", 1) for kv in header.split(","))
        ts, sig = int(parts["t"]), parts["v1"]
        expected = hmac.new(SECRET, f"{ts}.{body}".encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig):
            return "400 bad signature"
        if abs(now - ts) > TOLERANCE_S:
            return "400 timestamp too old"
        event_id = json.loads(body)["id"]
        if event_id in self.seen:
            return "200 duplicate, ignored"              # still 200, so the sender stops retrying
        self.seen.add(event_id)
        return "200 processed"


if __name__ == "__main__":
    print("Queue: 200 receipt jobs (about 20 duplicate submissions), 20% transient failures, 3 permanent failures,")
    print("5% of workers crash after sending the email but before marking the job done\n")
    for idem in (False, True):
        s = simulate(idem)
        label = "effects keyed by job id" if idem else "no idempotency on effects"
        print(f"  {label:<26} jobs done {s.get('done', 0)}, dead-lettered {s.get('dead', 0)}, "
              f"attempts {s['attempts']}, emails sent {s['effects']} (should be {s.get('done', 0)})")
    print("\nWebhooks (signature over 'timestamp.body', 5-minute tolerance):")
    r, now = Receiver(), 1_800_000_000                     # fixed clock so the output is reproducible
    body = json.dumps({"id": "evt_1", "type": "order.paid", "order": 42})
    h = sign(body, now)
    print(f"  header: {h[:40]}...")
    for label, b, hdr, t in [("valid delivery", body, h, now), ("same event retried", body, h, now + 5),
                             ("body changed in transit", body.replace("42", "43"), h, now),
                             ("signed with another secret", body, sign(body, now, b"wrong"), now),
                             ("captured and replayed 1 hour later", body, h, now + 3600)]:
        print(f"  {label:<36} -> {r.handle(b, hdr, t)}")
