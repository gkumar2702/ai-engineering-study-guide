"""Four ways a tool call with a side effect goes wrong, and code that handles each (topic 3, 3.9.9).

1. Saga: a later step fails, so the completed steps are undone in reverse order.
2. TOCTOU: the order changed between the approval and the refund.
3. Unknown outcome: the call timed out and may or may not have gone through.
4. Race: two agents spend from one budget.

The interleavings are fixed and the clock is a number passed in, so every run is identical.
Run: python side_effects.py      Needs only the standard library.
"""
import sqlite3
from dataclasses import dataclass
from typing import Callable, Optional

HOUR = 3600


# ---------- 1. Saga ----------

class StepFailed(Exception):
    """The provider answered and said no, so we know that nothing happened."""


@dataclass
class Step:
    name: str
    action: Callable[[], None]
    undo: Optional[Callable[[], None]] = None       # None: this step can't be undone


def run_saga(steps, ask_person, undo_attempts=3):
    # Steps that can't be undone go last, when nothing after them can force a rollback.
    first_final = next((i for i, s in enumerate(steps) if s.undo is None), len(steps))
    if any(s.undo for s in steps[first_final:]):
        raise ValueError(f"'{steps[first_final].name}' can't be undone, so it must come after every step that can")
    done = []
    for step in steps:
        try:
            step.action()
            done.append(step)
        except StepFailed as e:
            if any(s.undo is None for s in done):    # past the point of no return: finish by hand, don't undo
                ask_person(f"{step.name} failed after a step that can't be undone: {e}")
                return "needs a person"
            return undo_all(done, ask_person, undo_attempts)
        except Exception as e:                       # e.g. a timeout: the step may have happened
            ask_person(f"{step.name}: outcome unknown ({e}); look it up before undoing anything")
            return "needs a person"
    return "completed"


def undo_all(done, ask_person, attempts):
    result = "undone"
    for step in reversed(done):
        for _ in range(attempts):
            try:
                step.undo()                          # must be safe to repeat
                break
            except Exception as e:
                error = e
        else:                                        # keep undoing the others, and hand this one over
            ask_person(f"could not undo {step.name}: {error}")
            result = "needs a person"
    return result


class Bookings:
    """A fake travel provider. Cancelling the same booking twice refunds it once."""
    def __init__(self):
        self.status, self.log = {}, []

    def book(self, item):
        self.status[item] = "booked"
        self.log.append(f"book {item}")

    def cancel(self, item):
        if self.status.get(item) != "booked":
            return                                   # nothing to cancel, or already cancelled
        self.status[item] = "cancelled"
        self.log.append(f"cancel {item}")


# ---------- 2. TOCTOU: a stale approval ----------

@dataclass(frozen=True)
class Approval:
    """What the reviewer saw when they approved."""
    order_id: str
    amount: int
    status: str


def make_orders():
    db = sqlite3.connect(":memory:", isolation_level=None)      # every statement commits on its own
    db.execute("CREATE TABLE orders (id TEXT PRIMARY KEY, amount INT, status TEXT, note TEXT, version INT)")
    db.execute("INSERT INTO orders VALUES ('A101', 120, 'delivered', '', 1)")
    return db


def edit_order(db, order_id, column, value):
    assert column in ("amount", "status", "note")
    db.execute(f"UPDATE orders SET {column} = ?, version = version + 1 WHERE id = ?", (value, order_id))


def execute_refund(db, approval, pay, between=lambda: None):
    """`between` runs after the re-check and before the write, where another process could act."""
    amount, status, version = db.execute(
        "SELECT amount, status, version FROM orders WHERE id = ?", (approval.order_id,)).fetchone()
    if (amount, status) != (approval.amount, approval.status):          # the re-check: narrows the gap
        return f"blocked by the re-check: now {status}, {amount}; ask for a new approval"
    between()
    claimed = db.execute(                                               # the conditional write: closes it
        "UPDATE orders SET status = 'refunding', version = version + 1 WHERE id = ? AND version = ?",
        (approval.order_id, version)).rowcount
    if claimed == 0:
        return "blocked by the conditional write: the order changed after the re-check"
    pay(approval.amount, key=f"refund:{approval.order_id}")             # only the caller that claimed the row pays
    db.execute("UPDATE orders SET status = 'refunded', version = version + 1 WHERE id = ?", (approval.order_id,))
    return "refunded"


# ---------- 3. Unknown outcome ----------

class StillRunning(Exception):
    """The provider is still processing the first request with this key."""


@dataclass
class Attempt:
    """Saved before the call is made, so a restarted process can still look it up."""
    reference: str                 # our own id, stored by the provider with the refund
    amount: int
    started_at: float
    key: Optional[str] = None      # None: the tool takes no idempotency key


class RefundAPI:
    """A fake provider. `fault` applies to the next call only."""
    KEY_LIFETIME = 24 * HOUR

    def __init__(self):
        self.refunds, self.keys, self.running, self.fault = [], {}, [], None

    def refund(self, reference, amount, now, key=None):
        fault, self.fault = self.fault, None
        if key in self.keys and now - self.keys[key] < self.KEY_LIFETIME:
            if any(k == key for _, _, k in self.running):
                raise StillRunning
            return "ok"                                      # a replay of the first result
        if fault == "request lost":
            raise TimeoutError("no reply within 5 s")
        if key:
            self.keys[key] = now
        if fault == "slow":
            self.running.append((reference, amount, key))    # will finish later
            raise TimeoutError("no reply within 5 s")
        self.refunds.append((reference, amount))
        if fault == "reply lost":
            raise TimeoutError("no reply within 5 s")
        return "ok"

    def finish_running(self):
        self.refunds += [(r, a) for r, a, _ in self.running]
        self.running = []

    def find(self, reference):
        return any(r == reference for r, _ in self.refunds)


KEY_WINDOW = 23 * HOUR       # the provider keeps keys for at least 24 h; stop an hour early
MAX_RUNNING_TIME = 1 * HOUR  # how long the provider says a request can stay in progress


def resolve(api, attempt, now):
    """Decide what to do about a call whose outcome is unknown."""
    if api.find(attempt.reference):
        return "done: found by reference"
    age = now - attempt.started_at
    if attempt.key and age < KEY_WINDOW:
        try:
            api.refund(attempt.reference, attempt.amount, now, key=attempt.key)
            return "done: retried with the same key"
        except (TimeoutError, StillRunning):
            return "unknown: check again later"
    if age < MAX_RUNNING_TIME:
        return "unknown: check again later"                  # "not found" may mean "not finished"
    return "ask a person"                                    # no safe way left to retry


# ---------- 4. Race: two agents, one budget ----------

def make_budget(amount):
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.execute("CREATE TABLE budget (id INT PRIMARY KEY, remaining INT)")
    db.execute("INSERT INTO budget VALUES (1, ?)", (amount,))
    return db


def remaining(db):
    return db.execute("SELECT remaining FROM budget WHERE id = 1").fetchone()[0]


def spend_read_then_write(db, amounts):
    """Fixed interleaving: every agent reads before any agent writes. Returns the amounts paid."""
    reads = [remaining(db) for _ in amounts]
    paid = []
    for seen, amount in zip(reads, amounts):
        if seen >= amount:
            db.execute("UPDATE budget SET remaining = ? WHERE id = 1", (seen - amount,))
            paid.append(amount)
    return paid


def spend_atomic(db, amounts):
    """The check and the subtraction are one statement, so no agent can act on an old balance."""
    return [a for a in amounts if db.execute(
        "UPDATE budget SET remaining = remaining - ? WHERE id = 1 AND remaining >= ?", (a, a)).rowcount == 1]


if __name__ == "__main__":
    print("1) Saga: the hotel is full after the flight and car are booked")
    trip = Bookings()
    def hotel_full():
        raise StepFailed("no rooms")
    steps = [Step("flight", lambda: trip.book("flight"), lambda: trip.cancel("flight")),
             Step("car", lambda: trip.book("car"), lambda: trip.cancel("car")),
             Step("hotel", hotel_full, lambda: trip.cancel("hotel")),
             Step("confirmation email", lambda: trip.log.append("send email"))]
    print("  result:", run_saga(steps, ask_person=print), "| log:", trip.log)

    print("2) A refund of 120 approved yesterday, run today")
    approval = Approval("A101", 120, "delivered")
    for label, before, between in [("nothing changed", None, None),
                                   ("amount changed overnight", ("amount", 80), None),
                                   ("changed after the re-check", None, ("status", "refunded"))]:
        db, paid = make_orders(), []
        if before:
            edit_order(db, "A101", *before)
        hook = (lambda: edit_order(db, "A101", *between)) if between else (lambda: None)
        result = execute_refund(db, approval, lambda amount, key: paid.append(amount), hook)
        print(f"  {label:<27} {result} | paid: {paid}")

    print("3) A refund call that timed out")
    for label, fault, key, hours in [("reply lost, no key", "reply lost", None, 0),
                                     ("request lost, with key", "request lost", "k1", 0),
                                     ("still running, no key", "slow", None, 0.1),
                                     ("still running, with key", "slow", "k1", 0.1),
                                     ("request lost, no key, 2 h", "request lost", None, 2),
                                     ("request lost, key, 30 h", "request lost", "k1", 30)]:
        api, attempt = RefundAPI(), Attempt("ticket-42", 50, started_at=0, key=key)
        api.fault = fault
        try:
            api.refund(attempt.reference, attempt.amount, now=0, key=key)
        except TimeoutError:
            pass
        print(f"  {label:<27} {resolve(api, attempt, now=hours * HOUR)} | refunds: {len(api.refunds)}")

    print("4) Two agents spend 70 and 60 from a budget of 100")
    for label, spend in [("read, then write", spend_read_then_write), ("atomic update", spend_atomic)]:
        db = make_budget(100)
        paid = spend(db, [70, 60])
        print(f"  {label:<27} paid {sum(paid)} {paid} | budget row says {remaining(db)} left")
