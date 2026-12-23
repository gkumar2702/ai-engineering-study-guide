"""Tests for side_effects.py: pytest -q test_side_effects.py"""
import pytest

import side_effects as se
from side_effects import HOUR, Approval, Attempt, Bookings, RefundAPI, Step, StepFailed


def fail(error):
    def action():
        raise error
    return action


def booking_steps(trip, *items):
    return [Step(i, lambda i=i: trip.book(i), lambda i=i: trip.cancel(i)) for i in items]


# ---------- Saga ----------

def test_saga_undoes_only_completed_steps_in_reverse_order():
    trip, asked, undone_unbooked = Bookings(), [], []
    steps = booking_steps(trip, "flight", "car") + [
        Step("hotel", fail(StepFailed("no rooms")), lambda: undone_unbooked.append("hotel"))]
    assert se.run_saga(steps, asked.append) == "undone"
    assert trip.log == ["book flight", "book car", "cancel car", "cancel flight"]
    assert undone_unbooked == [] and asked == []


def test_running_a_compensation_twice_changes_nothing():
    trip = Bookings()
    steps = booking_steps(trip, "flight", "car")
    for s in steps:
        s.action()
    assert se.undo_all(steps, print, 3) == "undone"
    log = list(trip.log)
    assert se.undo_all(steps, print, 3) == "undone"
    assert trip.log == log and log.count("cancel flight") == 1


def test_failed_compensation_goes_to_a_person_and_the_others_still_run():
    trip, asked, tries = Bookings(), [], []
    def broken_cancel():
        tries.append(1)
        raise ConnectionError("airline API down")
    steps = booking_steps(trip, "flight") + [
        Step("car", lambda: trip.book("car"), broken_cancel), Step("hotel", fail(StepFailed("no rooms")), lambda: None)]
    assert se.run_saga(steps, asked.append) == "needs a person"
    assert asked == ["could not undo car: airline API down"] and len(tries) == 3
    assert trip.status == {"flight": "cancelled", "car": "booked"}


def test_step_that_cannot_be_undone_must_run_last():
    trip, sent = Bookings(), []
    email = Step("email", lambda: sent.append("email"))
    with pytest.raises(ValueError, match="can't be undone"):
        se.run_saga([email] + booking_steps(trip, "flight"), print)
    assert sent == [] and trip.log == []                                 # refused before anything ran
    bad_hotel = Step("hotel", fail(StepFailed("no rooms")), lambda: None)
    se.run_saga(booking_steps(trip, "flight") + [bad_hotel, email], print)
    assert sent == []                                                    # an earlier failure means no email
    assert se.run_saga(booking_steps(trip, "flight") + [email], print) == "completed"
    assert sent == ["email"]


def test_saga_step_with_unknown_outcome_is_not_undone_blindly():
    trip, asked = Bookings(), []
    steps = booking_steps(trip, "flight") + [Step("hotel", fail(TimeoutError("no reply")), lambda: None)]
    assert se.run_saga(steps, asked.append) == "needs a person"
    assert trip.status == {"flight": "booked"} and "outcome unknown" in asked[0]


# ---------- TOCTOU ----------

APPROVAL = Approval("A101", 120, "delivered")


def refund(before=None, between=lambda db: None):
    db, paid = se.make_orders(), []
    if before:
        se.edit_order(db, "A101", *before)
    result = se.execute_refund(db, APPROVAL, lambda amount, key: paid.append(amount), lambda: between(db))
    return result, paid


@pytest.mark.parametrize("change", [("amount", 80), ("status", "returned")])
def test_changed_order_blocks_a_stale_approval(change):
    result, paid = refund(before=change)
    assert result.startswith("blocked by the re-check") and paid == []


def test_change_between_recheck_and_write_is_caught_by_the_conditional_write():
    result, paid = refund(between=lambda db: se.edit_order(db, "A101", "status", "refunded"))
    assert result.startswith("blocked by the conditional write") and paid == []


def test_unchanged_order_is_refunded_once():
    db, paid = se.make_orders(), []
    pay = lambda amount, key: paid.append((amount, key))
    assert se.execute_refund(db, APPROVAL, pay) == "refunded"
    assert se.execute_refund(db, APPROVAL, pay).startswith("blocked")    # the same approval can't be used twice
    assert paid == [(120, "refund:A101")]


def test_unrelated_edit_before_the_recheck_does_not_block():
    assert refund(before=("note", "left at the door")) == ("refunded", [120])


# ---------- Unknown outcome ----------

def timed_out(fault, key=None):
    api, attempt = RefundAPI(), Attempt("ticket-42", 50, started_at=0, key=key)
    api.fault = fault
    with pytest.raises(TimeoutError):
        api.refund(attempt.reference, attempt.amount, now=0, key=key)
    return api, attempt


@pytest.mark.parametrize("key", [None, "k1"])
def test_processed_but_reply_lost_is_found_and_not_repeated(key):
    api, attempt = timed_out("reply lost", key)
    assert se.resolve(api, attempt, now=1) == "done: found by reference"
    assert api.refunds == [("ticket-42", 50)]


@pytest.mark.parametrize("key", [None, "k1"])
def test_not_found_is_not_failure_while_the_call_may_be_running(key):
    api, attempt = timed_out("slow", key)
    assert not api.find("ticket-42")
    assert se.resolve(api, attempt, now=60) == "unknown: check again later"
    api.finish_running()
    assert se.resolve(api, attempt, now=120) == "done: found by reference"
    assert len(api.refunds) == 1


def test_lost_request_is_retried_with_the_same_key():
    api, attempt = timed_out("request lost", "k1")
    assert se.resolve(api, attempt, now=1) == "done: retried with the same key"
    assert len(api.refunds) == 1


def test_expired_key_is_not_reused():
    api, attempt = timed_out("slow", "k1")
    now = 30 * HOUR
    assert se.resolve(api, attempt, now) == "ask a person"
    assert api.refunds == []                                             # resolve() sent nothing
    api.refund("ticket-42", 50, now, key="k1")                           # what a retry would have done:
    api.finish_running()
    assert len(api.refunds) == 2                                         # the key was gone, so it paid twice


def test_unresolved_call_without_a_key_goes_to_a_person():
    api, attempt = timed_out("request lost")
    assert se.resolve(api, attempt, now=2 * HOUR) == "ask a person"
    assert api.refunds == []


# ---------- Race ----------

def test_read_then_write_overspends_in_a_fixed_interleaving():
    db = se.make_budget(100)
    assert se.spend_read_then_write(db, [70, 60]) == [70, 60]            # 130 paid from 100
    assert se.remaining(db) == 40                                        # and the balance hides it


@pytest.mark.parametrize("order, paid", [([70, 60], [70]), ([60, 70], [60])])
def test_atomic_update_does_not_overspend_in_either_order(order, paid):
    db = se.make_budget(100)
    assert se.spend_atomic(db, order) == paid
    assert se.remaining(db) == 100 - sum(paid)
