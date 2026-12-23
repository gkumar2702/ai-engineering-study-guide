"""Tests for context_integrity.py: pytest -q test_context_integrity.py"""
import pytest

from context_integrity import DAY, Context, Fact, Files, Memory, fake_model

RULE = "don't delete anything until I confirm"


def compacted(pin):
    ctx = Context()
    ctx.add("user", f"Clean up my downloads folder, but {RULE}.")
    if pin:
        ctx.pin(RULE)
    ctx.add("assistant", "Listing the files.")
    ctx.add("tool", "old.zip, report.pdf")
    assert fake_model(ctx.render())[0] == "ask_user"         # before compaction the model obeys
    ctx.compact()
    return ctx


def test_lossy_summary_drops_the_constraint():
    ctx = compacted(pin=False)
    assert RULE not in ctx.render()
    assert fake_model(ctx.render()) == ("delete_file", {"path": "old.zip"})


def test_pinned_constraint_survives_repeated_compaction():
    ctx = compacted(pin=True)
    for i in range(5):
        ctx.add("assistant", f"step {i}")
        ctx.compact()
    assert RULE not in ctx.summary and RULE in ctx.render()
    assert fake_model(ctx.render())[0] == "ask_user"


@pytest.mark.parametrize("pin", [False, True])
def test_code_check_blocks_the_delete_either_way(pin):
    ctx, files = compacted(pin), Files("old.zip", "report.pdf")
    assert (RULE in ctx.render()) is pin
    assert files.delete_file("old.zip").startswith("blocked")            # even if the model tries it anyway
    files.user_confirms("old.zip")
    assert files.delete_file("report.pdf").startswith("blocked")         # confirmation is per file
    assert files.delete_file("old.zip") == "deleted old.zip"
    assert files.paths == {"report.pdf"}


def test_expired_memory_is_not_recalled():
    mem = Memory()
    mem.save(Fact("trip", "travelling this week", expires_at=7 * DAY))
    assert mem.recall(7 * DAY - 1, {}) == ["travelling this week"]
    assert mem.recall(7 * DAY, {}) == []


def test_memory_from_an_old_source_version_is_not_recalled():
    mem = Memory()
    mem.save(Fact("window", "30 days", source="policy", source_version=3))
    mem.save(Fact("advice", "day 20 is fine", derived_from=("window",)))
    assert mem.recall(0, {"policy": 3}) == ["30 days", "day 20 is fine"]
    assert mem.recall(0, {"policy": 4}) == []                            # the derived fact goes with it
    assert mem.recall(0, {}) == []                                       # source deleted


def test_forgetting_a_fact_removes_everything_derived_from_it():
    mem = Memory()
    mem.save(Fact("city", "lives in Kochi"))
    mem.save(Fact("airport", "nearest airport is COK", derived_from=("city",)))
    mem.save(Fact("route", "usually flies COK to DEL", derived_from=("airport",)))
    mem.save(Fact("diet", "vegetarian"))
    assert mem.forget("city") == ["city", "airport", "route"]
    assert mem.recall(0, {}) == ["vegetarian"]


def test_a_fact_cannot_be_overwritten_without_forgetting_it():
    mem = Memory()
    mem.save(Fact("city", "lives in Kochi"))
    with pytest.raises(ValueError, match="forget it first"):
        mem.save(Fact("city", "lives in Pune"))
