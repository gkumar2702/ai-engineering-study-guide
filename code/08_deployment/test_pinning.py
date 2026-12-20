"""Tests for the model pinning sample: pytest -q test_pinning.py"""
import datetime as dt
import os

import pytest

import pinning as p


def levels(service, **kw):
    s = next(c for c in p.CONFIG if c["service"] == service)
    return [level for level, _ in p.check_service(s, **kw)]


def test_aliases_are_flagged_and_pinned_ids_are_not():
    assert "ALIAS" in levels("ticket-triage")          # Anthropic alias before the 4.6 generation
    assert "ALIAS" in levels("search-rerank")          # OpenAI ID without a date
    assert "ALIAS" in levels("classifier")             # a -latest alias
    assert "ALIAS" not in levels("support-bot")        # dateless 4.6+ ID is a fixed snapshot
    assert levels("search-rerank-v2") == ["RETIRES"]   # pinned, but the snapshot itself shuts down 14 Jan 2027


def test_hugging_face_revisions_must_be_full_commit_hashes():
    assert "UNPINNED" in levels("pii-filter")          # branch
    assert "UNPINNED" in levels("embedder")            # short hash
    assert levels("local-lm") == []


def test_retirement_warnings_depend_on_the_window():
    assert "RETIRES" in levels("contract-review")      # 33 days before retirement
    assert "RETIRES" not in levels("contract-review", as_of=dt.date(2026, 10, 1))
    assert "WATCH" in levels("doc-summary") and "WATCH" not in levels("doc-summary", warn_days=30)


def test_prompt_change_and_missing_api_version_are_flagged():
    assert {"PROMPT", "API"} <= set(levels("ticket-triage"))
    assert "PROMPT" not in levels("support-bot") and "API" not in levels("support-bot")


def test_audit_shows_the_alias_moving_and_the_pinned_service_steady():
    report = p.audit(p.synthetic_log())
    extractor = [r for r in report if r["service"] == "extractor"]
    support = [r for r in report if r["service"] == "support-bot"]
    assert [r["served"] for r in extractor] == ["fast-2026-10-01", "fast-2026-12-01"]
    assert extractor[1]["first"] == dt.date(2026, 12, 8)
    assert extractor[1]["json_ok"] < extractor[0]["json_ok"] - 0.02
    assert len(support) == 1 and support[0]["served"] == support[0]["requested"]


SNAP = os.path.expanduser(f"~/.cache/huggingface/hub/models--gpt2/snapshots/{p.GPT2_SHA}")


@pytest.mark.skipif(not os.path.isdir(SNAP), reason="GPT-2 not in the local cache")
def test_pinned_gpt2_reproduces_its_golden_output_and_precision_changes_it():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok, m32 = p.load_pinned("float32")
    assert m32.config._commit_hash == p.GPT2_SHA
    golden = tok.decode(p.greedy(tok, m32, p.GOLDEN_PROMPT))
    assert golden == " available at the time of purchase.\n\nIf you have any questions about the refund policy, please"
    _, mbf = p.load_pinned("bfloat16")
    assert p.first_difference(p.greedy(tok, m32, p.GOLDEN_PROMPT, 40),
                              p.greedy(tok, mbf, p.GOLDEN_PROMPT, 40)) is not None
