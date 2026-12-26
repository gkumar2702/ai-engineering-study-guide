"""Tests for robots.py, web_agent.py and bot_verify.py: pytest -q test_web.py"""
import hashlib

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import bot_verify as bv
import web_agent as wa
from robots import CASES, SITE, decide, parse_usage, urllib_allows


def test_rfc_9309_cases_and_known_urllib_answers():
    assert [decide(text, 200, bot, path).allowed for _, text, bot, path in CASES] == [True, False, True, False]
    older = [False, True, False, True]          # Python 3.12, and before 3.13.14 and 3.14.5: all wrong
    newer = [True, False, False, False]         # since May 2026: only the exact product token is wrong
    assert [urllib_allows(text, bot, path) for _, text, bot, path in CASES] in (older, newer)


def test_bot_specific_group_and_usage_preferences():
    assert decide(SITE, 200, "GPTBot", "/news/today").allowed is False
    assert decide(SITE, 200, "ClaudeBot", "/archive/x").crawl_delay == 2
    general = decide(SITE, 200, "OAI-SearchBot", "/news/today").usage
    archive = decide(SITE, 200, "Claude-User", "/archive/x").usage
    assert general["train-ai"] == "n" and archive["train-ai"] == "y"    # longest Content-Usage path
    assert decide(SITE, 200, "Claude-User", "/account/x").usage == {}   # disallowed: no preferences


def test_robots_status_codes():
    assert decide("", 404, "X", "/").allowed and decide("", 403, "X", "/").allowed
    assert not decide("", 500, "X", "/").allowed and not decide("", None, "X", "/").allowed


def test_aipref_parsing_rules():
    assert parse_usage("train-ai=n, search=y") == {"train-ai": "n", "search": "y"}
    assert parse_usage("train-ai=y, train-ai=n")["train-ai"] == "n"     # last value wins
    assert parse_usage('train-ai, search="n"') == {"train-ai": "unknown", "search": "unknown"}
    assert parse_usage("Train-AI=n") == {}                               # uppercase key: invalid


def test_llms_txt_parser_resolves_links_against_base_url():
    text = wa.LLMS_TXT.replace("{host}", "h.example")
    index = wa.parse_llms_txt(text, "http://other.example/")
    assert index["title"] == "Example Shop"
    assert index["sections"]["Policies"][0] == {"name": "Refunds", "url": "http://h.example/docs/refunds.md",
                                                "notes": "refund window, payment method, exceptions"}


def test_agent_obeys_robots_prefers_markdown_and_revalidates():
    server, site = wa.start_site()
    try:
        agent = wa.Agent()
        assert agent.fetch(site + "/admin/users")[0] is None
        md = agent.markdown_for(site + "/docs/refunds.html")
        assert md.startswith("# Refunds") and "<nav>" not in md
        assert agent.markdown_for(site + "/docs/refunds.html").startswith("# Refunds")   # after a 304
        assert agent.stats["not_modified"] >= 1
        assert all(w == 1.0 for w in agent.waits)                     # Crawl-delay: 1
        ctx = agent.answer_context(site, "How long do refunds take?")
        assert "5 business days" in ctx and "rate limit" not in ctx
    finally:
        server.shutdown()


def test_ip_verification_catches_spoofed_user_agents():
    assert bv.verify_ip("compatible; GPTBot/1.1", "192.0.2.10") == "verified GPTBot"
    assert bv.verify_ip("compatible; GPTBot/1.1", "100.64.3.4") == "spoofed GPTBot"
    status, *_ = bv.analyse(bv.simulate_logs())
    assert status["spoofed ClaudeBot"] == 1200 and status["spoofed GPTBot"] == 700


def test_web_bot_auth_sign_and_verify():
    key = Ed25519PrivateKey.from_private_bytes(hashlib.sha256(b"k").digest())
    directory, seen, now = {bv.jwk_thumbprint(key.public_key()): key.public_key()}, set(), 1_800_000_000
    h = bv.sign_request(key, "shop.example", "https://agent.example", now)
    assert bv.verify_request(h, "shop.example", directory, now, seen) == (True, "verified")
    assert bv.verify_request(h, "shop.example", directory, now, seen)[1] == "replayed nonce"
    h2 = bv.sign_request(key, "shop.example", "https://agent.example", now)
    assert bv.verify_request(h2, "evil.example", directory, now, seen)[1] == "bad signature"
    assert len(bv.jwk_thumbprint(key.public_key())) == 43                # base64url SHA-256
