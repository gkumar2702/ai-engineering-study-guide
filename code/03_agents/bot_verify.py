"""The site's side: which requests really come from the AI bots they claim to be?

Anyone can put "GPTBot" or "ClaudeBot" in a User-Agent header. Two ways to check:
  1. IP ranges: AI companies publish the addresses their bots use (for example
     openai.com/gptbot.json, and claude.com/.well-known/sail for Anthropic's hosted
     browser). A request is verified if its IP is in the claimed bot's ranges.
  2. Web Bot Auth (IETF draft-meunier-web-bot-auth-architecture-05): the bot signs each
     request with HTTP Message Signatures (RFC 9421) using an Ed25519 key, and the site
     checks the signature against the bot's published public key. This works when IPs
     are shared or change, e.g. agents running in a cloud browser.

Part 1 analyses a simulated day of access logs with IP checks, and reports
crawl-to-referral ratios (pages a bot fetched per visitor it sent back).
Part 2 signs and verifies requests with Web Bot Auth.

IP ranges below use documentation and benchmarking address blocks (RFC 5737, RFC 2544);
real ranges must be downloaded from each company's published file.
"""
import base64
import hashlib
import ipaddress
import json
import random
from collections import Counter, defaultdict

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

PUBLISHED_RANGES = {            # token -> prefixes, as a site would load them from JSON files
    "GPTBot": ["192.0.2.0/25"],
    "OAI-SearchBot": ["192.0.2.128/25"],
    "ClaudeBot": ["198.51.100.0/24"],
    "Claude-User": ["203.0.113.0/26"],
    "PerplexityBot": ["198.18.0.0/24"],
}
NETWORKS = {bot: [ipaddress.ip_network(p) for p in prefixes] for bot, prefixes in PUBLISHED_RANGES.items()}


def claimed_bot(user_agent):
    for token in NETWORKS:
        if token.lower() in user_agent.lower():
            return token
    return None


def verify_ip(user_agent, ip):
    bot = claimed_bot(user_agent)
    if bot is None:
        return "not a declared AI bot"
    addr = ipaddress.ip_address(ip)
    return "verified " + bot if any(addr in n for n in NETWORKS[bot]) else "spoofed " + bot


def random_ip(rng, prefix):
    net = ipaddress.ip_network(prefix)
    return str(net[rng.randrange(1, net.num_addresses - 1)])


def simulate_logs(seed=3):
    """One day: genuine crawlers, scrapers pretending to be GPTBot and ClaudeBot from
    cloud IPs, human visitors, some of whom arrive from AI answers (the referrals)."""
    rng = random.Random(seed)
    logs = []
    plan = [("GPTBot", 4000, "192.0.2.0/25"), ("OAI-SearchBot", 900, "192.0.2.128/25"),
            ("ClaudeBot", 6000, "198.51.100.0/24"), ("Claude-User", 300, "203.0.113.0/26"),
            ("PerplexityBot", 500, "198.18.0.0/24"),
            ("GPTBot", 700, "100.64.0.0/16"), ("ClaudeBot", 1200, "100.65.0.0/16")]   # spoofers
    pages = [f"/articles/{i}" for i in range(2000)]
    for token, n, prefix in plan:
        for _ in range(n):
            logs.append({"ua": f"Mozilla/5.0 (compatible; {token}/1.0)", "ip": random_ip(rng, prefix),
                         "path": rng.choice(pages), "referer": "", "changed": rng.random() < 0.4})
    referrers = {"chatgpt.com": 5, "claude.ai": 2, "perplexity.ai": 9, "google.com": 3000}
    for ref, n in referrers.items():
        for _ in range(n):
            logs.append({"ua": "Mozilla/5.0 (Macintosh) Safari/605", "ip": random_ip(rng, "10.0.0.0/8"),
                         "path": rng.choice(pages), "referer": f"https://{ref}/", "changed": True})
    rng.shuffle(logs)
    return logs


OWNER = {"GPTBot": "chatgpt.com", "OAI-SearchBot": "chatgpt.com", "ClaudeBot": "claude.ai",
         "Claude-User": "claude.ai", "PerplexityBot": "perplexity.ai"}


def analyse(logs):
    status = Counter(verify_ip(r["ua"], r["ip"]) for r in logs)
    crawled, unchanged = Counter(), Counter()
    for r in logs:
        v = verify_ip(r["ua"], r["ip"])
        if v.startswith("verified"):
            crawled[OWNER[claimed_bot(r["ua"])]] += 1
            unchanged[OWNER[claimed_bot(r["ua"])]] += not r["changed"]
    referred = Counter(r["referer"].split("/")[2] for r in logs if r["referer"])
    return status, crawled, unchanged, referred


# ---- Part 2: Web Bot Auth -------------------------------------------------------------

def b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def jwk_thumbprint(public_key):
    """RFC 7638 / RFC 8037: SHA-256 of the canonical JWK {crv, kty, x}, base64url."""
    x = b64url(public_key.public_bytes_raw())
    canonical = json.dumps({"crv": "Ed25519", "kty": "OKP", "x": x}, separators=(",", ":"), sort_keys=True)
    return b64url(hashlib.sha256(canonical.encode()).digest())


def signature_base(authority, agent_url, params):
    """RFC 9421 section 2.5: one line per covered component, then @signature-params."""
    return (f'"@authority": {authority}\n'
            f'"signature-agent";key="sig1": "{agent_url}"\n'
            f'"@signature-params": {params}')


def sign_request(private_key, authority, agent_url, now, ttl=300, nonce=None):
    keyid = jwk_thumbprint(private_key.public_key())
    nonce = nonce or b64url(random.randbytes(64))
    params = (f'("@authority" "signature-agent";key="sig1");created={now};expires={now + ttl}'
              f';keyid="{keyid}";alg="ed25519";nonce="{nonce}";tag="web-bot-auth"')
    sig = private_key.sign(signature_base(authority, agent_url, params).encode())
    return {"Signature-Agent": f'sig1="{agent_url}"',
            "Signature-Input": f"sig1={params}",
            "Signature": f"sig1=:{base64.b64encode(sig).decode()}:"}


def verify_request(headers, authority, key_directory, now, seen_nonces):
    """Return (ok, reason). key_directory maps keyid -> public key, as fetched from the
    URL in Signature-Agent and cached."""
    try:
        params = headers["Signature-Input"].split("=", 1)[1]
        agent_url = headers["Signature-Agent"].split("=", 1)[1].strip('"')
        sig = base64.b64decode(headers["Signature"].split("=", 1)[1].strip(":"))
    except (KeyError, IndexError):
        return False, "no signature"
    fields = dict(p.split("=", 1) for p in params.split(";")[1:])
    if fields.get("tag") != '"web-bot-auth"':
        return False, "wrong tag"
    created, expires = int(fields["created"]), int(fields["expires"])
    if not created <= now <= expires:
        return False, "expired or not yet valid"
    nonce = fields.get("nonce", "")
    if nonce in seen_nonces:
        return False, "replayed nonce"
    key = key_directory.get(fields["keyid"].strip('"'))
    if key is None:
        return False, "unknown key"
    try:
        key.verify(sig, signature_base(authority, agent_url, params).encode())
    except InvalidSignature:
        return False, "bad signature"
    seen_nonces.add(nonce)
    return True, "verified"


if __name__ == "__main__":
    logs = simulate_logs()
    status, crawled, unchanged, referred = analyse(logs)
    print(f"Part 1: {len(logs):,} requests in one simulated day\n")
    for k, v in sorted(status.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<26}{v:>6,}")
    print(f"\n{'AI company':<16}{'pages crawled':>14}{'unchanged':>11}{'visitors sent':>15}{'crawl : referral':>18}")
    for owner in ["chatgpt.com", "claude.ai", "perplexity.ai"]:
        ratio = crawled[owner] / max(referred[owner], 1)
        print(f"{owner:<16}{crawled[owner]:>14,}{unchanged[owner] / crawled[owner]:>11.0%}"
              f"{referred[owner]:>15,}{ratio:>14,.0f} : 1")
    print(f"google.com sent {referred['google.com']:,} visitors (its crawler is not in this simulated log)")

    print("\nPart 2: Web Bot Auth\n")
    key = Ed25519PrivateKey.from_private_bytes(hashlib.sha256(b"demo agent key").digest())
    directory = {jwk_thumbprint(key.public_key()): key.public_key()}   # the agent's published key
    agent_url, now, seen = "https://agent.example", 1797379200, set()  # 16 Dec 2026 00:00 UTC
    random.seed(0)                                                      # fixed nonces for the demo
    good = sign_request(key, "shop.example", agent_url, now)
    checks = [
        ("signed request", good, "shop.example", now),
        ("same request replayed", good, "shop.example", now + 1),
        ("signature sent to another site", sign_request(key, "shop.example", agent_url, now), "bank.example", now),
        ("signature used after it expired", sign_request(key, "shop.example", agent_url, now), "shop.example", now + 600),
        ("signed by an unknown key", sign_request(Ed25519PrivateKey.generate(), "shop.example", agent_url, now),
         "shop.example", now),
        ("User-Agent says ClaudeBot, no signature", {"User-Agent": "ClaudeBot/1.0"}, "shop.example", now),
    ]
    for name, headers, authority, t in checks:
        ok, reason = verify_request(headers, authority, directory, t, seen)
        print(f"  {name:<42}{reason}")
    print("\nSignature-Input header:", good["Signature-Input"][:110] + "...")
