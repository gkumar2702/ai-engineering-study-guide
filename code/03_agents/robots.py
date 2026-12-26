"""robots.txt for AI crawlers: an RFC 9309 parser with the AI-preference extensions.

Implements:
  - RFC 9309 (Robots Exclusion Protocol): groups chosen by exact, case-insensitive
    product token, else "*"; groups for the same token are merged; the longest
    matching path wins, Allow wins a tie; "*" and "$" in paths; a robots.txt that
    returns 4xx means no restrictions, 5xx or no answer means crawl nothing.
  - Crawl-delay (non-standard; Anthropic and others honour it).
  - Content-Usage (IETF aipref drafts, Dec 2026: draft-ietf-aipref-attach-05 and
    vocab-09): per-path usage preferences train-ai, ai-use, search = y | n.
  - Content-Signal (Cloudflare's Content Signals Policy, Sep 2025):
    search, ai-input, ai-train = yes | no.

The main block compares it with Python's urllib.robotparser on four files. Before Python
3.13.14 and 3.14.5 (May 2026), and in 3.12, that parser gets all four wrong. Newer versions
get three right, but still match a group for "Claude" to ClaudeBot.
"""
import re
import urllib.robotparser
from dataclasses import dataclass, field

UNKNOWN = "unknown"


@dataclass
class Group:
    agents: list
    rules: list = field(default_factory=list)          # (allow: bool, pattern)
    usage: list = field(default_factory=list)          # (pattern, {category: y/n})
    signals: dict = field(default_factory=dict)        # Content-Signal for the group
    crawl_delay: float | None = None


def parse(text):
    groups, current, last_was_agent = [], None, False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (s.strip() for s in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if not last_was_agent:                      # a new group starts
                current = Group(agents=[])
                groups.append(current)
            current.agents.append(value.lower())
            last_was_agent = True
            continue
        last_was_agent = False
        if current is None:
            continue
        if key in ("allow", "disallow"):
            if value or key == "allow":                 # "Disallow:" with no path allows all
                current.rules.append((key == "allow", value))
        elif key == "crawl-delay":
            try:
                current.crawl_delay = float(value)
            except ValueError:
                pass
        elif key == "content-usage":
            path, _, pref = value.partition(" ") if value.startswith("/") else ("", "", value)
            current.usage.append((path or "/", parse_usage(pref.strip())))
        elif key == "content-signal":
            current.signals.update(parse_signal(value))
    return groups


def parse_usage(pref):
    """aipref vocabulary: a structured-field dictionary such as 'train-ai=n, search=y'.
    Only the tokens y and n count; a later duplicate key replaces an earlier one; anything
    else, including uppercase keys, makes that category unknown."""
    out = {}
    for item in pref.split(","):
        item = item.strip()
        if not item:
            continue
        key, _, rest = item.partition("=")
        value = rest.split(";", 1)[0].strip()           # parameters are ignored
        if not re.fullmatch(r"[a-z*][a-z0-9_\-.*]*", key):
            return {}                                   # invalid dictionary: all unknown
        out[key] = value if value in ("y", "n") else UNKNOWN
    return out


def parse_signal(value):
    out = {}
    for item in value.split(","):
        key, _, v = item.strip().partition("=")
        if v in ("yes", "no"):
            out[key.strip()] = "y" if v == "yes" else "n"
    return out


def pattern_matches(pattern, path):
    """RFC 9309 path matching: prefix match, '*' matches any run of characters,
    '$' at the end anchors the match to the end of the path."""
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = "".join(".*" if c == "*" else re.escape(c) for c in body)
    return re.match(regex + ("$" if anchored else ""), path) is not None


def select_group(groups, product_token):
    token = product_token.lower()
    exact = [g for g in groups if token in g.agents]
    chosen = exact or [g for g in groups if "*" in g.agents]
    merged = Group(agents=[token])
    for g in chosen:                                    # groups for the same token are merged
        merged.rules += g.rules
        merged.usage += g.usage
        merged.signals.update(g.signals)
        merged.crawl_delay = g.crawl_delay if g.crawl_delay is not None else merged.crawl_delay
    return merged


def longest_match(entries, path):
    best = None
    for value, pattern in entries:
        if pattern_matches(pattern, path):
            length = len(pattern.rstrip("$"))
            # longest pattern wins; for Allow/Disallow a tie goes to Allow (True > False)
            if best is None or (length, value is True) > (best[0], best[1] is True):
                best = (length, value)
    return None if best is None else best[1]


@dataclass
class Decision:
    allowed: bool
    usage: dict
    crawl_delay: float | None


def decide(robots_text, status, product_token, path):
    """What a crawler with this product token may do with this path."""
    if status is None or status >= 500:                 # unreachable: assume complete disallow
        return Decision(False, {}, None)
    if 400 <= status < 500:                             # unavailable: no restrictions
        return Decision(True, {}, None)
    group = select_group(parse(robots_text), product_token)
    allowed = longest_match([(a, p) for a, p in group.rules], path)
    allowed = True if allowed is None else allowed
    usage = dict(group.signals)                         # Content-Signal: ai-train, ai-input, search
    rule = longest_match([(u, p) for p, u in group.usage], path)
    if rule:
        usage.update(rule)                              # Content-Usage: train-ai, ai-use, search
    return Decision(allowed, usage if allowed else {}, group.crawl_delay)


def urllib_allows(robots_text, user_agent, path):
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(robots_text.splitlines())
    return rp.can_fetch(user_agent, "https://example.com" + path)


CASES = [
    ("Longest match wins over order",
     "User-agent: *\nDisallow: /docs/\nAllow: /docs/public/\n", "GPTBot", "/docs/public/api.html"),
    ("Wildcards in paths",
     "User-agent: *\nDisallow: /*.pdf$\n", "ClaudeBot", "/reports/q3.pdf"),
    ("Product token is matched exactly",
     "User-agent: Claude\nDisallow: /\n\nUser-agent: *\nAllow: /\n", "ClaudeBot", "/blog/post"),
    ("Groups for the same bot are merged",
     "User-agent: GPTBot\nDisallow: /private/\n\nUser-agent: *\nAllow: /\n\n"
     "User-agent: GPTBot\nDisallow: /drafts/\n", "GPTBot", "/drafts/new"),
]

SITE = """\
# A news site in December 2026: search and user fetches welcome, training not
User-agent: *
Allow: /
Disallow: /account/
Content-Signal: search=yes, ai-input=yes, ai-train=no
Content-Usage: train-ai=n, search=y
Content-Usage: /archive/ train-ai=y

User-agent: GPTBot
User-agent: CCBot
Disallow: /

User-agent: ClaudeBot
Crawl-delay: 2
Allow: /archive/
Disallow: /
"""

if __name__ == "__main__":
    print("RFC 9309 vs urllib.robotparser\n")
    print(f"{'case':<38}{'bot':<11}{'path':<24}{'RFC 9309':>9}{'urllib':>8}")
    for name, text, bot, path in CASES:
        rfc = decide(text, 200, bot, path).allowed
        lib = urllib_allows(text, bot, path)
        print(f"{name:<38}{bot:<11}{path:<24}{str(rfc):>9}{str(lib):>8}")

    print("\nOne site's robots.txt, read by different bots\n")
    print(f"{'bot':<17}{'path':<22}{'fetch':>6}  {'delay':>5}  usage preferences")
    for bot, path in [("Googlebot", "/news/today"), ("OAI-SearchBot", "/news/today"),
                      ("GPTBot", "/news/today"), ("ClaudeBot", "/news/today"),
                      ("ClaudeBot", "/archive/2019/x"), ("Claude-User", "/archive/2019/x"),
                      ("Claude-User", "/account/settings")]:
        d = decide(SITE, 200, bot, path)
        prefs = ", ".join(f"{k}={v}" for k, v in sorted(d.usage.items())) or "-"
        delay = "-" if d.crawl_delay is None else f"{d.crawl_delay:g}s"
        print(f"{bot:<17}{path:<22}{str(d.allowed):>6}  {delay:>5}  {prefs}")

    print("\nWhen robots.txt itself can't be read")
    for status in (404, 403, 503, None):
        print(f"  status {str(status):<5} -> may fetch /news/today: "
              f"{decide('', status, 'ClaudeBot', '/news/today').allowed}")
