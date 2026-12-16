"""A well-behaved web agent, tested against a local site.

The site (served on 127.0.0.1 by http.server, so nothing leaves the laptop) has:
  /robots.txt        rules for the agent's product token, with a Crawl-delay
  /llms.txt          an llms.txt index (llmstxt.org v2.1): title, summary, Base URL,
                     sections of links to markdown pages
  /docs/*.html       HTML pages with navigation and scripts, each with a Link header
                     pointing to a markdown version (rel="alternate"; type="text/markdown")
  /docs/*.md         the markdown versions
  /admin/            disallowed for the agent

The agent:
  1. reads robots.txt once per host (using robots.py) and obeys Allow/Disallow and Crawl-delay
  2. identifies itself with a product token in the User-Agent
  3. reads llms.txt, picks the links relevant to the question, and fetches markdown
  4. revalidates pages it already has with If-None-Match, so unchanged pages cost a 304
It records the waits Crawl-delay requires instead of sleeping, so tests run fast.
"""
import hashlib
import re
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urljoin, urlparse

from robots import decide

AGENT_TOKEN = "StudyGuideAgent"
USER_AGENT = f"Mozilla/5.0 (compatible; {AGENT_TOKEN}/1.0; +https://example.com/bot)"

NAV = "<nav>" + " ".join(f'<a href="/p{i}">Menu item {i}</a>' for i in range(40)) + "</nav>"
SCRIPT = "<script>" + "window.analytics=function(){};" * 60 + "</script>"
PAGES = {
    "refunds": ("Refunds", "Orders can be refunded within 30 days of delivery. Refunds go back to "
                "the original payment method within 5 business days. Gift cards are not refundable."),
    "shipping": ("Shipping", "Standard shipping takes 3 to 5 business days. Express shipping takes "
                 "1 business day and costs 9 dollars. We ship to 40 countries."),
    "api": ("Orders API", "GET /v1/orders/{id} returns an order. Authenticate with a bearer token. "
            "The rate limit is 100 requests per minute per key."),
}
LLMS_TXT = """# Example Shop

> Help pages and API reference for Example Shop, an online store. Policies apply to all orders.

Base URL: http://{host}/docs/

Answer policy questions from the Policies section. For API questions, use the API reference.

## Policies

- [Refunds](refunds.md): refund window, payment method, exceptions
- [Shipping](shipping.md): delivery times, express shipping, countries

## API

- [Orders API](api.md): fetching orders, authentication, rate limits
"""
ROBOTS = f"""User-agent: *
Disallow: /

User-agent: {AGENT_TOKEN}
Allow: /
Disallow: /admin/
Crawl-delay: 1
"""


def page_html(slug):
    title, text = PAGES[slug]
    return f"<html><head><title>{title}</title>{SCRIPT}</head><body>{NAV}<h1>{title}</h1><p>{text}</p></body></html>"


def page_md(slug):
    title, text = PAGES[slug]
    return f"# {title}\n\n{text}\n"


class Site(BaseHTTPRequestHandler):
    log = []

    def do_GET(self):
        Site.log.append((self.headers.get("User-Agent", ""), self.path))
        path = self.path
        if path == "/robots.txt":
            return self.send(200, ROBOTS, "text/plain")
        if path == "/llms.txt":
            return self.send(200, LLMS_TXT.replace("{host}", self.headers["Host"]), "text/markdown")
        m = re.fullmatch(r"/docs/(\w+)\.(html|md)", path)
        if m and m.group(1) in PAGES:
            slug, ext = m.groups()
            if ext == "md":
                return self.send(200, page_md(slug), "text/markdown")
            link = f'</docs/{slug}.md>; rel="alternate"; type="text/markdown", </llms.txt>; rel="describedby"'
            return self.send(200, page_html(slug), "text/html", {"Link": link})
        if path.startswith("/admin/"):
            return self.send(200, "secret admin page", "text/plain")
        self.send(404, "not found", "text/plain")

    def send(self, status, body, ctype, extra=None):
        data = body.encode()
        etag = '"' + hashlib.sha1(data).hexdigest()[:16] + '"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        self.send_response(status)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("ETag", etag)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def start_site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def parse_llms_txt(text, fetched_from):
    """llms.txt v2.1: H1 title (required), blockquote summary, optional 'Base URL:' line,
    free-form details, then H2 sections whose lists hold [name](url): notes."""
    title = re.search(r"^# (.+)$", text, re.M)
    if not title:
        raise ValueError("llms.txt needs an H1 title")
    summary = re.search(r"^> (.+)$", text, re.M)
    base = re.search(r"^Base URL: (\S+)$", text, re.M)
    base_url = base.group(1) if base else fetched_from
    base_url = base_url if base_url.endswith("/") else base_url + "/"
    sections, current = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        elif current and (m := re.match(r"- \[([^\]]+)\]\(([^)]+)\)(?::\s*(.*))?", line)):
            sections[current].append({"name": m.group(1), "url": urljoin(base_url, m.group(2)),
                                      "notes": m.group(3) or ""})
    return {"title": title.group(1), "summary": summary.group(1) if summary else "",
            "sections": sections}


class Agent:
    def __init__(self):
        self.robots = {}            # host -> (status, text)
        self.cache = {}             # url -> (etag, body, headers)
        self.waits = []             # seconds Crawl-delay asked us to wait
        self.last_fetch = {}        # host -> time of last request (simulated clock)
        self.clock = 0.0
        self.stats = {"fetched": 0, "not_modified": 0, "blocked": 0, "bytes": 0}

    def _robots_for(self, url):
        host = urlparse(url).netloc
        if host not in self.robots:
            try:
                status, text, _ = self._get(f"http://{host}/robots.txt")
            except urllib.error.URLError:
                status, text = None, ""
            self.robots[host] = (status, text)
        return self.robots[host]

    def _get(self, url, headers=None):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.read().decode(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, "", e.headers

    def fetch(self, url):
        status, text = self._robots_for(url)
        path = urlparse(url).path or "/"
        rule = decide(text, status, AGENT_TOKEN, path)
        if not rule.allowed:
            self.stats["blocked"] += 1
            return None, {}
        host = urlparse(url).netloc
        if rule.crawl_delay and host in self.last_fetch:
            wait = max(0.0, self.last_fetch[host] + rule.crawl_delay - self.clock)
            self.waits.append(wait)
            self.clock += wait
        self.last_fetch[host] = self.clock
        headers = {"If-None-Match": self.cache[url][0]} if url in self.cache else {}
        code, body, resp_headers = self._get(url, headers=headers)
        if code == 304:
            self.stats["not_modified"] += 1
            return self.cache[url][1], self.cache[url][2]
        self.stats["fetched"] += 1
        self.stats["bytes"] += len(body.encode())
        if code == 200 and resp_headers.get("ETag"):
            self.cache[url] = (resp_headers["ETag"], body, dict(resp_headers))
        return (body if code == 200 else None), resp_headers

    def markdown_for(self, html_url):
        """Fetch a page, then follow its Link rel=alternate to the markdown version."""
        body, headers = self.fetch(html_url)
        link = headers.get("Link", "") if headers else ""
        m = re.search(r'<([^>]+)>;\s*rel="alternate";\s*type="text/markdown"', link)
        if m:
            return self.fetch(urljoin(html_url, m.group(1)))[0]
        return body

    def answer_context(self, site, question, budget_words=40):
        """Read llms.txt, rank its links by word overlap with the question, fetch the
        markdown pages in that order until the word budget is used."""
        index = parse_llms_txt(self.fetch(site + "/llms.txt")[0], site + "/")
        q = set(re.findall(r"\w+", question.lower()))
        links = [l for sec in index["sections"].values() for l in sec]
        ranked = sorted(links, key=lambda l: -len(q & set(re.findall(r"\w+", (l["name"] + " " + l["notes"]).lower()))))
        parts, used = [f"Site: {index['title']}. {index['summary']}"], 0
        for link in ranked:
            text = self.fetch(link["url"])[0]
            words = len(text.split())
            if used + words > budget_words:
                break
            parts.append(text.strip())
            used += words
        return "\n\n".join(parts)


if __name__ == "__main__":
    server, site = start_site()
    agent = Agent()

    html = agent.fetch(site + "/docs/refunds.html")[0]
    md = agent.markdown_for(site + "/docs/refunds.html")
    print(f"Same page as HTML: {len(html.split()):>4} words, {len(html):>5} characters")
    print(f"Same page as markdown: {len(md.split()):>2} words, {len(md):>5} characters\n")

    print("Blocked by robots.txt:", agent.fetch(site + "/admin/users")[0] is None)
    print("Another bot (not named in robots.txt) may fetch /docs/:",
          decide(ROBOTS, 200, "SomeOtherBot", "/docs/refunds.html").allowed, "\n")

    context = agent.answer_context(site, "How long do refunds take to reach my card?")
    print("Context built from llms.txt for 'How long do refunds take to reach my card?':\n")
    print(context, "\n")

    agent.answer_context(site, "How long do refunds take to reach my card?")    # second visit
    print("Requests the site saw:", len(Site.log))
    print("Agent stats:", agent.stats)
    print("Crawl-delay waits (s):", [round(w, 1) for w in agent.waits])
    server.shutdown()
