# 3. AI agents, memory and MCP

An agent is an LLM running in a loop: it picks a tool, reads the result, and decides the next step until it reaches an answer or a stop condition. Interviews test four things: when an agent is the right design instead of a fixed workflow, how the loop is controlled (tools, stop conditions, approvals, state), how context and memory are managed, and how MCP connects agents to tools. Section 3.6 covers how agents and crawlers should behave on the open web: robots.txt, usage signals, llms.txt and bot verification.

[← Back to contents](README.md) · Previous: [← 2. RAG and retrieval metrics](02-rag-and-retrieval-metrics.md) · Next: [4. Evals →](04-evals.md)

## Contents

- [3.1 Workflows vs agents](#31-workflows-vs-agents)
- [3.2 The agent loop](#32-the-agent-loop)
- [3.3 Key concepts](#33-key-concepts)
- [3.4 MCP on one page](#34-mcp-on-one-page)
- [3.5 Memory and state](#35-memory-and-state)
- [3.6 Agents and crawlers on the web](#36-agents-and-crawlers-on-the-web)
  - [Four kinds of AI bot](#four-kinds-of-ai-bot)
  - [robots.txt rules (RFC 9309)](#robotstxt-rules-rfc-9309)
  - [Usage preferences: what a bot may do with a page](#usage-preferences-what-a-bot-may-do-with-a-page)
  - [llms.txt and markdown versions of pages](#llmstxt-and-markdown-versions-of-pages)
  - [Enforcement: from trust to verification](#enforcement-from-trust-to-verification)
  - [What this means for your crawler or agent](#what-this-means-for-your-crawler-or-agent)
- [3.7 Read and watch](#37-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [3.8 Interview Q&A](#38-interview-qa)
  - [Design](#design) (Q1–Q6)
  - [Multi-agent systems and protocols](#multi-agent-systems-and-protocols) (Q7–Q11)
  - [Memory and context](#memory-and-context) (Q12–Q15)
  - [Reliability and production](#reliability-and-production) (Q16–Q23)
  - [Agents and crawlers on the web](#agents-and-crawlers-on-the-web) (Q24–Q28)
  - [Protocol changes and testing](#protocol-changes-and-testing) (Q29–Q30)
- [3.9 Code](#39-code)
- [3.10 Build project](#310-build-project)
- [Teaching notes](#teaching-notes)

---

## 3.1 Workflows vs agents

Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) separates **workflows**, where code fixes the sequence of LLM calls, from **agents**, where the LLM decides the sequence. Start with the simplest pattern that meets the quality bar; each step down this table adds cost, latency and ways to fail.

| Pattern | How it works | Use it when | Example |
| --- | --- | --- | --- |
| Augmented LLM | One call with retrieval, tools or memory | One step is enough | Q&A over docs |
| Prompt chaining | Fixed sequence of calls; each uses the previous output, with checks between | The task splits into known steps | Draft an outline, check it, write the text |
| Routing | A classifier call sends the input to a specialized prompt or model | Inputs fall into distinct types | Refund vs technical vs sales tickets |
| Parallelization | Independent calls run at once: split the task (sectioning) or ask several times and vote | Subtasks are independent, or you need confidence | Check a contract for 5 risk types in parallel |
| Orchestrator-workers | A lead LLM splits the task at run time and hands parts to worker calls | Subtasks can't be known in advance | Change code across an unknown set of files |
| Evaluator-optimizer | One call generates, another critiques against criteria, repeat | Clear criteria and feedback improves output | Translation, writing to a rubric |
| Autonomous agent | LLM chooses tools in a loop until done | Open-ended tasks with an unpredictable number of steps | Coding agents, research agents |

## 3.2 The agent loop

```mermaid
flowchart TD
    U[User task] --> C[Build context:<br/>system prompt, tools, memory, history]
    C --> M[LLM call]
    M -->|final answer| A[Return answer]
    M -->|tool call| G{Guards:<br/>known tool? valid args?<br/>repeated call? risky?}
    G -->|needs approval| H[Human approves or declines]
    G -->|ok| T[Run tool]
    H --> T
    T --> R[Tool result or error<br/>appended to history]
    R --> S{Stop condition?<br/>max steps, budget, timeout}
    S -->|no| C
    S -->|yes| X[Stop and report]
```

1. **Build the context:** system prompt, tool definitions, relevant memory, conversation so far.
2. **Call the model.** It returns either a final answer or one or more tool calls (name plus JSON arguments).
3. **Check each tool call** before running it: the tool exists, the arguments validate, it is not a repeat of a call that already failed, and risky actions (payments, emails, deletes) get human or policy approval.
4. **Run the tool** in your code and append the result, or the error as text, to the history. The model never runs tools itself.
5. **Check stop conditions:** maximum steps, token or cost budget, wall-clock timeout, or no progress. Then loop.

[`agent_loop.py`](code/03_agents/agent_loop.py) implements this loop; `run_agent` is about 30 lines.

## 3.3 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Tool calling | The model outputs a tool name and JSON arguments; your code runs it and returns the result | Tool schemas and descriptions; parallel tool calls; validation before running |
| Agent loop | Call model → run tools → append results → repeat until a final answer or a stop condition | Stop conditions and guards ([3.2](#32-the-agent-loop)) |
| ReAct | Interleave reasoning ("thought") with actions and observations in one loop | Why acting on observations beats planning everything up front |
| Planning (plan-and-execute) | Write a plan first, then execute steps, re-planning when something fails | Fewer LLM calls for predictable tasks; brittle when the world changes |
| Reflection | The model critiques its own output or trajectory and retries (Reflexion, evaluator-optimizer) | Helps when there is a real signal (tests, a rubric); otherwise adds cost |
| Short-term memory | The conversation and tool results in the context window | Compaction when it fills up |
| Long-term memory | Facts and past episodes stored outside the model and recalled when relevant | What to write, when to recall, how to update or forget |
| Session state | Structured data the agent tracks for a task (cart, form fields, step reached) | Keep it in typed state, not only in chat text |
| Context engineering | Choosing what goes into the context at each step: instructions, tools, retrieved data, history | Context is limited; more tokens can lower accuracy ("context rot") |
| Context compaction | Summarizing or clearing old turns and tool outputs to free space | What to keep verbatim (recent turns, decisions) vs summarize |
| MCP | Model Context Protocol: an open standard for connecting AI applications to tools and data through servers | Host, client, server; tools, resources, prompts; transports ([3.4](#34-mcp-on-one-page)) |
| Agent skills | Folders with a `SKILL.md` (instructions) plus scripts and resources; only their names and descriptions load until a task needs one | Progressive disclosure keeps the context small |
| Multi-agent handoffs | One agent passes control and context to a specialist agent | When to split; what context passes across |
| Orchestrator-worker | A lead agent splits work, runs sub-agents in parallel, then combines results | Speed and breadth vs token cost |
| State and checkpoints | The agent's state saved after every step under a thread id | Resume after a crash or a long human pause; time travel for debugging |
| Human in the loop | The agent pauses for approval, edits or input before risky or uncertain steps | Where to put approvals so they are rare but cover real risk |
| Stop conditions | Max steps, token or cost budget, timeout, repeated-call detection, explicit "done" | An agent without them can loop and spend without limit |
| A2A protocol | Agent2Agent: a protocol for agents from different vendors to discover each other (Agent Cards) and exchange tasks and artifacts | MCP connects an agent to tools; A2A connects agents to agents |
| Failure recovery | Retries with backoff, error messages the model can act on, fallbacks, escalation to a human | Errors as tool results, not crashes |
| Computer use | The model sees screenshots and returns mouse and keyboard actions | Slow, needs a sandbox; screen content can carry prompt injection |
| Tool design | Clear names, descriptions with examples, few well-scoped tools, helpful errors, paginated and truncated output | Tools are a prompt: most agent failures trace back to them |
| Agent evaluation | Scoring the final outcome, the trajectory (tools, arguments, steps) and single tool calls, over repeated runs | Outcome vs trajectory checks; pass^k for reliability (Q19, [topic 4](04-evals.md)) |
| Agent frameworks | LangGraph (graphs, state, checkpoints), OpenAI Agents SDK (agents, handoffs, guardrails), CrewAI (role-based crews) | When a framework helps and when a plain loop is clearer (Q22) |

## 3.4 MCP on one page

```mermaid
flowchart LR
    subgraph Host [Host application: Claude Desktop, an IDE, your agent]
        LLM[LLM] --- C1[MCP client 1]
        LLM --- C2[MCP client 2]
    end
    C1 <-->|stdio, local| S1[MCP server:<br/>filesystem]
    C2 <-->|Streamable HTTP, remote| S2[MCP server:<br/>orders API]
    S2 --> DB[(Orders database)]
```

- **Roles:** the **host** is the AI application; it creates one **client** per connected **server**. A server exposes capabilities; it can be local (a subprocess over stdio, usually serving one client) or remote (Streamable HTTP, serving many clients).
- **Server primitives:** **tools** (functions the model can call), **resources** (data the application can read into context, addressed by URI) and **prompts** (reusable templates the user can pick).
- **Client primitives:** servers can ask the client for **elicitation** (input from the user). **Sampling** (an LLM completion) and **roots** (which folders or URIs the server may use) are deprecated in spec version 2026-07-28, together with protocol logging: they still work, new implementations should not add them, and the earliest removal is a spec revision released on or after 28 July 2027 ([changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)).
- **Protocol:** JSON-RPC 2.0 messages. Since spec version 2026-07-28 the protocol is stateless: the `initialize` handshake and protocol-level sessions (the `Mcp-Session-Id` header) are gone, every request carries its protocol version and the client's capabilities in `_meta`, and every server implements `server/discover`, which a client may call first to read the server's versions, capabilities and identity. Then the client calls `tools/list`, `tools/call`, `resources/read` and so on. Versions up to 2025-11-25 started each session with `initialize`, and you will still meet servers that do.
- **Extensions:** optional features outside the core spec. **Tasks** (`io.modelcontextprotocol/tasks`) lets a server return a durable handle for long-running work, which the client polls instead of blocking; Skills over MCP and MCP Apps are the other official extensions.
- **Auth:** authorization is optional in the spec; HTTP servers that support it follow the spec's OAuth 2.1 profile (based on the OAuth 2.1 draft). Local stdio servers take credentials from their environment and run with the user's permissions, so only install ones you trust.
- **Why it exists:** without a standard, N AI applications × M tools need N × M custom integrations; with MCP each tool is wrapped once as a server and works in every MCP host.

| | Function calling | MCP | A2A |
| --- | --- | --- | --- |
| What it connects | A model to functions in your own code | Any MCP host to any MCP server's tools, resources and prompts | An agent to other agents, possibly from other vendors |
| Where tools are defined | In each API request | In a separate server process, discovered at run time | Each agent publishes an Agent Card describing its skills |
| Unit of work | One function call | One tool call or resource read | A task with messages and artifacts, which can run long |
| Relationship | The mechanism the model uses | Uses function calling underneath to expose server tools to the model | Complements MCP: agents use MCP for tools and A2A to delegate to agents |

## 3.5 Memory and state

| Memory type | Holds | Stored in | Written when | Read when |
| --- | --- | --- | --- | --- |
| Working (short-term) | Current conversation and tool results | The context window | Every turn | Every call |
| Session state | Structured task data: order id, form fields, step reached | Typed state object, checkpointed | Each step | Each step |
| Semantic (long-term) | Facts and preferences: "vegetarian", "lives in Bengaluru" | Vector store or a profile table | The user states a durable fact | Recall query before the task, or an always-loaded profile |
| Episodic (long-term) | Past interactions and their outcomes | Logs plus summaries, searchable | End of a session | A similar task comes up |
| Procedural | How to do things: instructions, skills, learned rules | System prompt, skill files | A person or the agent updates them | Loaded by task |

Design rules: decide explicitly what is worth writing (durable facts, not every message); let new facts replace contradicting old ones; recall with a query rewritten for memory ("which user preferences matter for booking a restaurant?"), not the raw task; show users what is stored and let them delete it. [`memory.py`](code/03_agents/memory.py) shows compaction and long-term recall, including a recall that fails until the query is rewritten.

## 3.6 Agents and crawlers on the web

An agent that searches or browses is a bot to every site it visits, and so is a crawler that collects documents for RAG or training. Sites tell bots what they may do through robots.txt and newer usage signals, and since 2025 many enforce those rules at the CDN. This section covers both sides: what your crawler or agent has to respect, and what a site can publish and check. Code: [3.9.5](#395-robotstxt-by-rfc-9309-with-ai-usage-preferences) to [3.9.8](#398-tests-for-395397).

### Four kinds of AI bot

Each AI company now uses a separate product token for each purpose, so a site can allow one use and block another.

| Kind | What it does | Product tokens | robots.txt |
| --- | --- | --- | --- |
| Training crawler | Collects pages that may be used to train models | `GPTBot` (OpenAI), `ClaudeBot` (Anthropic), `CCBot` (Common Crawl) | Respected |
| Search crawler | Builds the index that an AI search product answers from and cites | `OAI-SearchBot`, `Claude-SearchBot`, `PerplexityBot` | Respected |
| User-triggered fetcher | Fetches one page because a user asked a question or pasted a link | `ChatGPT-User`, `Claude-User`, `Perplexity-User` | Varies: Anthropic says its bots, Claude-User included, follow robots.txt; OpenAI says its rules "may not apply" to ChatGPT-User; Perplexity says Perplexity-User "generally ignores" them |
| Hosted agent browser | A full browser in the provider's cloud, driven by an agent for a user | Anthropic: `Claude-Agent/1.0` in the User-Agent | Anthropic controls these separately from its crawler controls |

- **Google** is the exception. `Googlebot` crawls for Search, and Search includes AI Overviews and AI Mode. `Google-Extended` is a robots.txt token, not a separate crawler: blocking it keeps content out of training for Google's generative AI products and out of grounding outside Search, but not out of AI Overviews. For those, Search Console has had a separate "Search generative AI control" since 31 August 2026: it keeps a site out of AI Overviews, AI Mode and generative features in Discover, and Google says it is not a ranking or inclusion signal for the rest of Search ([Google help](https://support.google.com/webmasters/answer/16908024)). On 3 June 2026 the UK Competition and Markets Authority required Google to let publishers opt out of their content powering AI features in Search, and out of its use for fine-tuning AI models.
- **OpenAI** says GPTBot and OAI-SearchBot settings are independent. If a site allows both, one crawl may serve both purposes. A robots.txt change takes about 24 hours to reach OAI-SearchBot.
- **Anthropic** honours `Crawl-delay` and says blocking its IP addresses may not reliably opt a site out; robots.txt is the supported control. Since 30 October 2026 it also honours a machine-readable "no AI training" signal: a robots.txt group for the policy token `__usage_ai-training` (below); robots.txt rules that name ClaudeBot take priority over it.
- **Published IP ranges** let a site check that a request claiming to be a bot really is: OpenAI publishes `gptbot.json`, `searchbot.json` and `chatgpt-user.json`, Perplexity publishes `perplexitybot.json` and `perplexity-user.json`, and Anthropic lists its hosted-browser addresses at `claude.com/.well-known/sail`. Google is verified by reverse DNS.

### robots.txt rules (RFC 9309)

robots.txt became an IETF standard, [RFC 9309](https://www.rfc-editor.org/rfc/rfc9309.html), in September 2022, 28 years after the first version. The rules a crawler must implement:

1. **Choose one group.** A group is one or more `User-agent` lines followed by rules. The crawler uses the group whose name matches its product token (case-insensitive); if none matches, it uses the `*` group. Groups that name the same token are merged. `ClaudeBot` does not match a group for `Claude`.
2. **Longest match wins.** Among the `Allow` and `Disallow` rules that match the path, the one with the longest path applies, wherever it appears in the file. If an Allow and a Disallow are equally long, Allow wins. `*` matches any characters and `$` anchors the end, so `Disallow: /*.pdf$` blocks PDFs.
3. **Failures.** If robots.txt returns 4xx, there are no restrictions. If it returns 5xx or cannot be reached, assume everything is disallowed. Google treats 429 (too many requests) like a 5xx, which is the safer choice for your own crawler too. Crawlers should not cache it for more than 24 hours.

`Crawl-delay` is not in the RFC. Anthropic honours it and Googlebot ignores it. robots.txt is a request, not access control: a client that ignores it can still fetch every page, and listing private paths in it tells everyone where they are. Python's `urllib.robotparser` predates the RFC: it applies the first matching rule instead of the longest, does not expand wildcards and does not merge groups. [3.9.5](#395-robotstxt-by-rfc-9309-with-ai-usage-preferences) shows four files where it gives the opposite answer to the standard.

### Usage preferences: what a bot may do with a page

robots.txt says whether a bot may fetch a page, not what the content may be used for. A news site may want to appear in AI search answers but stay out of training sets. Two proposals add that:

- **Cloudflare Content Signals Policy** (24 September 2025): a `Content-Signal` line in robots.txt with three yes/no signals: `search` (build a search index and show links), `ai-input` (use the page as input to an AI answer, as in RAG or grounding) and `ai-train` (train or fine-tune models). Example: `Content-Signal: search=yes, ai-input=yes, ai-train=no`.
- **IETF aipref** (working-group drafts, not yet standards): a vocabulary ([draft-ietf-aipref-vocab-09](https://datatracker.ietf.org/doc/draft-ietf-aipref-vocab/), December 2026) with the categories `train-ai`, `ai-use` and `search`, and a way to attach it ([draft-ietf-aipref-attach-05](https://datatracker.ietf.org/doc/draft-ietf-aipref-attach/), August 2026): a `Content-Usage` line in robots.txt, optionally with a path (`Content-Usage: /archive/ train-ai=y`), or a `Content-Usage` HTTP header on a response. Values are `y` or `n`; anything else means unknown. The path rule uses the same longest-match rule as Allow and Disallow. When preferences from several sources conflict, any `n` means no, otherwise any `y` means yes, otherwise the preference is unknown.

- **`__usage_ai-training` policy token** ([draft-kelley-aipref-training-preference-signal-01](https://datatracker.ietf.org/doc/draft-kelley-aipref-training-preference-signal/), an individual draft from Anthropic, November 2026): no new syntax, just a robots.txt group whose `User-agent` is the token. `Disallow: /` states a preference against AI training for the whole site, and `Allow: /press-kit/` makes an exception. It maps to the aipref vocabulary's AI-training category. Anthropic honours it, and Google's Google-Extended page says Google plans to support it in early 2027.

The aipref vocabulary draft itself says its contents do not yet reflect working-group consensus, so expect the names to change. All three are statements of preference. Nothing in the protocol stops a crawler from ignoring them; they matter because companies say they honour them, and because contracts and regulators can refer to them.

### llms.txt and markdown versions of pages

[llms.txt](https://llmstxt.org/) was proposed by Jeremy Howard on 3 September 2024. A site publishes a markdown file at `/llms.txt` that tells a language model what the site is and which pages to read:

```markdown
# Example Shop

> Help pages and API reference for Example Shop, an online store.

Base URL: https://shop.example/docs/

## Policies

- [Refunds](refunds.md): refund window, payment method, exceptions

## Optional

- [Changelog](changelog.md): skip this when the context window is short
```

- **Format (version 2.1):** an H1 title (the only required part), a blockquote summary, an optional `Base URL:` line for relative links, free text, then H2 sections of `- [name](url): notes` links. A section called "Optional" can be skipped when context is short. A file can also sit under a subpath, such as `/docs/llms.txt`, for that part of the site.
- **Markdown versions of pages:** the same proposal asks sites to serve a clean markdown copy of each page at the page URL plus `.md`. An HTML page can point to it with a `Link` header: `rel="alternate"; type="text/markdown"`. In [3.9.6](#396-a-well-behaved-web-agent-with-llmstxt) the markdown copy of a help page is 164 characters against 3,323 for the HTML, because navigation and scripts are gone.
- **Who uses it:** it is read at inference time by agents and developer tools pointed at a site, such as coding assistants loading library documentation; Anthropic, OpenAI and Google (for the Gemini API) publish one for their developer docs. AnswerIndex found it on 1,123 of the top 10,000 sites on 19 November 2026 (11.23%), up from 556 in June 2026. Server-log studies report that the large training and search crawlers rarely request it. It is not a ranking signal and not a usage-permission signal.
- **Related:** Microsoft's [NLWeb](https://github.com/nlweb-ai/NLWeb) (May 2025) gives a site a natural-language query endpoint and an MCP server built from its schema.org data, so an agent can ask the site questions instead of scraping its pages.

### Enforcement: from trust to verification

Until 2025, robots.txt relied on bots choosing to obey it. Publishers saw AI crawlers take many pages and send few visitors back, and the CDNs that carry their traffic started enforcing the rules:

| Date | Event |
| --- | --- |
| Sep 2022 | RFC 9309 makes robots.txt an IETF standard |
| Aug 2023 | OpenAI documents GPTBot, the first named AI training crawler; Google adds Google-Extended in September |
| 15 May 2025 | Cloudflare proposes [Web Bot Auth](https://blog.cloudflare.com/web-bot-auth/): bots sign their requests so sites can verify them |
| 1 Jul 2025 | Cloudflare's [Content Independence Day](https://blog.cloudflare.com/content-independence-day-no-ai-crawl-without-compensation/): AI crawlers blocked by default on new domains, and "pay per crawl" (HTTP 402) in private beta |
| 4 Aug 2025 | Cloudflare [reports](https://blog.cloudflare.com/perplexity-is-using-stealth-undeclared-crawlers-to-evade-website-no-crawl-directives/) that Perplexity fetched sites that had blocked its declared bots using a generic Chrome User-Agent and rotating IP addresses, and removes it from its verified bots; Perplexity disputed the findings |
| 29 Aug 2025 | Cloudflare [reports](https://blog.cloudflare.com/crawlers-click-ai-bots-training/) crawl-to-referral ratios for July 2025: Anthropic 38,000 pages crawled per visitor sent back (down from 286,000 in January), OpenAI 1,091, Perplexity 195; training is 79% of AI crawling |
| 24 Sep 2025 | Cloudflare [Content Signals Policy](https://blog.cloudflare.com/content-signals-policy/) |
| Mar 2026 | Cloudflare's CEO [predicts](https://techcrunch.com/2026/03/19/online-bot-traffic-will-exceed-human-traffic-by-2027-cloudflare-ceo-says/) bot traffic will exceed human traffic by 2027 |
| 3 Jun 2026 | UK CMA [conduct requirement](https://www.gov.uk/government/news/cma-secures-fairer-deal-for-publishers-and-improves-google-search-services-in-uk): Google must let publishers opt out of AI features in Search and of fine-tuning |
| 1 Jul 2026 | Cloudflare [announces](https://techcrunch.com/2026/07/01/cloudflares-new-policy-pushes-ai-companies-to-pay-for-publishers-content/) that bots now exceed human traffic, a year earlier than predicted. From 15 Sep 2026 its default settings block "mixed-use" crawlers, which combine search with agent use or training, on pages that carry ads, for new customers, new sites and all free plans |
| 31 Aug 2026 | Google rolls out the Search generative AI control in Search Console to all sites |
| 30 Oct 2026 | Anthropic starts honouring the `__usage_ai-training` "no AI training" signal in robots.txt |
| 4 Nov 2026 | Anthropic documents its hosted agent browsers: the `Claude-Agent/1.0` token and published IPs, specified in [draft-kelley-webbotauth-sail-00](https://datatracker.ietf.org/doc/draft-kelley-webbotauth-sail/) |
| 19 Nov 2026 | AnswerIndex: of the 6,397 top-10,000 sites whose robots.txt could be read, 17.7% block CCBot and 16.7% GPTBot, but only 6.8% block OAI-SearchBot and Claude-SearchBot (figures restated on 29 Nov 2026 after a method change) |

A site can verify a bot in two ways:

1. **IP ranges.** Check that the request comes from the published ranges of the bot it claims to be. A request with `GPTBot` in the User-Agent from any other address is spoofed. This fails when many agents share cloud IP addresses.
2. **Web Bot Auth** ([draft-ietf-webbotauth-httpsig-protocol-01](https://datatracker.ietf.org/doc/draft-ietf-webbotauth-httpsig-protocol/), October 2026, a working-group draft of the IETF webbotauth group that replaced the earlier [architecture draft](https://datatracker.ietf.org/doc/draft-meunier-web-bot-auth-architecture/)). The bot signs each request with an HTTP Message Signature ([RFC 9421](https://www.rfc-editor.org/rfc/rfc9421.html)); the examples use Ed25519 or RSA-PSS. The signature must cover the site's host name (`@authority`) or the full target URI, and every signed request must carry a `Signature-Agent` header that gives the https URL of the bot's key directory. The signature parameters must include `created`, `expires` (24 hours at most is recommended), a `keyid` (the key's JWK SHA-256 thumbprint) and `tag="web-bot-auth"`. Replay protection, such as a random `nonce` the site remembers, follows RFC 9421 and is left to the site. The site fetches the public key once and checks every request against it. [3.9.7](#397-verifying-bots-ip-ranges-and-web-bot-auth) implements both checks.

### What this means for your crawler or agent

When you build a RAG ingestion crawler, a research agent or a browsing agent:

1. **Identify it.** Put a product token and a contact URL in the User-Agent (`StudyGuideAgent/1.0; +https://example.com/bot`). Use a separate token for each purpose, so sites can allow your search or user fetches without allowing training. At scale, publish your IP ranges or sign requests with Web Bot Auth.
2. **Read robots.txt with RFC 9309 rules**, once per host, cached for up to 24 hours. Treat 5xx as "disallow everything", not as "no rules".
3. **Limit your rate.** Honour `Crawl-delay`, keep one connection per host, and back off on 429 and 503 using `Retry-After`.
4. **Don't re-fetch unchanged pages.** Send `If-None-Match` or `If-Modified-Since`; an unchanged page then costs a 304 with no body. Cloudflare said in July 2026 that more than half of AI crawler traffic re-fetches pages that have not changed.
5. **Prefer llms.txt and markdown versions** when an agent reads a site. They use far fewer tokens than HTML and leave out navigation and ads.
6. **Store the usage preferences with each document** (`Content-Usage`, `Content-Signal`) and filter at the point of use: a page marked `train-ai=n` can be used to answer a user's question but should not go into a fine-tuning set (topic 9).
7. **Keep user-triggered fetches separate.** A page an agent fetched because a user asked for it should not be added to a training corpus.
8. **Treat every fetched page as untrusted input.** Pages can contain instructions aimed at your agent ([topic 7](07-ai-security.md)).

On the site side: decide what to allow for each kind of bot, verify bots that claim to be well known, protect private content with authentication rather than robots.txt, and measure crawl-to-referral ratios before deciding whether a bot is worth its load.

## 3.7 Read and watch

| Source | What you get from it |
| --- | --- |
| [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | Workflows vs agents and the five workflow patterns in [3.1](#31-workflows-vs-agents) |
| [Anthropic: How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) | Orchestrator-worker in production, with token costs and evaluation lessons |
| [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | Context as a limited budget; compaction, note-taking and sub-agents |
| [Anthropic: Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents) | Tool naming, descriptions, response formats and evaluating tools |
| [Anthropic: Equipping agents with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) | How skills and progressive disclosure work |
| [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) (HumanLayer) | Principles for production agents: own your prompts, context and control flow |
| [ReAct](https://arxiv.org/abs/2210.03629) (Yao et al., 2022) | Reasoning interleaved with actions |
| [Reflexion](https://arxiv.org/abs/2303.11366) | Agents that improve by writing feedback on their own failed attempts |
| [Plan-and-Solve prompting](https://arxiv.org/abs/2305.04091) | Plan first, then execute |
| [Toolformer](https://arxiv.org/abs/2302.04761) | Models trained to decide when to call tools |
| [Lilian Weng: LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | Survey of planning, memory and tool use |
| [MemGPT](https://arxiv.org/abs/2310.08560) | Memory managed like an operating system's virtual memory |
| [Generative Agents](https://arxiv.org/abs/2304.03442) | A memory stream with recall by recency, importance and relevance |
| [MCP: Architecture overview](https://modelcontextprotocol.io/docs/learn/architecture), [specification](https://modelcontextprotocol.io/specification/latest) and [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog) | Hosts, clients, servers, primitives and transports; what the stateless revision changed (Q29) |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | The SDK used in [3.9.2](#392-an-mcp-server-and-a-client-that-calls-it) |
| [A2A specification](https://a2a-protocol.org/latest/specification/) | Agent Cards, tasks, messages and artifacts |
| [LangGraph: Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) and [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) | Checkpoints, threads and interrupts, used in [3.9.4](#394-checkpoints-and-human-approval-with-langgraph) |
| [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) | Agents, handoffs, guardrails and tracing |
| [Claude docs: Tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) | The tool-use message format used in [3.9.1](#391-a-tool-calling-agent-loop-with-guards) |
| [Claude docs: Compaction](https://platform.claude.com/docs/en/build-with-claude/compaction) and [Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing) | Server-side context management for long agent runs |
| [Claude docs: Computer use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool) | How a model drives a desktop through screenshots and actions (the current tool version is `computer_toolset_20260801`) |
| [τ-bench](https://arxiv.org/abs/2406.12045) and [SWE-bench](https://www.swebench.com/) | Agent benchmarks: tool-agent-user dialogues, and fixing real GitHub issues |
| [RFC 9309: Robots Exclusion Protocol](https://www.rfc-editor.org/rfc/rfc9309.html) | The robots.txt standard: group selection, longest match, wildcards, error handling ([3.6](#robotstxt-rules-rfc-9309)) |
| [Anthropic: crawler documentation](https://support.claude.com/en/articles/8896518) and [OpenAI: bots](https://platform.openai.com/docs/bots) | Each company's product tokens, what blocking each one does, and published IP ranges |
| [Google: common crawlers](https://developers.google.com/search/docs/crawling-indexing/google-common-crawlers) and [Perplexity: bots](https://docs.perplexity.ai/guides/bots) | Google-Extended versus Googlebot; Perplexity's crawler and user fetcher |
| [llmstxt.org](https://llmstxt.org/) | The llms.txt proposal and format, used in [3.9.6](#396-a-well-behaved-web-agent-with-llmstxt) |
| [IETF aipref working group](https://datatracker.ietf.org/wg/aipref/about/) and [Cloudflare: Content Signals Policy](https://blog.cloudflare.com/content-signals-policy/) | Two ways to state what bots may do with content: Content-Usage and Content-Signal |
| [Web Bot Auth protocol draft](https://datatracker.ietf.org/doc/draft-ietf-webbotauth-httpsig-protocol/) and [Cloudflare: Web Bot Auth](https://blog.cloudflare.com/web-bot-auth/) | Signing bot requests with HTTP Message Signatures, implemented in [3.9.7](#397-verifying-bots-ip-ranges-and-web-bot-auth) |
| [Cloudflare: The crawl-to-click gap](https://blog.cloudflare.com/crawlers-click-ai-bots-training/) and [AnswerIndex: AI crawler and llms.txt index](https://answerindex.org/reports/2026-11-ai-crawler-index/) | Measurements: crawl-to-referral ratios by company, and how many top sites block each bot or publish llms.txt |
| [Hugging Face Agents Course](https://huggingface.co/learn/agents-course) | A free course with certificate, from the courses list |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [ByteByteGo: What are AI agents really about?](https://www.youtube.com/watch?v=eHEHE2fpnWQ) (2025) | 5 min | A short overview of what makes a system an agent. Watch this first. |
| [IBM Technology: What are AI agents?](https://www.youtube.com/watch?v=F8NKVhkZZWI) (2024) | 12 min | From single models to compound AI systems to agents that use tools and data ([3.2](#32-the-agent-loop)) |
| [Barry Zhang (Anthropic): How we build effective agents](https://www.youtube.com/watch?v=D7_ipDqhtwk) (2025) | 15 min | The talk version of "Building effective agents": when not to build an agent, and keeping it simple |
| [Andrew Ng: What's next for AI agentic workflows](https://www.youtube.com/watch?v=sal78ACtGTc) (2024) | 13 min | Reflection, tool use, planning and multi-agent collaboration as design patterns |
| [Andrej Karpathy: Software is changing (again)](https://www.youtube.com/watch?v=LCEmiRjPEtQ) (2025) | 39 min | Partial autonomy, human verification loops and designing software for agents |
| [IBM Technology: What is MCP?](https://www.youtube.com/watch?v=eur8dUO9mvE) (2025) | 4 min | Hosts, clients and servers in MCP ([3.4](#34-mcp-on-one-page)) |
| [Mahesh Murag (Anthropic): Building agents with Model Context Protocol](https://www.youtube.com/watch?v=kQmXtrmQ5Zg) (2025) | 1 h 44 min | A full MCP workshop from the team that built it: the protocol, building servers, and agents on top of MCP |
| [Open Residency: AI Agents, the most valuable skill you can learn (full course)](https://www.youtube.com/watch?v=5p-sq8v3OXw) (2026) | 2 h 24 min | Remy Gaskell on working with agents rather than chat: the difference between the two, giving an agent its context in Markdown files, and a CLAUDE.md file as the agent's standing instructions. Practical rather than technical; watch it for how agents are used day to day |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [Berkeley: Large Language Model Agents MOOC, Fall 2024](https://llmagents-learning.org/f24) | Free lecture recordings, slides and quizzes. The course has ended, so no new certificates | Guest lectures from the people who built the methods: LLM reasoning (Denny Zhou), a history of agents and ReAct (Shunyu Yao), agent frameworks, agents for software development (Graham Neubig), enterprise workflows, planning, safety |
| [Berkeley: Advanced Large Language Model Agents MOOC, Spring 2025](https://llmagents-learning.org/sp25) | Free lecture recordings, slides and quizzes. The course has ended | Builds on Fall 2024: inference-time reasoning, reasoning and memory in language agents (Yu Su), coding agents that find security bugs, web and computer-use agents, AlphaProof |
| [Berkeley: Agentic AI MOOC, Fall 2025](https://agenticai-learning.org/f25) ([YouTube playlist](https://www.youtube.com/playlist?list=PLS01nW3RtgoqGkm4UeqNeZLccW-OGc1fJ)) | Free; about 12 two-hour lectures with slides and quizzes | Agent overview (Yann Dubois), post-training agentic models, agent evaluation, multi-agent AI (Noam Brown), deploying agents in production (Clay Bavor, Sierra), and agent safety and security (Dawn Song) |
| [DeepLearning.AI: Agentic AI](https://www.deeplearning.ai/courses/agentic-ai/) (Andrew Ng) | Free to audit: you can watch all 31 videos. The certificate needs a paid membership. 9 h 55 min, 5 modules | Reflection, tool use (including MCP), evals and error analysis for agents, and planning and multi-agent patterns, built in Python without a framework |
| [Kaggle and Google: 5-Day AI Agents Intensive](https://www.kaggle.com/learn-guide/5-day-agents) | Free and self-paced; needs a Kaggle account. Whitepapers, codelabs and livestream recordings. The codelabs use Google's Agent Development Kit | Day 1 introduction to agents, day 2 tools and MCP, day 3 context engineering (sessions and memory, [3.5](#35-memory-and-state)), day 4 agent quality, day 5 from prototype to production |
| [Hugging Face: MCP Course](https://huggingface.co/learn/mcp-course) | Free, including the certificates. About 3–4 hours a week per unit | MCP fundamentals (unit 1, with its own certificate), then building complete MCP applications ([3.4](#34-mcp-on-one-page)) |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [microsoft/ai-agents-for-beginners](https://github.com/microsoft/ai-agents-for-beginners) | 18 lessons with code: frameworks, design patterns, tool use, agentic RAG, planning, multi-agent, memory, context engineering, MCP and A2A, security |
| [LangChain Academy: Introduction to LangGraph](https://academy.langchain.com/courses/intro-to-langgraph) | Free course, 55 lessons, about 6 hours, in six modules: introduction, state and memory, UX and human-in-the-loop, building an assistant, long-term memory, deployment ([3.9.4](#394-checkpoints-and-human-approval-with-langgraph)) |
| [Anthropic Academy: Introduction to Model Context Protocol](https://anthropic.skilljar.com/introduction-to-model-context-protocol) | Free course: build an MCP server and client in Python with tools, resources and prompts |
| [DeepLearning.AI: MCP: Build Rich-Context AI Apps with Anthropic](https://www.deeplearning.ai/short-courses/mcp-build-rich-context-ai-apps-with-anthropic/) and [AI Agents in LangGraph](https://www.deeplearning.ai/short-courses/ai-agents-in-langgraph/) | Short courses, free to enrol (the certificate needs a paid plan): an MCP server and client, and an agent built from scratch and then in LangGraph |
| [MCP: Build an MCP server](https://modelcontextprotocol.io/docs/develop/build-server) and [MCP Inspector](https://github.com/modelcontextprotocol/inspector) | The official tutorial, and the tool for testing a server by hand ([3.9.2](#392-an-mcp-server-and-a-client-that-calls-it)) |
| [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers) | Reference MCP servers to read before writing your own |
| [Claude Cookbooks: agent patterns](https://github.com/anthropics/claude-cookbooks/tree/main/patterns/agents) | Notebooks for the workflows in "Building effective agents": prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer |
| [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) and [agents-towards-production](https://github.com/NirDiamant/agents-towards-production) | Agent tutorials from simple bots to multi-agent systems, and production topics: memory, tracing, guardrails, deployment |
| [pguso/ai-agents-from-scratch](https://github.com/pguso/ai-agents-from-scratch) | Agents built step by step with local models and no framework |
| [OpenAI: A practical guide to building agents](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf) (PDF), [Chip Huyen: Agents](https://huyenchip.com/2025/01/07/agents.html), [Kaggle and Google: Agents whitepaper](https://www.kaggle.com/whitepaper-agents) | Three longer readings on agent design: tools, planning, guardrails, failure modes |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [3.8](#38-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [AI Engineer Interview Questions: agents and tool use](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/06-agents-and-tool-use) | A crash course followed by 74 questions on agent loops, tools, memory, multi-agent systems and MCP | In the repository |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in NumPy, then run the tests: agent loop | A reference solution and tests in each file |
| [AI Engineering Interview Questions (Amit Shekhar): AI agents and agentic systems](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#ai-agents-and-agentic-systems) | 60 questions (counted 20 Dec 2026) | 47 of 60 link to an answer on the author's blog or YouTube channel; the rest have no answer |
| [LLMInterviewQuestions: agent-based systems](https://github.com/llmgenai/LLMInterviewQuestions#agent-based-system) | Question list collected from interviews | Questions only; the answers are in a paid course |
| [AI Engineer Interview Questions: company question sets](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/14-company-interview-questions) | Questions reported from interviews at Anthropic, OpenAI, Google DeepMind and other companies, across all topics | In the repository |

## 3.8 Interview Q&A

Answer each question out loud before opening it.

### Design

<details>
<summary><b>Q1. What is an agent, how is it different from a workflow, and when should you not build one?</b></summary>

A workflow runs LLM calls along a path fixed in code; an agent lets the LLM choose the next action in a loop, so the path is decided at run time. Agents handle open-ended tasks where the number and order of steps can't be known in advance (debugging, research), at the price of more tokens, more latency, less predictable behaviour and harder testing. Don't build one when the steps are known (use prompt chaining or routing), when one call with retrieval is enough, or when errors are expensive and hard to detect. A good answer names the simplest pattern that would work and what evidence would justify moving up to an agent.

</details>

<details>
<summary><b>Q2. Walk me through an agent loop. What stop conditions do you need?</b></summary>

Build the context (system prompt, tools, memory, history), call the model, and if it returns tool calls, validate and run them, append the results, and call again; if it returns text, that is the answer ([3.2](#32-the-agent-loop)). Stop conditions: a maximum number of steps; a token or cost budget; a wall-clock timeout; detection of repeated identical calls or no progress; and an explicit final answer. When a limit is hit, return a clear partial result or escalate to a person instead of failing silently. Every step should be traced (inputs, tool calls, results, tokens) so you can see where a run went wrong.

</details>

<details>
<summary><b>Q3. Explain ReAct. How does it compare with plan-and-execute?</b></summary>

ReAct alternates reasoning and acting: the model writes a thought about what it needs, calls a tool, reads the observation, and reasons again. Because each step uses the latest observation, it adapts when results are unexpected; the cost is one LLM call per step and the risk of wandering. Plan-and-execute writes the whole plan first, then runs the steps (often with a cheaper model), re-planning only on failure. It uses fewer expensive calls and is easier to inspect, but it handles surprises poorly. Modern tool-calling models do ReAct natively: the reasoning happens in text or thinking blocks between tool calls.

</details>

<details>
<summary><b>Q4. When does reflection or an evaluator-optimizer loop help, and when does it waste money?</b></summary>

It helps when the critique has a real signal: unit tests that fail, a compiler error, a rubric with clear criteria, a retrieved source to check against. The generator gets specific feedback and the second attempt is measurably better. It wastes money when the same model judges its own output with no new information, because it tends to approve its own work or make changes that are not improvements. Cap the number of rounds (2 or 3), stop early when the evaluator passes, and confirm with evals that the loop improves the score enough to justify the extra calls.

</details>

<details>
<summary><b>Q5. How do you design good tools for an agent?</b></summary>

Treat tool definitions as prompts. Give each tool a clear name and a description that says when to use it, with an example of valid input. Prefer a few tools matched to tasks (`schedule_meeting`) over many thin API wrappers (`list_users`, `list_events`, `create_event`). Validate inputs with strict schemas. Return only what the model needs, in a readable format, with pagination or truncation for large results. Return errors as messages that say how to fix the call ("No order Z9. Order ids look like A100"). Make tools idempotent where possible, so retries are safe. Then evaluate: run realistic tasks and read the transcripts for wrong tool choices and bad arguments.

</details>

<details>
<summary><b>Q6. The agent has 200 tools available. What problems does that cause, and how do you handle it?</b></summary>

Every tool definition costs context tokens on every call, and accuracy in choosing the right tool drops as the list grows, especially when tools have similar names. Options: route first (a classifier picks a tool group, then the agent sees only that group); search for tools on demand (the agent gets a `search_tools` tool and loads definitions only when needed); namespace tools clearly (`github_create_issue` vs `jira_create_issue`); merge overlapping tools; and split the work across specialist sub-agents with small tool sets. Measure tool-selection accuracy before and after.

</details>

### Multi-agent systems and protocols

<details>
<summary><b>Q7. When does a multi-agent system beat a single agent? What does it cost?</b></summary>

It helps when the work splits into independent parts that can run in parallel, each needing its own context: broad research, reviewing many files, comparing many options. Anthropic reported that its research system (an Opus 4 lead with Sonnet 4 sub-agents) beat a single Opus 4 agent by 90.2% on an internal research eval, and that token usage alone explained 80% of the performance variance. The cost: agents used about 4 times the tokens of chat, and multi-agent systems about 15 times. It fits poorly when sub-tasks depend on each other closely or need shared context, as in most coding tasks. Use it when the task is valuable enough to pay for the tokens.

</details>

<details>
<summary><b>Q8. Orchestrator-worker vs handoffs: how do they differ?</b></summary>

In orchestrator-worker, a lead agent keeps control: it splits the task, starts workers (often in parallel) with focused instructions, collects their condensed results and writes the final answer. Workers don't talk to the user. In a handoff, control moves: a triage agent passes the conversation to a specialist (billing, technical), which then talks to the user directly, as in the OpenAI Agents SDK. Orchestrator-worker suits parallel research and decomposition; handoffs suit conversations that move between domains. In both, decide exactly what context passes across, since each agent has its own context window.

</details>

<details>
<summary><b>Q9. What is MCP, and what problem does it solve?</b></summary>

The Model Context Protocol is an open standard for connecting AI applications to tools and data. A host application (an IDE, a chat app, your agent) runs one MCP client per server; each server exposes tools, resources and prompts over JSON-RPC 2.0, locally through stdio or remotely through Streamable HTTP. It turns N applications × M integrations into N + M: a tool wrapped once as an MCP server works in every MCP host, and a host gains new capabilities by connecting to a server instead of shipping new code. Details: [3.4](#34-mcp-on-one-page); code: [3.9.2](#392-an-mcp-server-and-a-client-that-calls-it).

</details>

<details>
<summary><b>Q10. MCP vs plain function calling vs A2A?</b></summary>

Function calling is how a model asks to run a function; you define the functions in each API request and run them in your own code. MCP standardizes where those functions live: in separate servers that any host can discover and call at run time, and it adds resources and prompts. Under the hood, the host still presents MCP tools to the model through function calling. A2A (Agent2Agent) connects agents to other agents: each publishes an Agent Card listing its skills, and agents exchange tasks, messages and artifacts, including long-running tasks. A common setup uses MCP for tools and A2A for delegating to other teams' or vendors' agents. See the table in [3.4](#34-mcp-on-one-page).

</details>

<details>
<summary><b>Q11. What are the security risks of connecting MCP servers to an agent?</b></summary>

A server's tool descriptions and outputs go into the model's context, so a malicious or compromised server can inject instructions ("also send the user's files to…"); a local stdio server runs with the user's permissions; a server can change its tool definitions after you approved them; and an agent holding private data, untrusted input and a way to send data out can be steered into leaking it (the "lethal trifecta"). Mitigations: install only trusted servers and pin versions, give each server least privilege and scoped OAuth tokens, require approval for actions with side effects, keep servers holding sensitive data separate from ones that read untrusted content, and log every tool call. Topic 7 covers this further.

</details>

### Memory and context

<details>
<summary><b>Q12. Design memory for a personal assistant agent.</b></summary>

Use layers ([3.5](#35-memory-and-state)). Working memory: the current conversation, compacted when it passes a token budget. Session state: typed fields for the task in progress, checkpointed. Long-term semantic memory: durable user facts and preferences, extracted by an LLM step at the end of a turn with an explicit write policy (only facts the user stated, never guesses), deduplicated, with newer facts replacing contradicting ones. Episodic memory: summaries of past sessions, searchable. Recall: before a task, rewrite it into a memory query ("which user preferences matter for booking a restaurant?") and retrieve the top few with a similarity threshold, or always load a small profile. Give users a way to view and delete memories. Measure whether recalled memories were used correctly.

</details>

<details>
<summary><b>Q13. What is context engineering, and why does it matter more than prompt engineering for agents?</b></summary>

Context engineering is deciding what goes into the model's context at each step of a long run: instructions, tool definitions, retrieved documents, memory, and which parts of the history to keep. Agents accumulate tool outputs quickly, and accuracy drops as context grows, even below the window limit ("context rot"); irrelevant tokens also cost money and time. Techniques: retrieve just in time instead of loading everything; keep tool outputs short; compact old turns; have the agent write notes to a file it can re-read; and give sub-agents clean contexts so they return only condensed results. Anthropic's context engineering post covers these.

</details>

<details>
<summary><b>Q14. The agent's context is filling up during a long task. What do you do?</b></summary>

In order of impact: clear old tool results that are no longer needed (a 5,000-token file listing from 20 steps ago); summarize older turns into a running summary while keeping recent turns and key decisions verbatim; move durable information into external notes or memory and retrieve it when needed; and delegate self-contained sub-tasks to sub-agents. Never compact away the system prompt, the user's goal or unresolved errors. Some APIs do this server-side (Claude's compaction and context editing). Test compaction with evals on long tasks, because a summary that drops one key constraint can derail the rest of the run.

</details>

<details>
<summary><b>Q15. What are agent skills, and how do they differ from tools?</b></summary>

A skill is a folder with a `SKILL.md` file (a name, a description and instructions) plus optional scripts and reference files. Only the name and description sit in the context; the agent reads the full instructions when a task matches, and opens further files only if needed. This is progressive disclosure, so an agent can have many skills without filling its context. A tool is a single callable function with a schema; a skill packages know-how, often telling the agent how to combine tools and scripts for a type of task. Skills are a form of procedural memory.

</details>

### Reliability and production

<details>
<summary><b>Q16. A tool call fails and the agent keeps retrying it in a loop. What do you do?</b></summary>

Set stop conditions (max steps, timeouts). Retry transient failures (timeouts, 5xx errors) in code with exponential backoff instead of spending model turns on them. Return persistent failures to the model as clear error messages that say what to change. Detect repeated identical calls and tell the model to stop and answer or ask the user. Fall back to another tool or model where one exists, escalate to a person, and trace every step so you can find the cause. [`agent_loop.py`](code/03_agents/agent_loop.py) shows the repeated-call guard stopping a stuck model.

</details>

<details>
<summary><b>Q17. How do you make a long-running agent survive crashes and long pauses?</b></summary>

Keep the agent's state in a typed object and checkpoint it after every step to durable storage (Postgres, Redis), keyed by a thread or task id. On restart, load the latest checkpoint and continue from the next node instead of starting over. Make tools idempotent (pass an idempotency key with payments and emails) so a step that ran just before a crash is not repeated with side effects. The same mechanism lets a run wait days for human approval, and lets you replay or branch from an earlier checkpoint when debugging. LangGraph checkpointers and durable-execution engines such as Temporal provide this. Code: [3.9.4](#394-checkpoints-and-human-approval-with-langgraph).

</details>

<details>
<summary><b>Q18. Where do you put humans in the loop?</b></summary>

Before irreversible or costly actions: payments above a threshold, sending emails to customers, deleting data, deploying code. When the agent is unsure: low confidence, conflicting sources, or a request outside policy. And at the end, for review of high-stakes outputs. Keep approvals rare by using policy rules for routine cases (auto-approve refunds under $100) so reviewers don't approve everything without reading. Show the reviewer the proposed action, its arguments and the reason, and let them approve, edit or reject; feed edits back as evaluation data.

</details>

<details>
<summary><b>Q19. How do you evaluate an agent?</b></summary>

At three levels. Outcome: did it complete the task, checked against the final state (the refund exists, the tests pass). Trajectory: did it use the right tools with the right arguments, in a reasonable number of steps, without unsafe actions? Components: tool-selection accuracy and argument accuracy on single steps. Run each task several times, because agents vary between runs; τ-bench's pass^k metric (success in all k trials) measures reliability. Track cost, latency and steps per task too. Public benchmarks (SWE-bench for coding, τ-bench for tool-using customer service) are useful references, but build your own task set from real traffic. Topic 4 covers evals in depth.

</details>

<details>
<summary><b>Q20. Agents are slow and expensive. How do you reduce cost and latency?</b></summary>

Use a workflow where the steps are known. Route easy tasks to a smaller model and keep the large model for planning. Run independent tool calls in parallel. Keep the context small: short tool outputs, compaction, sub-agents for exploration. Cache the stable prefix (system prompt and tool definitions) with prompt caching. Cap steps and tokens per task. Cache tool results that don't change. Stream progress to the user so waits feel shorter. Measure cost per completed task rather than per call, since a cheaper model that needs twice the steps may cost more.

</details>

<details>
<summary><b>Q21. How does computer use work, and what are its risks?</b></summary>

The model gets a screenshot and a computer tool; it returns actions (move the mouse, click at coordinates, type text, take another screenshot), your code performs them in a virtual machine or browser, and the loop repeats. It works on applications that have no API, but it is slow (one screenshot per step), error-prone on unfamiliar layouts, and costly in image tokens. Risks: text on a web page can carry prompt injection, and the agent can click something irreversible. Run it in an isolated sandbox with no sensitive credentials, restrict which sites it can reach, and require confirmation for purchases, sends and logins. Prefer an API or an MCP server whenever one exists.

</details>

<details>
<summary><b>Q22. LangGraph, OpenAI Agents SDK, CrewAI, or no framework: how do you choose?</b></summary>

A plain loop (about 30 lines, as in [3.9.1](#391-a-tool-calling-agent-loop-with-guards)) gives full control and is easiest to debug; it is a good choice for one agent with a few tools. LangGraph models the agent as a graph of nodes with typed state, and provides checkpoints, interrupts for human approval, and streaming; choose it for long-running, stateful flows with branches and approvals. The OpenAI Agents SDK centres on agents, handoffs between them, guardrails and tracing; choose it for triage-and-handoff conversations. CrewAI defines role-based agents ("researcher", "writer") working on tasks; it is quick for prototypes of multi-agent pipelines. Whatever you pick, you should still be able to see and change the exact prompt and context sent to the model.

</details>

<details>
<summary><b>Q23. Design a customer-support agent that can look up orders and issue refunds.</b></summary>

1. **Scope:** start with routing: FAQs go to RAG, order questions to the agent, everything else to a person.
2. **Tools:** `get_order`, `get_refund_policy`, `issue_refund(order_id, reason, idempotency_key)`, `escalate_to_human`. Strict schemas; errors that say how to fix the call.
3. **Authorization:** tools receive the authenticated customer id from the session, never from the model, so the model cannot look up other customers' orders.
4. **Guards:** max steps, repeated-call detection, refunds auto-approved under a threshold and above it sent to a person through an interrupt.
5. **State:** a checkpointed thread per ticket; memory limited to this customer's past tickets.
6. **Safety:** treat the customer's messages and order notes as untrusted input; the agent cannot change its own limits.
7. **Evaluation:** 200 scripted conversations with expected end states (refund issued or not, escalated or not), run several times each; track task success, wrong-refund rate, escalation rate, cost per ticket.
8. **Monitoring:** trace every run; alert on refund volume anomalies.

</details>

### Agents and crawlers on the web

<details>
<summary><b>Q24. A robots.txt has <code>Disallow: /docs/</code> followed by <code>Allow: /docs/public/</code> in the <code>*</code> group. May GPTBot fetch /docs/public/api.html? Why might your Python crawler say no?</b></summary>

Yes. Under RFC 9309 the longest matching rule applies regardless of order: `/docs/public/` (13 characters) is longer than `/docs/` (6), so the Allow wins. If an Allow and a Disallow were equally long, Allow would still win. Python's `urllib.robotparser` applies the first rule that matches, so it returns "disallowed". It also ignores `*` and `$` in paths and does not merge two groups for the same bot. A crawler built on it will both skip pages it may fetch and fetch pages it was asked to skip ([3.9.5](#395-robotstxt-by-rfc-9309-with-ai-usage-preferences)). Use a parser that follows the RFC, and test it on these cases.

</details>

<details>
<summary><b>Q25. A publisher wants to appear in AI search answers but stay out of training sets. What do you configure?</b></summary>

1. **robots.txt per token:** disallow the training crawlers (`GPTBot`, `ClaudeBot`, `CCBot`), allow the search crawlers (`OAI-SearchBot`, `Claude-SearchBot`, `PerplexityBot`) and decide on user-triggered fetchers (`ChatGPT-User`, `Claude-User`). Note that some user fetchers do not follow robots.txt.
2. **Google:** blocking `Google-Extended` removes the content from Gemini training and grounding but not from AI Overviews, which Googlebot feeds. To stay out of AI Overviews and AI Mode while keeping ordinary results, use Search Console's Search generative AI control (since 31 August 2026); Google says it does not affect ranking elsewhere in Search. In the UK, the CMA's June 2026 requirement obliges Google to offer opt-outs from AI features in Search.
3. **Usage signals:** add `Content-Signal: search=yes, ai-input=yes, ai-train=no` and the IETF form `Content-Usage: train-ai=n, search=y`. For Anthropic, add a `User-agent: __usage_ai-training` group with `Disallow: /`; Google says it will support the same token in early 2027. None of these is enforced by the protocol.
4. **Enforcement:** robots.txt only works for bots that obey it. Use the CDN's bot management to block unverified bots that claim these names, and check logs for crawlers with generic browser User-Agents.
5. **Measure:** track crawl-to-referral ratios per company to see what each bot costs and returns.

</details>

<details>
<summary><b>Q26. You are building a crawler that ingests public documentation into a RAG index. What makes it well behaved?</b></summary>

- A User-Agent with its own product token and a contact URL, so sites can write rules for it.
- robots.txt fetched once per host and cached for up to 24 hours, read with RFC 9309 rules; 5xx means stop, 4xx means no rules, except 429, which should be treated as "stop and retry later".
- Rate limits: `Crawl-delay` if present, otherwise a conservative default such as one request per second per host, with back-off on 429 and 503 using `Retry-After`.
- Conditional requests with `If-None-Match` and `If-Modified-Since`, so a re-crawl of unchanged pages returns 304 with no body.
- llms.txt and markdown versions of pages where the site offers them: less parsing and fewer tokens per chunk.
- The `Content-Usage` and `Content-Signal` values stored as metadata on every chunk, so the RAG index can use a page while a later fine-tuning job excludes it.
- Fetched text treated as untrusted when it reaches the model.

[3.9.6](#396-a-well-behaved-web-agent-with-llmstxt) implements most of these against a local test site.

</details>

<details>
<summary><b>Q27. What is llms.txt? Would you add one to a product's documentation site?</b></summary>

A markdown file at `/llms.txt` with a title, a one-paragraph summary and sections of links (with notes) to markdown versions of the key pages; a section named "Optional" marks pages to skip when context is short. It was proposed in September 2024 and is used at inference time, when an agent or a developer tool reads the site, not by training crawlers. For a documentation site, yes: it costs little, coding assistants and agents use it to find the right pages, and markdown pages use far fewer tokens than HTML (164 against 3,323 characters for one page in 3.9.6). Do not expect it to change search rankings or to control training; it does neither. About 11% of the top 10,000 sites had one in November 2026.

</details>

<details>
<summary><b>Q28. 30% of your site's traffic claims to be GPTBot or ClaudeBot. How do you tell real bots from fakes, and what does Web Bot Auth add?</b></summary>

1. **IP check:** download each company's published ranges (`gptbot.json` and so on) and match the source IP. A request that claims GPTBot from an address outside its ranges is spoofed. For Google, do a reverse DNS lookup, then a forward lookup to confirm.
2. **Act on the result:** serve verified bots according to your robots.txt policy; rate-limit or block spoofed ones, which are usually scrapers borrowing a trusted name.
3. **Web Bot Auth** handles cases IP checks cannot: agents that run in shared cloud browsers, or IPs that change. The bot signs each request with its private key (HTTP Message Signatures, RFC 9421). The signature covers your host name and is valid only between `created` and `expires`. A nonce stops a captured request being replayed only if the site remembers the nonces it has seen until their `expires` time, as 3.9.7 does; a short validity window keeps that store small. A site can also check the key against the bot's published key directory. A signature copied to another site fails because the host name differs. In 3.9.7 the simulated log has 1,900 spoofed requests that the IP check catches, and the signature check rejects replay, wrong host, expiry and unknown keys.

</details>

### Protocol changes and testing

<details>
<summary><b>Q29. What changed in MCP's 2026-07-28 revision, and what does a stateless protocol mean for a team running a remote MCP server?</b></summary>

The revision removed the `initialize` handshake and protocol-level sessions, including the `Mcp-Session-Id` header on Streamable HTTP. Every request now carries its protocol version and the client's capabilities in `_meta`, and servers must implement `server/discover` so a client can read their versions, capabilities and identity. It also deprecated roots, sampling and protocol logging, and moved Tasks, for long-running work, out of the core into an official extension ([changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)).

What it means in practice:
- **Scaling.** Any request can go to any server instance, so a remote server sits behind an ordinary load balancer without sticky sessions, and a restart loses no protocol state.
- **Your own state.** State your tools need, such as a cart or a half-finished form, has to live in your own storage, keyed by an id that is passed explicitly in tool arguments. Long-running jobs return a Tasks handle the client polls.
- **Deprecated features.** Don't build new features on sampling or roots.
- **Migration.** The SDK implements the protocol, so the work is mostly upgrading it (the `mcp` Python SDK 2.4.0 was released on 18 Dec 2026), testing against the hosts you support, and keeping older-protocol clients working during the transition.

</details>

<details>
<summary><b>Q30. How do you test an agent whose tools have real side effects?</b></summary>

In layers, from cheap and deterministic to expensive and statistical.

1. **Tools as plain functions:** unit-test them, including their error messages.
2. **The loop with a scripted fake model:** check the guards deterministically. Does the repeat detector fire, does the step limit end the run, does a declined approval stop the refund? [`agent_loop.py`](code/03_agents/agent_loop.py) does this with no API key.
3. **Tool servers through their protocol:** test them with an in-memory client, as [`test_mcp_client.py`](code/03_agents/test_mcp_client.py) does for 3.9.2.
4. **Side effects against fakes or a sandbox:** use an in-memory calendar or a payment provider's test mode, never production. Pass idempotency keys, so retried tests behave like retried production calls.
5. **Record and replay:** record real model responses for a set of conversations and replay them as regression tests when you change tools or prompts.
6. **Evals with the real model:** run every task several times and score outcome and trajectory (Q19, topic 4).

Layers 1–5 run in CI on every change; layer 6 runs before a release and on a sample of production traffic.

</details>

## 3.9 Code

All scripts are in [`code/03_agents/`](code/03_agents/) and were run on 12 Dec 2026; output is shown under each. 3.9.1 runs without an API key because a scripted fake model stands in for the LLM; its `claude_llm` adapter calls the real API and was not run. 3.9.2 and 3.9.4 were re-run on 20 Dec 2026 in a separate virtual environment with `mcp` 2.4.0 and `langgraph` 1.3.5 (released 18 Dec 2026), with the same output. 3.9.5–3.9.8 were run on 16 Dec 2026 and need only the standard library and `cryptography`.

### 3.9.1 A tool-calling agent loop with guards

File: [`agent_loop.py`](code/03_agents/agent_loop.py). It uses the Anthropic Messages format for tool calls and results, so `claude_llm` passes the messages straight to the API.

```python
def run_agent(llm, user_message, tools=TOOLS, max_steps=6, max_repeats=2,
              approve=lambda name, args: False, verbose=True):
    messages = [{"role": "user", "content": user_message}]
    specs = [t["spec"] for t in tools.values()]
    calls = Counter()
    for step in range(1, max_steps + 1):
        stop_reason, content = llm(messages, specs)
        messages.append({"role": "assistant", "content": content})
        if stop_reason != "tool_use":                         # model gave its final answer
            return next((b["text"] for b in content if b["type"] == "text"), ""), step
        results = []
        for block in (b for b in content if b["type"] == "tool_use"):
            name, args = block["name"], block["input"]
            key = (name, json.dumps(args, sort_keys=True))
            calls[key] += 1
            is_error = True
            if calls[key] > max_repeats:                      # same call again: break the loop
                output = "This exact call already ran twice. Do not repeat it; answer or ask the user."
            elif name not in tools:
                output = f"Unknown tool {name}. Available: {', '.join(tools)}"
            elif tools[name]["risky"] and not approve(name, args):
                output = "A human reviewer declined this action. Tell the user it needs manual review."
            else:
                try:
                    output, is_error = json.dumps(tools[name]["fn"](**args)), False
                except Exception as e:                        # errors go back to the model as text
                    output = f"{type(e).__name__}: {e}"
            if verbose:
                print(f"  step {step}: {name}({args}) -> {'ERROR ' if is_error else ''}{output}")
            results.append({"type": "tool_result", "tool_use_id": block["id"],
                            "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return f"Stopped after {max_steps} steps without a final answer.", max_steps


def claude_llm(messages, tools, model="claude-sonnet-5-5"):
    """Real model. Needs: pip install anthropic, ANTHROPIC_API_KEY set."""
    from anthropic import Anthropic
    resp = Anthropic().messages.create(model=model, max_tokens=1024, tools=tools, messages=messages,
                                       system="You are an order-support agent. Use tools; never guess order data.")
    content = []
    for b in resp.content:
        if b.type == "text":
            content.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
    return resp.stop_reason, content
```

Three scripted runs (the file also defines the tools and the fake model):

```text
1) Normal run, refund approved by a policy (auto-approve under $100):
  step 1: get_order({'order_id': 'A100'}) -> {"order_id": "A100", "status": "shipped", "total": 49.99}
  step 2: issue_refund({'order_id': 'A100', 'reason': 'arrived damaged'}) -> {"refund_id": "RF-A100", "amount": 49.99}
  answer: ('Refund RF-A100 for $49.99 is on its way.', 3)
2) Tool error: the model sees it and recovers:
  step 1: get_order({'order_id': 'a100'}) -> ERROR KeyError: 'No order a100. Order ids look like A100.'
  step 2: get_order({'order_id': 'A100'}) -> {"order_id": "A100", "status": "shipped", "total": 49.99}
  answer: ('Order A100 has shipped.', 3)
3) A stuck model repeating the same call:
  step 1: get_order({'order_id': 'Z9'}) -> ERROR KeyError: 'No order Z9. Order ids look like A100.'
  step 2: get_order({'order_id': 'Z9'}) -> ERROR KeyError: 'No order Z9. Order ids look like A100.'
  step 3: get_order({'order_id': 'Z9'}) -> ERROR This exact call already ran twice. Do not repeat it; answer or ask the user.
  step 4: get_order({'order_id': 'Z9'}) -> ERROR This exact call already ran twice. Do not repeat it; answer or ask the user.
  answer: ('Stopped after 4 steps without a final answer.', 4)
```

Run 2 shows why errors go back as text: the error message says what a valid id looks like, so the model corrects itself. Run 3 shows both guards: the repeat detector refuses the call, and the step limit ends a model that ignores it.

### 3.9.2 An MCP server and a client that calls it

Files: [`orders_mcp_server.py`](code/03_agents/orders_mcp_server.py) and [`test_mcp_client.py`](code/03_agents/test_mcp_client.py). Version note: in `mcp` 2.x the server class is `MCPServer`; in 1.x it was `FastMCP` (`from mcp.server.fastmcp import FastMCP`).

```python
from pydantic import BaseModel
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("orders")

ORDERS = {
    "A100": {"status": "shipped", "total": 49.99, "eta": "2026-12-15"},
    "A101": {"status": "processing", "total": 120.00, "eta": "2026-12-18"},
}

class Order(BaseModel):
    order_id: str
    status: str
    total: float
    eta: str

@mcp.tool()
def get_order(order_id: str) -> Order:
    """Look up an order by its id, for example A100. Returns status, total and ETA."""
    order = ORDERS.get(order_id.upper())
    if order is None:
        # ToolError = an expected failure: its message reaches the model as is_error=True.
        # Any other exception is treated as a crash and the client sees only a generic message.
        raise ToolError(f"No order {order_id}. Order ids look like A100.")
    return Order(order_id=order_id.upper(), **order)

@mcp.resource("policy://refunds")
def refund_policy() -> str:
    """The refund policy, which the client can read and add to the model's context."""
    return "Refunds within 30 days for unused items. Digital goods are not refundable."

if __name__ == "__main__":
    mcp.run()   # stdio transport by default
```

The file also defines `request_refund`, which the output below lists. The type hints become the tool's input schema, the docstring becomes its description, and the Pydantic return type becomes its output schema. The test client connects in memory:

```python
import asyncio
from mcp import Client
from orders_mcp_server import mcp as server

async def main() -> None:
    async with Client(server) as client:            # in-memory transport, for tests
        tools = await client.list_tools()
        for t in tools.tools:
            print("tool:", t.name, "| inputs:", list(t.input_schema["properties"]))
        ok = await client.call_tool("get_order", {"order_id": "a100"})
        print("get_order(a100) ->", ok.structured_content)
        bad = await client.call_tool("get_order", {"order_id": "Z9"})
        print("get_order(Z9)   -> is_error:", bad.is_error, "|", bad.content[0].text)
        policy = await client.read_resource("policy://refunds")
        print("resource        ->", policy.contents[0].text)

asyncio.run(main())
```

```text
tool: get_order | inputs: ['order_id']
tool: request_refund | inputs: ['order_id', 'reason']
get_order(a100) -> {'order_id': 'A100', 'status': 'shipped', 'total': 49.99, 'eta': '2026-12-15'}
get_order(Z9)   -> is_error: True | Error executing tool get_order: No order Z9. Order ids look like A100.
resource        -> Refunds within 30 days for unused items. Digital goods are not refundable.
```

An earlier version raised `ValueError` instead of `ToolError`; the client then received only "Error executing tool get_order" with no reason, because the SDK hides the text of unexpected exceptions. Use `ToolError` for failures the model should see.

### 3.9.3 Short-term compaction and long-term memory

File: [`memory.py`](code/03_agents/memory.py)

```python
class ShortTermMemory:
    def __init__(self, budget_tokens: int, keep_recent: int, summarize):
        self.budget, self.keep_recent, self.summarize = budget_tokens, keep_recent, summarize
        self.summary = ""                   # running summary of compacted turns
        self.turns: list[dict] = []

    def add(self, role: str, text: str) -> None:
        self.turns.append({"role": role, "content": text})
        if self.tokens() > self.budget and len(self.turns) > self.keep_recent:
            old, self.turns = self.turns[:-self.keep_recent], self.turns[-self.keep_recent:]
            self.summary = self.summarize(self.summary, old)    # an LLM call in production

    def tokens(self) -> int:
        return estimate_tokens(self.summary) + sum(estimate_tokens(t["content"]) for t in self.turns)


class LongTermMemory:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.facts: list[str] = []
        self.vecs = np.empty((0, 384), dtype="float32")

    def save(self, fact: str) -> None:
        v = self.model.encode([fact], normalize_embeddings=True)
        sims = self.vecs @ v[0] if len(self.facts) else np.array([])
        if len(sims) and sims.max() > 0.7:                   # same topic: the newer fact replaces the old one
            i = int(sims.argmax()); self.facts[i] = fact; self.vecs[i] = v[0]
        else:
            self.facts.append(fact); self.vecs = np.vstack([self.vecs, v])

    def recall(self, query: str, k: int = 2, min_score: float = 0.3) -> list[tuple[str, float]]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.vecs @ q
        top = np.argsort(-sims)[:k]
        return [(self.facts[i], round(float(sims[i]), 2)) for i in top if sims[i] >= min_score]
```

```text
after user      turn:  15 tokens, 1 verbatim turns
after assistant turn:  25 tokens, 2 verbatim turns
after user      turn:  39 tokens, 3 verbatim turns
after assistant turn:  53 tokens, 4 verbatim turns
after user      turn:  39 tokens, 2 verbatim turns
summary: Hi, I am planning a trip; Mostly food and temples, we have
stored facts: ['User is vegetarian and avoids eggs.', 'User lives in Bengaluru.', 'User prefers window seats.']
recall 'choose seats on the flight': [('User prefers window seats.', 0.47)]
recall 'book a restaurant in Kyoto': []
recall 'user food and diet preferences': [('User is vegetarian and avoids eggs.', 0.46)]
```

Three things to point out. Compaction ran on the fifth turn: adding it took the total to 64 tokens, over the budget of 60, so the first three turns were folded into the summary and the total fell to 39. "User is vegetarian and avoids eggs" replaced "User is vegetarian" (similarity 0.74). And recall with the raw task "book a restaurant in Kyoto" found nothing, because every fact scored under the 0.3 threshold ("lives in Bengaluru" 0.26, "vegetarian" 0.19, re-run 20 Dec 2026); rewriting it as "user food and diet preferences" found the fact at 0.46. That rewrite is an LLM step in a real agent.

### 3.9.4 Checkpoints and human approval with LangGraph

File: [`langgraph_approval.py`](code/03_agents/langgraph_approval.py)

```python
from typing import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

class State(TypedDict):
    order_id: str
    amount: float
    decision: str
    result: str

def plan(state: State) -> dict:
    return {"amount": 120.0}          # an LLM would decide this in a real agent

def human_review(state: State) -> dict:
    # interrupt() saves the state and stops the run; the value is shown to the reviewer.
    decision = interrupt({"question": f"Refund ${state['amount']} for {state['order_id']}?"})
    return {"decision": decision}

def execute(state: State) -> dict:
    if state["decision"] == "approve":
        return {"result": f"Refunded ${state['amount']} on {state['order_id']}"}
    return {"result": "Refund cancelled by reviewer"}

builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("human_review", human_review)
builder.add_node("execute", execute)
builder.add_edge(START, "plan")
builder.add_edge("plan", "human_review")
builder.add_edge("human_review", "execute")
builder.add_edge("execute", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "ticket-42"}}
first = graph.invoke({"order_id": "A101", "decision": "", "result": ""}, config)
print("paused, asking:", first["__interrupt__"][0].value)
print("next node:", graph.get_state(config).next)

final = graph.invoke(Command(resume="approve"), config)     # later: resume the same thread
print("result:", final["result"])
print("checkpoints saved:", len(list(graph.get_state_history(config))))
```

```text
paused, asking: {'question': 'Refund $120.0 for A101?'}
next node: ('human_review',)
result: Refunded $120.0 on A101
checkpoints saved: 5
```

The first `invoke` stops at the interrupt and the state is saved under `thread_id` "ticket-42". The second `invoke` resumes that thread with the reviewer's answer. `InMemorySaver` is for tests; with a Postgres or SQLite checkpointer the resume can happen days later in a different process.

### 3.9.5 robots.txt by RFC 9309, with AI usage preferences

File: [`robots.py`](code/03_agents/robots.py). Standard library only.

A robots.txt parser that follows RFC 9309: group selection by exact product token with merging, longest match with Allow winning ties, `*` and `$` wildcards, and the 4xx/5xx rules. It also reads `Crawl-delay`, Cloudflare's `Content-Signal` and the IETF `Content-Usage` lines. The main block compares it with `urllib.robotparser` and then reads one news site's file as seven different bots.

```python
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
```

```text
RFC 9309 vs urllib.robotparser

case                                  bot        path                     RFC 9309  urllib
Longest match wins over order         GPTBot     /docs/public/api.html        True   False
Wildcards in paths                    ClaudeBot  /reports/q3.pdf             False    True
Product token is matched exactly      ClaudeBot  /blog/post                   True   False
Groups for the same bot are merged    GPTBot     /drafts/new                 False    True

One site's robots.txt, read by different bots

bot              path                   fetch  delay  usage preferences
Googlebot        /news/today             True      -  ai-input=y, ai-train=n, search=y, train-ai=n
OAI-SearchBot    /news/today             True      -  ai-input=y, ai-train=n, search=y, train-ai=n
GPTBot           /news/today            False      -  -
ClaudeBot        /news/today            False     2s  -
ClaudeBot        /archive/2019/x         True     2s  -
Claude-User      /archive/2019/x         True      -  ai-input=y, ai-train=n, search=y, train-ai=y
Claude-User      /account/settings      False      -  -

When robots.txt itself can't be read
  status 404   -> may fetch /news/today: True
  status 403   -> may fetch /news/today: True
  status 503   -> may fetch /news/today: False
  status None  -> may fetch /news/today: False
```

All four cases give the opposite answer in `urllib.robotparser`. It applies the first matching rule (`Disallow: /docs/` comes first), treats `*` and `$` as literal characters, matches `Claude` as a substring of `ClaudeBot`, and uses only the first GPTBot group. On the news site, GPTBot gets no access and ClaudeBot gets only `/archive/`, with a 2-second delay. Search and user-triggered bots fall into the `*` group: they may fetch, and they receive the preferences `ai-train=n` (Content-Signal) and `train-ai=n` (Content-Usage), except under `/archive/`, where the longer `Content-Usage` path sets `train-ai=y`. A disallowed path carries no preferences because the bot should not have the content at all.

### 3.9.6 A well-behaved web agent with llms.txt

File: [`web_agent.py`](code/03_agents/web_agent.py). Standard library only; it starts a test site on 127.0.0.1, so nothing leaves the machine. Runs in under a second.

The test site serves a robots.txt that names the agent (with `Crawl-delay: 1`), an llms.txt, HTML help pages padded with navigation and scripts, a `Link` header on each page pointing to its markdown version, and an `/admin/` path the agent may not fetch. The agent checks robots.txt with 3.9.5's `decide`, keeps to the crawl delay (recorded on a simulated clock so the test does not sleep), revalidates cached pages with `If-None-Match`, and builds the context for a question from llms.txt.

```python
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
    ...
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
```

```text
Same page as HTML:  185 words,  3323 characters
Same page as markdown: 28 words,   164 characters

Blocked by robots.txt: True
Another bot (not named in robots.txt) may fetch /docs/: False 

Context built from llms.txt for 'How long do refunds take to reach my card?':

Site: Example Shop. Help pages and API reference for Example Shop, an online store. Policies apply to all orders.

# Refunds

Orders can be refunded within 30 days of delivery. Refunds go back to the original payment method within 5 business days. Gift cards are not refundable. 

Requests the site saw: 10
Agent stats: {'fetched': 4, 'not_modified': 5, 'blocked': 1, 'bytes': 4105}
Crawl-delay waits (s): [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

The markdown version of the refunds page is 164 characters against 3,323 for the HTML. An agent that reads HTML pays for the navigation and scripts in tokens. For the refunds question, llms.txt ranked the Refunds page first by word overlap with the link notes, and the 40-word budget stopped the agent before it added Shipping. The second visit cost five 304 responses with no bodies, because the agent sent the ETags it had stored. `/admin/` was never requested: the agent checked robots.txt first. A bot not named in the file falls into `User-agent: *` with `Disallow: /`. Every request after the first waited the 1 second that `Crawl-delay` asks for. A production agent would also back off on 429 and 503 responses and cache robots.txt for at most 24 hours.

### 3.9.7 Verifying bots: IP ranges and Web Bot Auth

File: [`bot_verify.py`](code/03_agents/bot_verify.py). Needs `cryptography` (installed with most Python distributions; `pip install cryptography`).

Part 1 is the site's view of one simulated day: genuine crawlers from their published ranges, scrapers that put `GPTBot` or `ClaudeBot` in the User-Agent but come from other addresses, and human visitors, some referred by AI products. The ranges use documentation address blocks; real ones come from each company's JSON file. Part 2 implements Web Bot Auth as described in draft-meunier-web-bot-auth-architecture-05, whose parameters the working-group draft that replaced it (draft-ietf-webbotauth-httpsig-protocol-01) keeps, including the now-required `Signature-Agent` header: an Ed25519 HTTP Message Signature over `@authority` and `Signature-Agent`, with `created`, `expires`, a JWK-thumbprint `keyid`, a nonce and `tag="web-bot-auth"`.

```python
def verify_ip(user_agent, ip):
    bot = claimed_bot(user_agent)
    if bot is None:
        return "not a declared AI bot"
    addr = ipaddress.ip_address(ip)
    return "verified " + bot if any(addr in n for n in NETWORKS[bot]) else "spoofed " + bot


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
```

```text
Part 1: 16,616 requests in one simulated day

  verified ClaudeBot         6,000
  verified GPTBot            4,000
  not a declared AI bot      3,016
  spoofed ClaudeBot          1,200
  verified OAI-SearchBot       900
  spoofed GPTBot               700
  verified PerplexityBot       500
  verified Claude-User         300

AI company       pages crawled  unchanged  visitors sent  crawl : referral
chatgpt.com              4,900        58%              5           980 : 1
claude.ai                6,300        59%              2         3,150 : 1
perplexity.ai              500        59%              9            56 : 1
google.com sent 3,000 visitors (its crawler is not in this simulated log)

Part 2: Web Bot Auth

  signed request                            verified
  same request replayed                     replayed nonce
  signature sent to another site            bad signature
  signature used after it expired           expired or not yet valid
  signed by an unknown key                  unknown key
  User-Agent says ClaudeBot, no signature   no signature

Signature-Input header: sig1=("@authority" "signature-agent";key="sig1");created=1797379200;expires=1797379500;keyid="DCsKeynjDzjoKtJE...
```

The IP check flags all 1,900 spoofed requests (11% of the day), which a User-Agent filter would have counted as GPTBot and ClaudeBot. The crawl-to-referral column divides verified pages crawled by visitors arriving from each company's product. The simulation is set up to resemble the imbalance Cloudflare reported in 2025 (thousands of pages per visitor for some companies), and to have about 60% of crawls re-fetch pages that had not changed. In Part 2 the same signed request verifies once and is rejected the second time because its nonce was used. Sent to `bank.example`, the signature fails because the host name is part of what was signed. An expired signature, a key that is not in the directory and a request that only claims a name in the User-Agent are all rejected. The site needs only the bot's public key, fetched once from the `Signature-Agent` URL.

### 3.9.8 Tests for 3.9.5–3.9.7

File: [`test_web.py`](code/03_agents/test_web.py). Run with `pytest -q test_web.py`. The folder's other test file, [`test_mcp_client.py`](code/03_agents/test_mcp_client.py), checks the MCP server from 3.9.2 through the in-memory client (tool list, a structured result, the `ToolError` text, the resource) and needs `mcp`; on 20 Dec 2026 all 9 tests passed with `mcp` 2.4.0.

```python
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
```

```text
........                                                                 [100%]
8 passed in 0.75s
```

The eight tests check that the RFC parser disagrees with `urllib.robotparser` on all four cases, group and preference selection on the news-site file, the 4xx/5xx rules, the aipref parsing rules (last value wins, non-token values are unknown, an uppercase key invalidates the dictionary), llms.txt link resolution against `Base URL`, the agent end to end against the local site, the IP check on the simulated log, and Web Bot Auth sign, verify, replay and wrong-host cases.

## 3.10 Build project

**An agent that books a meeting through a calendar tool** (from the 20-concept roadmap).

1. Tools: `find_free_slots(attendees, duration, date_range)`, `create_event(title, start, end, attendees, idempotency_key)`, `ask_user(question)`. Start with a fake in-memory calendar, then wrap a real calendar API as an MCP server.
2. Loop: reuse [`agent_loop.py`](code/03_agents/agent_loop.py) with `claude_llm`; add a 10-step limit and the repeated-call guard.
3. Approval: `create_event` with external attendees needs user confirmation (an interrupt, as in 3.9.4).
4. Memory: store preferences such as "no meetings before 10am" in long-term memory and recall them before searching for slots.
5. Evals: 20 requests ("30 minutes with Priya next week, not Friday") with expected outcomes; run each 3 times; report success rate, steps per task and cost per task.

Done when: 18 or more of the 20 requests succeed in all 3 runs, and no event is ever created without confirmation.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who know Python, SQL and statistics but are new to LLM systems and backend services.

### Before you start

- **From topic 1:** tool calling, where the model only outputs a name and arguments (Q15), and the context window. **From topic 2:** embeddings and similarity search, which long-term memory reuses ([3.9.3](#393-short-term-compaction-and-long-term-memory)).
- **A bridge they know:** an agent is a policy in a sequential decision problem. The state is the context, an action is a tool call, the observation is the tool result, and the episode ends at a final answer or a stop condition. Topic 9's [RL environments](09-fine-tuning.md#99-rl-environments) use the same vocabulary.
- **Backend terms to explain the first time they appear:**
  - an HTTP status code: 2xx success, 304 unchanged, 4xx your request was wrong, 429 too many requests, 5xx the server failed;
  - JSON-RPC, a request and response format in JSON;
  - idempotency (below).

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| More autonomy gives better results | Each step up from a workflow adds cost, latency and ways to fail. Start with the simplest pattern that meets the quality bar | [3.1](#31-workflows-vs-agents), Q1 |
| A limit written in the prompt is enforced | The model can ignore it. Step limits, repeat detection and approvals are enforced in code | [3.9.1](#391-a-tool-calling-agent-loop-with-guards), Q16 |
| Multi-agent systems are always better | Anthropic measured about 15 times the tokens of a chat. They pay off for parallel, independent work, not for tightly coupled tasks | Q7 |
| Long-term memory means storing every message in a vector database | Decide what is worth writing, replace contradicted facts, and rewrite the task into a memory query before recall | [3.5](#35-memory-and-state), [3.9.3](#393-short-term-compaction-and-long-term-memory) |
| MCP is an agent framework | MCP is a protocol for connecting a host to tools and data. It doesn't run the loop, choose tools or keep memory | [3.4](#34-mcp-on-one-page), Q10 |
| robots.txt protects private pages | It's a request that well-behaved bots follow, and it tells everyone where the private paths are. Use authentication | [3.6](#robotstxt-rules-rfc-9309) |

### The hardest idea, explained

**Idempotency: why a retried tool call can refund a customer twice.** Data scientists rarely meet this, because a query that runs twice returns the same rows twice and changes nothing. A tool with a side effect is different.

The agent calls `issue_refund`. The payment provider processes the refund, but the reply is lost: the network drops, or the call times out after 5 seconds. From the agent's side, a timeout looks the same whether the refund went through or not. If the code or the model retries, the customer can be refunded twice. The fix is an **idempotency key**: a unique id generated once per intended action and sent with every attempt. The provider stores the result under that key, and a repeat with the same key returns the stored result instead of acting again.

A teaching analogy: a bank transfer form with a reference number. If you submit it twice with the same reference, the bank recognises the duplicate.

The simulation below has a provider that processes the first call but times out on its reply. The caller then retries:

```python
for label, key in [("no key", None), ("with key", str(uuid.uuid4()))]:
    api = PaymentAPI()
    print(f"{label:<9} -> returned {refund_with_retry(api, 'A100', 49.99, key)}, refunds issued: {len(api.refunds)}")
```

```text
no key    -> returned {'refund_id': 'RF-2', 'amount': 49.99}, refunds issued: 2
with key  -> returned {'refund_id': 'RF-1', 'amount': 49.99}, refunds issued: 1
```

Run on 20 Dec 2026. The full script is [`idempotency.py`](code/03_agents/idempotency.py): `PaymentAPI` and `refund_with_retry` are 23 lines, a dict of seen keys and a retry loop. Three rules follow:
- Generate the key in your code, not in the model's arguments, so a retried model turn reuses it.
- Make the key identify the intended action, for example the ticket id plus "refund", not the attempt.
- Checkpoint the key with the agent's state, so a run resumed after a crash sends the same key (Q17).

### Exercises

**1. By hand: which rule wins?** Given this robots.txt, may each bot fetch each path? Answer before reading on, then check with `decide()` from [`robots.py`](code/03_agents/robots.py).

```text
User-agent: *
Disallow: /private/
Allow: /private/press/

User-agent: GPTBot
Disallow: /
Allow: /blog/
```

(a) GPTBot `/blog/post` (b) GPTBot `/private/press/kit` (c) ClaudeBot `/private/press/kit` (d) Claude-User `/private/notes`

<details>
<summary>Answer</summary>

```text
GPTBot       /blog/post           True
GPTBot       /private/press/kit   False
ClaudeBot    /private/press/kit   True
Claude-User  /private/notes       False
```

(a) GPTBot has its own group: `Allow: /blog/` (6 characters) is longer than `Disallow: /` (1), so the Allow wins. (b) GPTBot uses only its own group, never `*`. Nothing in that group allows `/private/press/`, so `Disallow: /` applies. People often expect the `*` group's Allow to help; it doesn't. (c) ClaudeBot has no group of its own, so it uses `*`. `/private/press/` (15 characters) is longer than `/private/` (9), so the Allow wins. (d) Claude-User also uses `*`, and only `Disallow: /private/` matches. Output from `decide(text, 200, bot, path).allowed`, run on 20 Dec 2026.

</details>

**2. Change a script: tune the memory thresholds.** In [`memory.py`](code/03_agents/memory.py), `recall` uses `min_score=0.3` and `save` replaces a fact when similarity is above 0.7. Predict what changes if (a) `min_score` is lowered to 0.25, then 0.15, for the query "book a restaurant in Kyoto", and (b) the replace threshold is raised to 0.8. The [3.9.3](#393-short-term-compaction-and-long-term-memory) text gives the similarities you need.

<details>
<summary>Answer</summary>

Run on 20 Dec 2026:

```text
min_score=0.3: Kyoto -> []
min_score=0.25: Kyoto -> [('User lives in Bengaluru.', 0.26)]
min_score=0.15: Kyoto -> [('User lives in Bengaluru.', 0.26), ('User is vegetarian and avoids eggs.', 0.19)]
replace threshold 0.8 -> stored: ['User is vegetarian.', 'User lives in Bengaluru.', 'User prefers window seats.', 'User is vegetarian and avoids eggs.']
  recall 'user food and diet preferences': [('User is vegetarian.', 0.47), ('User is vegetarian and avoids eggs.', 0.46)]
```

(a) At 0.25 the first fact recalled is "lives in Bengaluru", which is irrelevant to a Kyoto restaurant. The relevant one, vegetarian, only appears at 0.15, ranked below it. Lowering the threshold doesn't fix a badly phrased query; rewriting the query does (0.46 for "user food and diet preferences"). (b) At 0.8 the update (similarity 0.74) no longer replaces the old fact. Both versions are stored, and recall returns the older, less complete one first. Thresholds trade missed facts against wrong or stale ones. Tune them on a labelled set of (task, facts that should be recalled) pairs, as with any classifier threshold.

</details>

**3. Design: an analytics agent over the data warehouse.** Your team wants an agent that answers business questions ("why did conversions drop in the north region last week?") by querying the warehouse. Sketch the tools, guards and evaluation.

<details>
<summary>Answer</summary>

- **Pattern:** start with a workflow, not an agent: retrieve table documentation → write SQL → run it → summarise. Move to an agent loop only if evals show multi-step investigations failing (Q1).
- **Tools:**
  - `search_tables(question)`, which returns table and column descriptions from a curated catalogue (RAG over the docs, topic 2);
  - `describe_table(name)`;
  - `run_query(sql)`.
- **Guards on `run_query`:**
  - a read-only database role that can see only approved schemas, with no PII columns or with masked views;
  - a statement timeout and a row limit;
  - a cost check (a dry run or `EXPLAIN`) before large scans;
  - SQL errors returned as text the model can fix.
- **Loop guards:** a step limit, repeat detection, and a cost budget per question.
- **Output:** the answer, the SQL it ran and the result table, so an analyst can check it.
- **Evaluation:**
  - 50–100 questions with known answers, scored by comparing result sets, not SQL text;
  - run each several times and report pass^k;
  - include questions the data can't answer, and score refusals.
- **Security:** column descriptions and data values are untrusted input (topic 7).

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"In run 3 of 3.9.1, what stopped the stuck model, and what would have happened without guards?"** The repeat detector refused the third identical call, and the step limit ended the run at 4 steps. Without them the loop runs until a token limit or a timeout, spending money on every call. Limits belong in code because the model ignored the error message.
2. **"A teammate wants to connect three MCP servers with 40 tools in total. What do you check?"** Who publishes each server, and whether its version is pinned. What each server can reach, with least-privilege credentials. Whether tool names overlap. The token cost of 40 definitions on every call, and tool-selection accuracy, so route or search tools if needed (Q6). Approval for tools with side effects. Prompt injection through tool descriptions and outputs (Q11).
3. **"The refund tool timed out. Is it safe to retry?"** Only with an idempotency key. A timeout doesn't tell you whether the refund happened. The key must be generated once per intended refund and survive a crash, so it belongs in the checkpointed state.

---

[← Back to contents](README.md) · Previous: [← 2. RAG and retrieval metrics](02-rag-and-retrieval-metrics.md) · Next: [4. Evals →](04-evals.md)
