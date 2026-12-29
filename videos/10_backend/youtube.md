# YouTube text

**Title:** Backend for AI Engineers: APIs, Postgres, Caching, Queues, and Streaming

**Description:**

What happens between a click on "Pay" and the answer? This lesson follows one request through an online shop. You see how a clear API looks, why the same payment can arrive twice and how a unique key stops it, how login tokens work, what a database index does and what it costs, how sales get lost when many people write at once, when a cache helps, how to move slow work into the background, how to limit and spread requests, how to stream the answer of a language model, and how to change the program and the database while the shop is open.

It helps to know lesson 1 (how a language model works). Lesson 8 (deployment) continues with running models in production.

Lesson 10 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 From click to answer
1:50 A clear API
4:33 The same request twice
7:12 Who are you, and what may you do?
10:29 Finding data fast
14:19 Many people write at once
16:40 Caching
19:16 Work in the background
22:45 Limits and load
26:12 Streaming
28:28 Shipping it, and watching it
31:12 One bad Monday, and a recap

The database, cache and streaming tests were made for this lesson on one laptop (Apple M3, 8 GB) with Postgres 18, Redis and FastAPI, all on the same computer. In a real system, the network adds time to every query, so your numbers will be different. The language model in the streaming tests is simulated. The cache hit rates, the job queue with crashes, the load balancing and the token bucket are simulations or calculations. The shop, its prices and its customers are invented.

Sources:
HTTP methods and status codes (RFC 9110): https://www.rfc-editor.org/rfc/rfc9110
Idempotent requests (Stripe): https://docs.stripe.com/api/idempotent_requests
Webhooks and signatures (Stripe): https://docs.stripe.com/webhooks
Password storage (OWASP): https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html
API Security Top 10, number 1 (OWASP): https://owasp.org/API-Security/editions/2023/en/0xa1-broken-object-level-authorization/
JSON Web Token (RFC 7519): https://www.rfc-editor.org/rfc/rfc7519
JSON Web Token best practices (RFC 8725): https://www.rfc-editor.org/rfc/rfc8725
Multicolumn indexes (Postgres): https://www.postgresql.org/docs/18/indexes-multicolumn.html
Transaction isolation (Postgres): https://www.postgresql.org/docs/18/transaction-iso.html
SKIP LOCKED (Postgres): https://www.postgresql.org/docs/18/sql-select.html
CREATE INDEX CONCURRENTLY (Postgres): https://www.postgresql.org/docs/18/sql-createindex.html
Outbox pattern: https://microservices.io/patterns/data/transactional-outbox.html
Server-sent events (HTML standard): https://html.spec.whatwg.org/multipage/server-sent-events.html
X-Accel-Buffering (nginx): https://nginx.org/en/docs/http/ngx_http_proxy_module.html
Async code in FastAPI: https://fastapi.tiangolo.com/async/

Voice: Kokoro (Apache 2.0). The narration is a synthetic voice.

**Tags:** backend, API design, idempotency, JWT, Postgres, database index, transactions, Redis, caching, job queue, SKIP LOCKED, webhooks, rate limiting, load balancing, server-sent events, AI engineering
