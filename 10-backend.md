# 10. Backend

An AI feature runs inside an ordinary web service. Users log in, call an API, wait for a slow model call or a streamed answer, and expect retries not to charge them twice. Interviews for AI engineering roles test this layer as much as the model layer: API design, authentication, databases and indexes, caching, queues and background jobs, webhooks, rate limits, retries and timeouts, streaming, load balancing, and how the service is built, deployed and monitored. This topic covers each one and builds a small notes API that uses all of them.

**[Study guide for this topic](study-guides/10-backend.md)** · [← Back to contents](README.md) · Previous: [← 9. Fine-tuning](09-fine-tuning.md) · Next: [11. Frameworks →](11-frameworks.md)

## Contents

- [10.1 The request path of an AI service](#101-the-request-path-of-an-ai-service)
- [10.2 Key concepts](#102-key-concepts)
- [10.3 API design](#103-api-design)
- [10.4 Authentication and authorization](#104-authentication-and-authorization)
- [10.5 Postgres, SQL and indexes](#105-postgres-sql-and-indexes)
- [10.6 Caching with Redis](#106-caching-with-redis)
- [10.7 Queues, background jobs and webhooks](#107-queues-background-jobs-and-webhooks)
- [10.8 Rate limits, timeouts, retries and load balancing](#108-rate-limits-timeouts-retries-and-load-balancing)
- [10.9 Streaming: SSE and WebSockets](#109-streaming-sse-and-websockets)
- [10.10 Docker, CI/CD, logs and metrics](#1010-docker-cicd-logs-and-metrics)
- [10.11 Read and watch](#1011-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [10.12 Interview Q&A](#1012-interview-qa)
  - [API design](#api-design)
  - [Auth](#auth)
  - [Data](#data)
  - [Async work](#async-work)
  - [Reliability and operations](#reliability-and-operations)
  - [Data-heavy endpoints and schema changes](#data-heavy-endpoints-and-schema-changes)
- [10.13 Code](#1013-code)
  - [10.13.1 Notes API](#10131-notes-api)
  - [10.13.2 API tests](#10132-api-tests)
  - [10.13.3 Indexes, pagination and transactions](#10133-indexes-pagination-and-transactions)
  - [10.13.4 Job queue and webhooks](#10134-job-queue-and-webhooks)
  - [10.13.5 Load-balancing policies](#10135-load-balancing-policies)
  - [10.13.6 Dockerfile and CI workflow](#10136-dockerfile-and-ci-workflow)
- [10.14 Build project](#1014-build-project)
- [Teaching notes](#teaching-notes)

## 10.1 The request path of an AI service

```mermaid
flowchart LR
    C[Client] --> LB[Load balancer / TLS]
    LB --> API1[API instance]
    LB --> API2[API instance]
    API1 --> AUTH{Auth + rate limit}
    AUTH --> CACHE[(Redis cache)]
    AUTH --> DB[(Postgres)]
    AUTH -->|short call, streamed| LLM[Model API / vLLM]
    AUTH -->|long job| Q[[Queue]]
    Q --> W[Workers]
    W --> LLM
    W --> DB
    W -->|webhook| EXT[Customer system]
```

A request passes through a load balancer to one of several identical API instances. The instance checks the token and the user's rate limit, reads from the cache or the database, and then either calls the model and streams the answer back, or puts a job on a queue and returns `202 Accepted` with a job id. Workers process jobs, write results to the database, and notify other systems with webhooks.

Model calls change the usual numbers. A typical API call finishes in tens of milliseconds; a model call takes 1–60 seconds, costs money per token, and fails more often (rate limits, overloaded providers). That makes timeouts, retries, idempotency, streaming, background jobs and per-user limits more important than in a CRUD service.

## 10.2 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| REST resource design | Nouns as URLs (`/notes/42`), HTTP methods as verbs | Status codes, plural nouns, nesting depth |
| Idempotent methods | Repeating the request has the same effect as sending it once | GET, PUT, DELETE are; POST and PATCH are not |
| Idempotency key | Client-sent id that lets the server return the first result for a retried POST | Storage, expiry, same key with a different body |
| Pagination | Returning a list in pages | OFFSET vs keyset (cursor) pagination |
| Optimistic concurrency | Writes carry the version they read; the server rejects stale ones | ETag, If-Match, 412 |
| API versioning | Keeping old clients working while the API changes | URL vs header versioning, additive changes |
| Authentication vs authorization | Who you are vs what you may do | 401 vs 403, object-level checks |
| JWT | Signed token holding claims (`sub`, `exp`) | Signature check, `alg` pinning, expiry, revocation |
| OAuth 2.0 / OIDC | Delegated authorization; OIDC adds identity on top | Authorization code flow with PKCE, scopes |
| Password storage | Slow salted hash (Argon2id, scrypt, bcrypt) | Never plain SHA-256; parameters stored with the hash |
| Transactions and ACID | A group of statements that all apply or none do | Isolation levels, lost updates |
| Isolation levels | How much concurrent transactions see of each other | Postgres default is Read Committed |
| B-tree index | Sorted structure that turns a scan into a seek | Composite index column order, write cost |
| Query plan | How the database runs a query (`EXPLAIN`) | Seq scan vs index scan, sorting |
| N+1 queries | One query for a list plus one per row | JOINs, batch loading |
| Cache-aside | Read cache, on miss read DB and fill cache; invalidate on write | TTL, stale reads, stampedes |
| Message queue | Durable buffer between producers and consumers | At-least-once delivery, ordering, dead letters |
| Background job | Work done outside the request | 202 + job id, polling or webhook |
| Webhook | HTTP callback to another system when an event happens | HMAC signatures, replay protection, retries |
| Rate limiting | Capping requests per client per time | Token bucket vs windows, 429 + Retry-After |
| Timeouts and retries | Bound waiting time; retry transient failures | Exponential backoff with jitter, retry budgets |
| Load balancing | Spreading requests across instances | Round robin, least connections, health checks |
| SSE vs WebSockets | One-way server stream over HTTP vs two-way socket | Token streaming, reconnects, proxies |
| Containers and CI/CD | Reproducible images; automated test, build, deploy | Layer caching, non-root, secrets |
| Logs, metrics and alerts | Structured events; numeric series; pages on symptoms | Request ids, histograms, SLO-based alerts |

## 10.3 API design

**Resources and methods.** Use plural nouns and let the method say what happens:

| Method and path | Meaning | Success | Idempotent |
| --- | --- | --- | --- |
| `POST /notes` | Create a note | 201 + body (and `Location`) | No (use an `Idempotency-Key`) |
| `GET /notes?limit=20&cursor=…` | List notes | 200 | Yes |
| `GET /notes/42` | Read one | 200 (+ `ETag`) | Yes |
| `PATCH /notes/42` | Change some fields | 200 | No |
| `PUT /notes/42` | Replace the whole note | 200 | Yes |
| `DELETE /notes/42` | Delete | 204 | Yes |
| `POST /notes/42/summaries` | Start a long model job | 202 + job id | No |

RFC 9110 defines GET, HEAD, OPTIONS, TRACE, PUT and DELETE as idempotent. Idempotent means the server state after N identical requests equals the state after one; the response can differ (a second DELETE may return 404).

**Status codes that come up in interviews.** 400 malformed request; 401 not authenticated (missing or bad token); 403 authenticated but not allowed; 404 not found, also used instead of 403 when revealing that a resource exists would leak information; 409 conflict with current state (duplicate email); 412 precondition failed (stale `If-Match`); 422 well-formed but invalid; 428 precondition required (RFC 6585: the server requires `If-Match`); 429 too many requests with `Retry-After`; 500 server bug; 502/503/504 an upstream or this service is failing or slow. Return errors in one shape; RFC 9457 "Problem Details" defines a standard JSON format (`type`, `title`, `status`, `detail`).

**Pagination.** `LIMIT 20 OFFSET 100000` makes the database read and discard 100,000 rows, and rows inserted between page loads shift the pages. Keyset (cursor) pagination continues after the last row seen: `WHERE (created_at, id) < (:last_created, :last_id) ORDER BY created_at DESC, id DESC LIMIT 20`, using an index on those columns. The `id` breaks ties so no row is skipped or repeated. In [10.13.3](#10133-indexes-pagination-and-transactions), page 5,001 took 0.381 ms with OFFSET and 0.005 ms with a cursor.

**Idempotency keys.** Networks drop responses, so clients retry. For a POST that creates something or charges money, the client sends `Idempotency-Key: <uuid>`. The server stores the key with a hash of the request and the response. A retry with the same key returns the stored response; the same key with a different body is an error. Stripe compares parameters in the same way and removes keys after at least 24 hours. The check, the write and the key record must be in one transaction, or two concurrent retries can both create the resource; [10.13.2](#10132-api-tests) tests this with 8 concurrent requests.

**Concurrency.** Two users edit the same note: both read version 3, both write, and the second write silently overwrites the first (a lost update). With optimistic concurrency the server returns `ETag: "3"`; the client sends `If-Match: "3"`; the server runs `UPDATE … WHERE id = ? AND version = 3` and returns 412 if no row matched.

**Versioning and change.** Prefer additive changes (new optional fields, new endpoints) that don't break old clients. For breaking changes, version in the URL (`/v2/`) or a header, run both versions for a deprecation period, and announce it with `Deprecation` and `Sunset` headers. Google's AIP guides and Microsoft's REST guidelines in [10.11](#1011-read-and-watch) are detailed references.

## 10.4 Authentication and authorization

**Sessions or tokens.** A server-side session stores state in a database or Redis and gives the browser an opaque cookie (`HttpOnly`, `Secure`, `SameSite`). It is easy to revoke. A JWT (RFC 7519) is a signed token containing claims such as `sub` (user id) and `exp` (expiry); any instance can verify it without a database lookup, but it can't be revoked before it expires unless you keep a deny list. The common design is a short-lived access token (5–15 minutes) plus a long-lived refresh token stored server-side, which can be revoked.

**JWT rules (RFC 8725).** Pin the algorithm on the server and reject `alg: none` and algorithm confusion (an HS256 token signed with an RSA public key used as the HMAC secret). Check `exp`, and `iss` and `aud` when several services share an issuer. Compare signatures in constant time. For HS256, use a random key of at least 32 bytes (RFC 7518): a short or guessable secret can be brute-forced offline from any one token. Don't put secrets in the payload: it is only base64-encoded, not encrypted. [10.13.1](#10131-notes-api) implements HS256 from scratch, refuses secrets shorter than 32 bytes, and the tests check it against PyJWT.

**OAuth 2.0 and OpenID Connect.** OAuth 2.0 (RFC 6749) lets a user grant an application limited access (scopes) to their data on another service without sharing a password. Web and mobile apps use the authorization code flow with PKCE: the app redirects to the provider, the user logs in and consents, the provider redirects back with a one-time code, and the app exchanges the code (plus the PKCE verifier) for tokens. Service-to-service calls use the client credentials flow. The implicit and password flows are removed in the OAuth 2.1 draft (version 18, December 2026, still not an RFC). OpenID Connect adds an ID token that says who the user is; "Log in with Google" is OIDC.

**Passwords.** Store a slow, salted hash. OWASP recommends Argon2id (at least 19 MiB memory, 2 iterations), or scrypt with N=2^17, r=8, p=1; bcrypt with work factor 10 or more only for legacy systems, and PBKDF2 where FIPS-140 compliance is required. Store the parameters with the hash so you can raise them later. A login for an unknown email should do the same work as a wrong password, so response time doesn't reveal which emails exist; the notes API checks a dummy hash for that reason.

**Authorization.** Every query must be scoped to the caller: `WHERE id = ? AND user_id = ?`. Forgetting this is broken object-level authorization, first on the OWASP API Security Top 10. For AI features the same rule applies to retrieval: filter documents by the caller's permissions before they reach the prompt ([topic 7](07-ai-security.md)). API keys for machine clients should be random, stored hashed, scoped, and rotatable.

## 10.5 Postgres, SQL and indexes

**Indexes.** A B-tree index keeps a column (or several) sorted so the database can seek instead of scanning every row. A composite index on `(user_id, created_at)` serves `WHERE user_id = ? ORDER BY created_at DESC LIMIT 20` with a seek and no sort. It can't seek on `created_at` alone, because the index is sorted by `user_id` first (the leftmost-prefix rule). Postgres 18 added skip scan, which can use the index in this case by searching once per distinct `user_id`, so it helps only when the first column has few distinct values. In a test with 1,000,000 orders and 5,000 customers, Postgres 18 still scanned the whole table (13 ms, against 0.09 ms with an index on the date). In [10.13.3](#10133-indexes-pagination-and-transactions) on 200,000 rows: no index 3.26 ms (full scan and sort), index on `user_id` 0.033 ms (seek, then sort), index on `(user_id, created_at)` 0.009 ms (seek, no sort). Indexes cost disk and slow writes, so add them for queries you run, and check with `EXPLAIN ANALYZE`.

Other index types in Postgres: GIN for full-text search, JSONB and arrays; BRIN for very large tables ordered by time; partial indexes (`WHERE status = 'queued'`); covering indexes (`INCLUDE`) so the query never reads the table. pgvector adds HNSW and IVFFlat indexes for embeddings ([topic 2](02-rag-and-retrieval-metrics.md)).

**N+1 queries.** Loading 200 notes and then each author separately is 201 queries. In-process it took 0.18 ms; with a 0.5 ms network round trip per query it becomes about 101 ms, against 0.6 ms for one JOIN. ORMs produce this by default when you access a relation in a loop; fix it with a JOIN or eager loading (`selectinload` in SQLAlchemy).

**Transactions and isolation.** A transaction makes a group of statements atomic: a transfer that crashes between the debit and the credit rolls back instead of losing money (the demo loses 100 without a transaction). Isolation decides what concurrent transactions see. Postgres defaults to Read Committed: each statement sees data committed before it started. A read-modify-write in application code (`SELECT balance`, add 1 in Python, `UPDATE balance = ?`) loses updates under concurrency: in the SQLite demo, 4 threads adding 1 each 500 times ended at about 500 instead of 2,000. The same pattern on Postgres 18 at Read Committed (4 connections, 500 sales each, every sale in its own transaction) kept only 545 to 570 of 2,000 updates in three runs. Fixes: do it in one statement (`SET balance = balance + 1`), lock the row (`SELECT … FOR UPDATE`), use optimistic versioning, or use Repeatable Read or Serializable and retry on serialization errors.

**Connections.** Each Postgres connection is a process, so a few hundred is the practical range. Use a pool in each instance and PgBouncer in front of the database when many instances connect. Keep transactions short and never hold one open across a model call.

**Postgres for AI apps.** One Postgres can hold users, conversations, job state, and embeddings (pgvector), which removes the work of keeping several stores in sync. Move to separate systems when load or features require it.

## 10.6 Caching with Redis

Redis is an in-memory key-value store with expiry, used for caches, sessions, rate-limit counters, locks and small queues.

**Cache-aside.** Read the cache; on a miss, read the database and write the result to the cache with a TTL (`SET key value EX 60`); on a write, update the database and then delete the cache key. Deleting is safer than updating the cache, because two concurrent writers can update the cache in the wrong order. The TTL bounds how stale a missed invalidation can make a read.

**Problems to name.** Stampede: a popular key expires and many requests hit the database at once; fix with a lock so one request refills (`SET lock NX EX 5`), early random refresh, or serving stale data while refreshing. Penetration: requests for keys that don't exist always miss; cache the "not found" result briefly. Hot keys: one key gets most traffic; replicate it or cache it in-process too. Memory limits: set `maxmemory` and an eviction policy such as `allkeys-lru`.

**AI uses.** Cache model responses for repeated identical prompts (exact-match by a hash of model, prompt and parameters), embeddings of repeated texts, and retrieval results. Semantic caching (matching similar prompts by embedding) raises hit rates but can return a wrong answer for a slightly different question, so it needs a strict similarity threshold and an eval ([topic 6](06-ai-system-design.md)). Provider-side prompt caching is separate: it reuses computation for a shared prompt prefix ([topic 8](08-deployment.md)).

The notes API uses an in-process class with the same `get`, `set(ex=)` and `delete` calls as redis-py, so swapping in `redis.Redis()` changes one line. An in-process cache isn't shared between instances, so invalidation on one instance leaves stale data on the others until the TTL expires; that is the main reason to use Redis once there is more than one instance.

## 10.7 Queues, background jobs and webhooks

**When to use a queue.** Anything slower than a few seconds, or that must survive a crash, goes to a queue: document ingestion, batch embedding, long agent runs, sending emails. The API returns `202 Accepted` with a job id; the client polls `GET /jobs/{id}`, listens on SSE, or receives a webhook.

**Delivery guarantees.** Most queues (SQS, RabbitMQ, Redis-based Celery or RQ, Postgres-based queues) give at-least-once delivery: a worker takes a job with a lease (visibility timeout); if it crashes before acknowledging, the job becomes visible again and another worker runs it. Exactly-once delivery isn't available across a network, so make the job's effects idempotent: key each side effect by job id (a unique constraint on `(job_id, effect)`), or check before acting. In [10.13.4](#10134-job-queue-and-webhooks), 5% of workers crash after sending an email but before marking the job done; without idempotent effects 214 emails go out for 197 completed jobs; with them, 197.

**Retries and dead letters.** Retry transient failures with exponential backoff and jitter, up to a maximum number of attempts, then move the job to a dead-letter queue for a person to inspect. Permanent failures (invalid input, a bounced address) should go to dead letters quickly instead of using every retry.

**Postgres as a queue.** `SELECT … FOR UPDATE SKIP LOCKED` lets many workers each claim a different row without blocking each other. It is enough for many applications before a dedicated broker is needed, and it keeps job state in the same transaction as the data. Kafka is a different tool: a partitioned, replayable log for high-throughput event streams, with ordering within a partition.

**Outbox pattern.** If a request writes to the database and also publishes a message, a crash between the two leaves them inconsistent. Write the message to an `outbox` table in the same transaction as the data, and have a separate process publish rows from the outbox.

**Webhooks.** To notify another system, POST a JSON event to its URL. The sender signs `timestamp.body` with HMAC-SHA256 using a shared secret and sends the signature and timestamp in a header. The receiver checks the signature in constant time against the raw body, rejects timestamps older than a tolerance (Stripe's libraries default to 5 minutes) to stop replays, deduplicates by event id because senders retry, returns 2xx quickly, and does the work in a background job. Senders retry with backoff for hours or days (Stripe: up to three days in live mode) and should let receivers fetch missed events.

## 10.8 Rate limits, timeouts, retries and load balancing

**Rate limiting.** A token bucket holds up to `burst` tokens and refills at `rate` per second; each request takes one. It allows short bursts and enforces an average rate. A fixed window (100 per minute, reset on the minute) allows double the rate across a window boundary; a sliding window log is exact but stores every timestamp; a sliding window counter approximates it with two counters. Across several instances the bucket state must be shared, usually in Redis with an atomic Lua script. Return 429 with `Retry-After`; an IETF draft (version 12, November 2026, not yet an RFC) defines `RateLimit` headers that tell clients their remaining quota. For LLM features, limit tokens per minute and spend per day as well as requests, because one request can cost 1,000 times another.

**Timeouts.** Every network call needs a timeout: connect timeout (a few seconds) and read timeout (long for a streamed model call, measured between chunks). A request has an overall deadline, and each downstream call gets the time remaining ([topic 6](06-ai-system-design.md) implements this). Without timeouts, a slow dependency ties up all worker threads and the service stops responding.

**Retries.** Retry only transient errors (timeouts, connection resets, 429, 502, 503, 504) and only idempotent operations or those with an idempotency key. Use exponential backoff with jitter: `sleep = random(0, min(cap, base * 2^attempt))`. Without jitter, clients that failed together retry together. Limit attempts and use a retry budget (for example retries at most 10% of requests) so retries can't multiply load during an outage; retrying at every layer of a 3-layer stack with 3 attempts each turns one request into up to 27. Respect `Retry-After`. Circuit breakers stop calling a dependency that keeps failing ([topic 6](06-ai-system-design.md)).

**Load balancing.** A layer 4 balancer routes TCP connections; a layer 7 balancer reads HTTP and can route by path or header, terminate TLS and retry. Policies: round robin (equal turns), least connections (fewest in-flight requests), power of two choices (pick two at random, use the less loaded one), consistent hashing (same key to the same server, used for cache locality and sticky sessions). Health checks remove failed instances. Request durations for model calls vary by orders of magnitude, so policies that look at current load matter. In [10.13.5](#10135-load-balancing-policies) at 85% load, p95 latency was 12.6 s with random, 9.6 s with round robin, 5.3 s with least connections and 5.55 s with power of two choices, against 5.2 s for the request durations alone. Power of two choices gets most of the benefit while needing load information from only two servers per decision, which matters when many balancers share the servers.

**Graceful shutdown.** On a deploy, an instance should stop accepting new requests, finish in-flight ones (including open streams) within a grace period, and then exit. Kubernetes sends SIGTERM and waits `terminationGracePeriodSeconds` (30 s by default); long streams need a longer period or a client that resumes.

## 10.9 Streaming: SSE and WebSockets

Users see the first token of a model answer in under a second with streaming, instead of waiting for the full answer.

**Server-sent events (SSE)** are a normal HTTP response with `Content-Type: text/event-stream` that the server writes to over time: lines of `data: …`, optional `event:` and `id:`, and a blank line after each event. Browsers' `EventSource` reconnects automatically and sends `Last-Event-ID` so the server can resume. SSE works through standard HTTP infrastructure; proxies must not buffer the response (`X-Accel-Buffering: no` for nginx, `Cache-Control: no-cache`). Over HTTP/1.1 browsers allow only 6 connections per domain, which SSE tabs share; HTTP/2 removes that limit. `EventSource` only does GET without custom headers, so LLM clients usually POST and read the stream with `fetch`. OpenAI-style and Anthropic APIs stream with SSE.

**WebSockets** upgrade an HTTP connection to a two-way message channel. Use them when the client also sends a stream: voice, collaborative editing, an agent that the user interrupts mid-run. They need sticky routing or a shared pub/sub (Redis) to reach the right instance, their own authentication on connect, heartbeats, and reconnect logic.

**Choosing.** Token streaming from server to client: SSE. Two-way, low-latency interaction: WebSockets. Very long jobs: a background job plus SSE or polling for progress, so a dropped connection doesn't lose the work.

## 10.10 Docker, CI/CD, logs and metrics

**Docker.** An image packages the code, the Python version and the dependencies, so the same artifact runs in CI, staging and production. Good practice: a slim base image pinned to a version; copy `requirements.txt` and install before copying the code, so the dependency layer stays cached; run as a non-root user; no secrets in the image (pass them as environment variables from a secrets manager); a `.dockerignore`; multi-stage builds when compilers are needed only at build time; one process per container with a health endpoint. Model weights are usually mounted or downloaded at start, not baked into an application image.

**CI/CD.** On every pull request: lint, type-check, run unit tests, and run a small eval for AI behaviour ([topic 4](04-evals.md)). On merge to main: build the image tagged with the commit SHA, push to a registry, deploy to staging, run smoke tests, then roll out to production gradually (canary or blue-green) with automatic rollback on error-rate or latency alerts ([topic 8](08-deployment.md)). Database migrations run as a separate step and must be backward-compatible with the code still running (expand, migrate, contract).

**The twelve-factor rules** still describe a deployable service: config in the environment, stateless processes, logs to stdout, the same build promoted through environments.

**Logs.** Write structured JSON logs with a request id generated at the edge (or taken from `X-Request-ID`) and passed to every downstream call, so one request can be followed across services. Log method, route, status, latency, user id (not email), and for model calls the model, token counts, cost and cache hits. Don't log prompts or responses by default if they can contain personal data; sample or redact them.

**Metrics and alerts.** The RED method for each endpoint: rate, errors, duration. Use histograms for latency, not averages, so you can compute p95 and p99 across instances. Label routes by template (`/notes/{note_id}`), not raw path, or every id becomes a new series. Alert on symptoms users notice (error rate, p95 latency, SLO burn rate) rather than causes (CPU); add AI-specific metrics such as time to first token, tokens per request, cost per hour, and refusal or fallback rate. Traces (OpenTelemetry) show where time goes in a request that calls retrieval, a model and tools ([topic 6](06-ai-system-design.md)).

## 10.11 Read and watch

| Source | What you get from it |
| --- | --- |
| [Designing Data-Intensive Applications](https://dataintensive.net/) | Replication, partitioning, transactions, stream processing; the standard backend book |
| [FastAPI docs](https://fastapi.tiangolo.com/) and [OAuth2 with JWT tutorial](https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/) | The framework used in 10.13.1 |
| [Google AIP](https://google.aip.dev/), [Microsoft REST API guidelines](https://github.com/microsoft/api-guidelines) | Detailed API design rules: naming, pagination, errors, long-running operations |
| [RFC 9110 HTTP semantics](https://datatracker.ietf.org/doc/html/rfc9110), [RFC 6585 (428, 429)](https://datatracker.ietf.org/doc/html/rfc6585), [RFC 9457 Problem Details](https://datatracker.ietf.org/doc/html/rfc9457) | Methods, idempotency, status codes, error format |
| [Idempotency-Key header draft](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/), [Stripe: idempotent requests](https://docs.stripe.com/api/idempotent_requests), [Stripe blog on idempotency](https://stripe.com/blog/idempotency) | How idempotency keys work in a payments API |
| [RateLimit headers draft](https://datatracker.ietf.org/doc/draft-ietf-httpapi-ratelimit-headers/) | Standard headers for quota and reset time |
| [RFC 7519 JWT](https://datatracker.ietf.org/doc/html/rfc7519), [RFC 8725 JWT best practices](https://www.rfc-editor.org/rfc/rfc8725), [OWASP JWT cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/JSON_Web_Token_Cheat_Sheet.html) | Token format and the attacks to defend against |
| [RFC 6749 OAuth 2.0](https://datatracker.ietf.org/doc/html/rfc6749), [OAuth 2.1 draft](https://datatracker.ietf.org/doc/draft-ietf-oauth-v2-1/) | Flows, scopes, and what OAuth 2.1 removes |
| [OWASP password storage cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html) | Argon2id, scrypt and bcrypt parameters, and when bcrypt and PBKDF2 still apply |
| [Use The Index, Luke](https://use-the-index-luke.com/) and [its page on OFFSET](https://use-the-index-luke.com/no-offset) | How indexes work and why keyset pagination is faster |
| [Postgres: indexes](https://www.postgresql.org/docs/current/indexes.html), [EXPLAIN](https://www.postgresql.org/docs/current/using-explain.html), [isolation levels](https://www.postgresql.org/docs/current/transaction-iso.html), [SELECT … SKIP LOCKED](https://www.postgresql.org/docs/current/sql-select.html) | The official reference for 10.5 |
| [Redis SET (EX, NX)](https://redis.io/docs/latest/commands/set/), [Redis distributed locks](https://redis.io/docs/latest/develop/clients/patterns/distributed-locks/) | Expiry, set-if-absent, and the limits of Redis locks |
| [Stripe webhooks](https://docs.stripe.com/webhooks) | Signature checks, replay protection, retries |
| [AWS Builders' Library: timeouts, retries and backoff with jitter](https://builder.aws.com/content/3EumjoZascWd1oZiEgL8ORlv3qE/timeouts-retries-and-backoff-with-jitter) | Retry storms, jitter, retry budgets |
| [Mitzenmacher: The Power of Two Choices in Randomized Load Balancing](https://www.eecs.harvard.edu/~michaelm/postscripts/mythesis.pdf), [nginx: HTTP load balancing](https://nginx.org/en/docs/http/load_balancing.html) | The theory and a practical configuration |
| [MDN: server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events), [MDN: WebSockets](https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API) | Formats, reconnects, browser limits |
| [Docker build best practices](https://docs.docker.com/build/building/best-practices/), [GitHub Actions](https://docs.github.com/en/actions), [The Twelve-Factor App](https://12factor.net/) | Images, CI pipelines, deployable services |
| [Prometheus: histograms and summaries](https://prometheus.io/docs/practices/histograms/) | Why latency needs histograms and how to compute percentiles |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [Hussein Nasser: The journey of an HTTP request to the backend](https://www.youtube.com/watch?v=K2qV6VpfR7I) (2021) | 37 min | DNS, TCP, API gateways, reverse proxies, load balancers and backend servers in one request ([10.1](#101-the-request-path-of-an-ai-service)). Watch this first. |
| [ByteByteGo: Good APIs vs bad APIs, 7 tips for API design](https://www.youtube.com/watch?v=_gQaygjm_hg) (2024) | 6 min | Seven short API design tips ([10.3](#103-api-design)) |
| [ByteByteGo: OAuth 2 explained in simple terms](https://www.youtube.com/watch?v=ZV5yTm4pT8g) (2023) | 5 min | The OAuth 2 authorization flow ([10.4](#104-authentication-and-authorization)) |
| [Arpit Bhayani: How do indexes make databases read faster?](https://www.youtube.com/watch?v=3G293is403I) (2022) | 23 min | How an index changes the number of disk reads for a query ([10.5](#105-postgres-sql-and-indexes)) |
| [Hussein Nasser: How Postgres works](https://www.youtube.com/watch?v=q9jixKv4h2I) (2026) | 27 min | A whiteboard lesson on Postgres architecture |
| [Fireship: Redis in 100 seconds](https://www.youtube.com/watch?v=G1rOthIU-uo) (2021) | 2 min | What Redis is and what it is used for |
| [Hello Interview: Redis deep dive](https://www.youtube.com/watch?v=fmT5nlEkl3U) (2024) | 31 min | How Redis works and its uses in system design interviews: cache, rate limiter, streams and job queues, sorted sets and leaderboards ([10.6](#106-caching-with-redis)) |
| [Hello Interview: Message queues in system design interviews](https://www.youtube.com/watch?v=1ISRd0bS714) (2026) | 27 min | What a queue is, when to use one, the deep dives interviewers ask about, and Kafka, SQS and RabbitMQ ([10.7](#107-queues-background-jobs-and-webhooks)) |
| [Arpit Bhayani: A payments service with idempotency keys](https://www.youtube.com/watch?v=m6DtqSb1BDM) (2022) | 17 min | How idempotency keys stop a retried request from charging twice |
| [ByteByteGo: Rate limiter system design](https://www.youtube.com/watch?v=YXkOdWBwqaA) (2025) | 8 min | Token bucket, leaky bucket and scaling a rate limiter ([10.8](#108-rate-limits-timeouts-retries-and-load-balancing)) |
| [System Design School: Server-sent events vs WebSockets](https://www.youtube.com/watch?v=X_DdIXrmWOo) (2024) | 6 min | When to use each for real-time updates ([10.9](#109-streaming-sse-and-websockets)) |
| [TechWorld with Nana: Docker crash course](https://www.youtube.com/watch?v=pg19Z8LL06w) (2023) | 1 h 8 min | Images, containers, Dockerfiles and Docker Compose from the beginning ([10.10](#1010-docker-cicd-logs-and-metrics)) |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [Harvard CS50's Introduction to Databases with SQL](https://cs50.harvard.edu/sql/) | Free lectures and problem sets; a verified certificate on edX costs money | Querying, relating tables, schema design, writing, views, optimizing with indexes and transactions, and scaling, in SQLite, then PostgreSQL and MySQL |
| [Harvard CS50's Web Programming with Python and JavaScript](https://cs50.harvard.edu/web/) | Free lectures and projects; a verified certificate on edX costs money | Git, Python, Django, SQL models and migrations, JavaScript, testing and CI/CD, and scalability and security. Uses Django rather than FastAPI, but the ideas carry over |
| [CMU 15-445/645: Intro to Database Systems (Fall 2025 lectures)](https://www.youtube.com/playlist?list=PLSE8ODhjZXjYMAgsGH-GtY5rJYZ6zjsd5) | Free lecture videos (Andy Pavlo) | How a database works inside: storage, B+ tree indexes, query execution and optimization, transactions, concurrency control, recovery and distributed databases. Watch the index and transaction lectures if time is short |
| [MIT: The Missing Semester of Your CS Education](https://missing.csail.mit.edu/) | Free lecture videos and exercises | The shell, scripting, Git, debugging and profiling: the tools you use while building the projects |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [SQLBolt](https://sqlbolt.com/) | Interactive SQL lessons in the browser, from simple queries to joins and aggregates; do these before the exercises in the practice table below |
| [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | A complete FastAPI project with SQLModel, Postgres, JWT login, tests, Docker Compose and CI, to compare with [10.13.1](#10131-notes-api) |
| [Hello Interview: System design in a hurry](https://www.hellointerview.com/learn/system-design/in-a-hurry/introduction) | A free introduction to the general system design round: core concepts, key technologies and common patterns. Some later pages need a paid plan |
| [Docker: Get started](https://docs.docker.com/get-started/) | The official tutorial |
| [OWASP API Security Top 10 (2023)](https://api-security.owasp.org/editions/2023/en/0x11-t10/) | The ten most common API vulnerabilities, such as broken object-level authorization, which the notes API's ownership checks prevent |
| [roadmap.sh: Backend developer roadmap](https://roadmap.sh/backend) | A checklist of backend topics with free links for each |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [10.12](#1012-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [Back-End Developer Interview Questions](https://github.com/arialdomartini/Back-End-Developer-Interview-Questions) | Open-ended questions; the sections on web development, databases, NoSQL, concurrency, distributed systems and security fit this topic | None by design: the author meant them as conversation starters |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in Python (the repository uses only NumPy and the standard library), then run the tests: rate limiter and retry, streaming parser | A reference solution and tests in each file |
| [PostgreSQL Exercises](https://pgexercises.com/) | SQL exercises on joins, subqueries, aggregates, dates, strings and recursive queries, run against a real database | Each exercise has a hidden "Answers and Discussion" section |

## 10.12 Interview Q&A

Answer each question out loud before opening it.

### API design

<details>
<summary><b>Q1. Design the API for a chat feature backed by an LLM.</b></summary>

Resources: `POST /conversations` creates one; `GET /conversations?cursor=` lists the user's conversations with keyset pagination; `GET /conversations/{id}/messages` returns history; `POST /conversations/{id}/messages` sends a user message and streams the assistant reply as SSE (events for text deltas, tool calls, and a final event with the message id and token usage). The POST takes an `Idempotency-Key` so a retried send doesn't produce two replies. Long tasks such as "summarise these 200 documents" go to `POST /jobs`, which returns 202 and a job id, with progress over SSE and a webhook on completion. Every route checks the token and scopes queries by user id; per-user limits apply to requests and tokens; errors use one JSON shape. I would version with `/v1/` and add fields only additively.
</details>

<details>
<summary><b>Q2. What does idempotent mean, and which HTTP methods are idempotent?</b></summary>

An operation is idempotent if doing it several times leaves the server in the same state as doing it once. RFC 9110 defines GET, HEAD, OPTIONS, TRACE, PUT and DELETE as idempotent; POST and PATCH are not (PATCH can be, depending on the patch). Idempotent requests can be retried safely after a timeout. The response can differ: deleting an already-deleted resource may return 404, but the state is the same. Safe methods (GET, HEAD, OPTIONS, TRACE) also don't change state at all.
</details>

<details>
<summary><b>Q3. How do you make a POST that charges money safe to retry?</b></summary>

The client generates an idempotency key (a UUID) per logical operation and sends it on every retry. The server, in one transaction, looks up `(user, key)`: if absent, it performs the operation and stores the key with a hash of the request and the response; if present with the same request hash, it returns the stored response without acting; if present with a different hash, it returns an error. A unique constraint on `(user, key)` handles concurrent retries. Keys expire: Stripe keeps them for at least 24 hours and may remove them after that. The IETF Idempotency-Key draft (version 09, November 2026) specifies 422 for a reused key with a different body, as here, and 409 while the first request is still being processed. If the operation calls an external service, pass the key (or one derived from it) downstream, because the external call can also be retried. On the calling side, treat a 500 as an unknown outcome, because the charge may have gone through; on Stripe's API v1, retrying with the same key returns the stored 500. If the outcome is still unknown when the 24 hours end, look the operation up instead of retrying with the old key or a new one ([Stripe's error guide](https://docs.stripe.com/error-low-level); topic 3 [Q33](03-ai-agents-memory-and-mcp.md#actions-with-side-effects)). The notes API implements the server side, and a test sends 8 concurrent requests with one key and gets one note.
</details>

<details>
<summary><b>Q4. OFFSET pagination or cursor pagination?</b></summary>

OFFSET is simple and supports jumping to page N, but the database reads and discards every skipped row, so deep pages get slow, and inserts between requests shift rows so users see duplicates or miss items. Cursor (keyset) pagination encodes the last row's sort key, here `(created_at, id)`, and asks for rows after it, which an index serves with a seek. It is stable under inserts and fast at any depth; it can't jump to an arbitrary page and needs a unique tie-breaker in the sort. In the demo, page 5,001 took 0.381 ms with OFFSET and 0.005 ms with a cursor; on Postgres with a network and a larger table the gap is larger. I would use cursors for feeds and APIs and OFFSET only for small admin tables.
</details>

<details>
<summary><b>Q5. Two users edit the same document at the same time. How do you avoid losing an update?</b></summary>

Optimistic concurrency: each row has a version number returned as an ETag. A client sends `If-Match` with the version it read; the server runs `UPDATE … SET …, version = version + 1 WHERE id = ? AND version = ?` and returns 412 Precondition Failed if no row matched, so the client reloads and merges or retries. Requiring `If-Match` (428 without it) stops clients from skipping the check. Pessimistic locking (`SELECT … FOR UPDATE`) works for short server-side transactions but can't be held across a user's editing session. For real-time co-editing, use operational transforms or CRDTs instead.
</details>

### Auth

<details>
<summary><b>Q6. What is the difference between authentication and authorization, and between 401 and 403?</b></summary>

Authentication establishes who the caller is (a valid token or session); authorization decides whether that caller may do this action on this resource. 401 Unauthorized means not authenticated: no token, a bad signature, an expired token; it should include a `WWW-Authenticate` header. 403 Forbidden means authenticated but not allowed. For resources that belong to other users, many APIs return 404 instead of 403 so that callers can't discover which ids exist.
</details>

<details>
<summary><b>Q7. How does a JWT work, and what are its risks?</b></summary>

A JWT is three base64url parts: a header (`alg`, `typ`), a payload of claims (`sub`, `exp`, `iat`, `iss`, `aud`), and a signature over the first two, made with HMAC (shared secret) or RSA/ECDSA (private key, verified with the public key). Any service with the key can verify it without a database call. Risks: accepting the algorithm from the token (`alg: none`, or HS256 verified with an RSA public key as the secret), so the server must pin allowed algorithms; a short HMAC secret, which can be cracked offline from one captured token (use at least 32 random bytes); not checking `exp`, `iss` and `aud`; putting secrets in the payload, which is readable; and revocation, since a stolen token works until it expires. Mitigations: short expiry, refresh tokens stored server-side and rotated on use, a deny list for emergencies, and storing browser tokens in `HttpOnly` cookies rather than localStorage to limit theft by XSS.
</details>

<details>
<summary><b>Q8. Explain the OAuth 2.0 authorization code flow with PKCE.</b></summary>

The app creates a random code verifier and sends its SHA-256 hash (the code challenge) when it redirects the user to the authorization server with the requested scopes. The user logs in and consents there; the server redirects back to the app's registered redirect URI with a short-lived authorization code. The app exchanges the code plus the original verifier for an access token (and a refresh token) at the token endpoint. The server checks that the verifier hashes to the challenge, so an attacker who intercepts the code can't use it. The app never sees the user's password, and the token is limited to the granted scopes. OpenID Connect adds an ID token identifying the user. Machine-to-machine calls use the client credentials flow instead.
</details>

<details>
<summary><b>Q9. How should passwords be stored?</b></summary>

With a slow, salted, memory-hard hash: Argon2id, or scrypt (OWASP minimum N=2^17, r=8, p=1). OWASP now lists bcrypt (work factor 10 or more) for legacy systems only, and PBKDF2 where FIPS-140 compliance is required. Fast hashes like SHA-256 let attackers test billions of guesses per second on GPUs. A unique random salt per password stops precomputed tables and makes identical passwords hash differently. Store the algorithm and parameters with the hash so you can raise the cost and rehash at next login. Compare in constant time; give the same error and timing for unknown users and wrong passwords; rate-limit login attempts; support MFA. In the notes API, one scrypt hash at N=2^17 takes about 0.18 s on the M3 laptop.
</details>

<details>
<summary><b>Q10. How do you authenticate an LLM agent that calls your API on a user's behalf?</b></summary>

Give the agent a token for that user with only the scopes the task needs, not a service account with full access, and short expiry. OAuth with scopes is the standard way, and MCP servers use OAuth 2.1 for remote authorization ([topic 3](03-ai-agents-memory-and-mcp.md)). The API still enforces object-level authorization on every call, so a prompt-injected agent can't reach other users' data ([topic 7](07-ai-security.md)). Destructive actions require a separate confirmation from the user. Log the agent's calls with the user id and a marker that an agent made them.
</details>

### Data

<details>
<summary><b>Q11. How does a B-tree index work, and how do you choose composite index column order?</b></summary>

A B-tree keeps keys sorted in a shallow balanced tree, so finding a key or the start of a range takes a few page reads instead of scanning the table; it also returns rows in sorted order, which can remove a sort. For a composite index, put columns tested with equality first and the range or sort column last: `(user_id, created_at)` serves `WHERE user_id = ? ORDER BY created_at DESC`. The index can serve queries on a leftmost prefix (`user_id` alone) but can't seek on `created_at` alone; since version 18, Postgres can use a skip scan there if `user_id` has few distinct values. In the demo, the query went from 3.26 ms (scan and sort) to 0.033 ms with an index on `user_id` and 0.009 ms with `(user_id, created_at)`, which also removed the sort. Each index slows writes and uses space, so I add indexes for measured queries and confirm with `EXPLAIN ANALYZE`.
</details>

<details>
<summary><b>Q12. What are transaction isolation levels, and what is a lost update?</b></summary>

The SQL standard defines Read Uncommitted, Read Committed, Repeatable Read and Serializable, by which anomalies they allow (dirty reads, non-repeatable reads, phantoms, serialization anomalies). Postgres defaults to Read Committed and treats Read Uncommitted as Read Committed. A lost update happens when two transactions read the same value, each computes a new value in the application, and the second write overwrites the first; Read Committed allows it. Fixes: an atomic statement (`SET n = n + 1`), `SELECT … FOR UPDATE`, a version check, or Repeatable Read/Serializable with retries on serialization failures. In the SQLite demo, 4 threads doing read-modify-write 500 times each ended at about 500 instead of 2,000; the atomic `UPDATE` ended at 2,000. On Postgres 18 at Read Committed, 545 to 570 of 2,000 updates were kept, and the first, second and fourth fixes each kept all 2,000.
</details>

<details>
<summary><b>Q13. What is the N+1 query problem and how do you find it?</b></summary>

Code fetches a list (1 query) and then a related row for each item (N queries), often hidden behind an ORM attribute access in a loop or template. Each query is a network round trip, so 200 rows cost about 100 ms at 0.5 ms per round trip, against under 1 ms for one JOIN in the demo. Find it by logging query counts per request, ORM debug logging, or APM traces that show many identical queries. Fix with a JOIN, eager loading (`selectinload`, `joinedload`), or batching ids into `WHERE id IN (…)`; GraphQL servers use dataloaders for the same reason.
</details>

<details>
<summary><b>Q14. How do you cache responses, and how do you keep the cache correct?</b></summary>

Cache-aside: read Redis; on a miss read the database and store the result with a TTL; on writes update the database and then delete the key, rather than writing the new value, to avoid races between writers. The TTL limits staleness if an invalidation is missed. Prevent stampedes with a refill lock (`SET NX EX`), randomised early refresh, or serving stale while refreshing. Cache "not found" briefly to stop repeated misses. Key on everything that changes the answer: for LLM response caching that is the model, full prompt, tools and sampling parameters, and the user or tenant if the answer depends on their data. I measure hit rate and check that cached answers stay correct before relying on them.
</details>

<details>
<summary><b>Q15. Postgres or a NoSQL store for an AI application?</b></summary>

Start with Postgres: transactions, joins, constraints, JSONB for flexible fields, full-text search, and pgvector for embeddings, all in one system with one backup and one permission model. Choose a different store for a specific need: Redis for caches and counters, a dedicated vector database at hundreds of millions of vectors or with heavy filtering needs, DynamoDB or Cassandra for very high write throughput with known key-based access patterns, a column store (ClickHouse, BigQuery) for analytics on logs. The cost of more stores is keeping data consistent between them, which usually needs an outbox or change-data-capture pipeline.
</details>

### Async work

<details>
<summary><b>Q16. A user uploads 500 PDFs to index. How does the backend handle it?</b></summary>

The upload goes straight to object storage (a presigned URL, so files don't pass through the API servers). The API creates an ingestion job per file in one transaction, returns 202 with a batch id, and the client follows progress over SSE or polling. Workers take jobs from a queue: parse, chunk, embed in batches, and write chunks and vectors to the database with the document's access-control metadata. Each job is idempotent (keyed by file hash and pipeline version, so a re-run replaces rather than duplicates chunks). Transient failures retry with backoff; corrupt files go to dead letters and the batch status shows which failed. Queue depth and oldest-job age are monitored, and workers scale on queue depth.
</details>

<details>
<summary><b>Q17. What delivery guarantees do message queues give, and how do you handle duplicates?</b></summary>

At-most-once (acknowledge before processing: messages can be lost) or at-least-once (acknowledge after processing: a crash after the work but before the acknowledgement redelivers the message). Exactly-once delivery isn't possible across an unreliable network; systems that advertise exactly-once provide exactly-once processing within their own boundary, such as Kafka transactions. So consumers must be idempotent: key side effects by message or job id with a unique constraint, use conditional writes, or record processed ids. The demo shows the cost: with 5% of workers crashing after the side effect, 214 emails went out for 197 jobs without idempotency and 197 with it.
</details>

<details>
<summary><b>Q18. How do you send and receive webhooks securely and reliably?</b></summary>

Sending: sign `timestamp.body` with HMAC-SHA256 and a per-endpoint secret, put timestamp and signature in a header, retry failed deliveries with exponential backoff for up to a few days, give each event a unique id, and offer an endpoint to list recent events so receivers can recover what they missed. Support secret rotation by sending signatures for both old and new secrets for a while. Receiving: verify the signature in constant time against the raw request bytes (not re-serialized JSON), reject timestamps outside a tolerance (5 minutes in Stripe's libraries) to stop replays, deduplicate by event id, return 2xx quickly and process in a background job, and don't assume events arrive in order; fetch the current state of the object when order matters. The demo shows tampering, a wrong secret and a replay rejected, and a duplicate acknowledged without reprocessing.
</details>

<details>
<summary><b>Q19. What is the outbox pattern and when do you need it?</b></summary>

When a service writes to its database and must also publish an event (to a queue or webhook), doing the two separately can leave them inconsistent: the write commits and the process crashes before publishing, or the publish succeeds and the transaction rolls back. The outbox pattern writes the event to an `outbox` table in the same transaction as the business data. A separate relay reads unpublished outbox rows, publishes them, and marks them sent; it can publish an event twice after a crash, so consumers deduplicate by event id. Change data capture (reading the database's write-ahead log with Debezium) is an alternative relay.
</details>

### Reliability and operations

<details>
<summary><b>Q20. Design a rate limiter for an LLM API.</b></summary>

Limit per API key or user on several dimensions: requests per second for burst protection, tokens per minute because a request's cost varies by orders of magnitude, and spend per day as a hard cap. A token bucket per key (capacity = burst, refill = average rate) allows short bursts and enforces the average. With several API instances, store buckets in Redis and update them atomically with a Lua script; for token limits, reserve the estimated tokens before the call and adjust with the actual usage after. Return 429 with `Retry-After` and quota headers. Different tiers get different limits; internal batch traffic gets a lower priority. If Redis is unavailable, choose deliberately whether to fail open (allow) or closed (reject); for spend caps fail closed.
</details>

<details>
<summary><b>Q21. How do you set timeouts and retries for calls to a model provider?</b></summary>

Set a connect timeout of a few seconds and, for streamed calls, a time-to-first-token timeout and a maximum gap between chunks, plus an overall deadline from the user's request. Retry only transient errors: timeouts before any output, connection errors, 429, 500, 502, 503, 529-style overload errors, honouring `Retry-After`. Use exponential backoff with full jitter, 2–3 attempts, and a retry budget so retries can't multiply load in an outage. Don't retry after streaming has started unless the client can handle a restart. After retries, fall back to another model or provider through a circuit breaker ([topic 6](06-ai-system-design.md)). Log every retry with the reason, because retry rates are an early sign of provider problems.
</details>

<details>
<summary><b>Q22. Which load-balancing policy would you use for LLM inference servers, and why?</b></summary>

Least connections or power of two choices, because request durations vary from under a second to over a minute, so equal turns (round robin) leave some servers with long queues while others are idle. In the simulation at 85% load, p95 latency was 12.6 s with random, 9.6 s with round robin, 5.3 s with least connections and 5.55 s with power of two choices, against 5.2 s for durations alone. Power of two choices is nearly as good and works when many balancer instances each have only stale or partial load information. For self-hosted models, routing by prompt prefix (consistent hashing on the system prompt or conversation id) improves KV cache reuse, and LLM-aware gateways route on queue depth and KV cache usage reported by the servers ([topic 8](08-deployment.md)).
</details>

<details>
<summary><b>Q23. When do you use SSE and when WebSockets?</b></summary>

SSE for one-way server-to-client streams such as model tokens and job progress: it is plain HTTP, works through existing proxies and load balancers, reconnects with `Last-Event-ID`, and is what the major LLM APIs use. WebSockets for two-way, low-latency traffic: voice, live collaboration, or an agent the user steers mid-run. WebSockets need authentication on connect, heartbeats, reconnect handling, and a way to reach the instance holding the connection (sticky sessions or pub/sub). Under HTTP/1.1, browsers allow 6 connections per domain, which SSE streams share; HTTP/2 multiplexes and removes the problem. Disable proxy buffering for both.
</details>

<details>
<summary><b>Q24. What goes into a CI/CD pipeline for an AI service?</b></summary>

On each pull request: lint, type checks, unit tests, a dependency vulnerability scan, and a small fast eval of AI behaviour with a pass threshold ([topic 4](04-evals.md)). On merge: build one container image tagged with the commit SHA, push it to a registry, apply backward-compatible database migrations, deploy to staging, run smoke tests and the larger eval, then roll out to production as a canary with automatic rollback if error rate, latency or eval metrics regress ([topic 8](08-deployment.md)). Prompts, model versions and retrieval configs are versioned and released through the same pipeline. Secrets come from a secrets manager at runtime, not the repository or image.
</details>

<details>
<summary><b>Q25. What do you log, measure and alert on for an LLM-backed API?</b></summary>

Logs: one structured JSON line per request with request id, route template, status, latency, user or tenant id, model, input and output tokens, cost, cache hit, retries and fallback used; prompts and outputs only when sampled and redacted. Metrics: request rate, error rate and latency histograms per route (RED), time to first token, tokens per second, queue depth and oldest-job age, cache hit rate, provider error and retry rates, spend per hour. Traces across retrieval, model and tool calls. Alerts on user-facing symptoms and SLO burn rate (error rate, p95 latency, time to first token), on spend anomalies, and on queue age, rather than on CPU or individual errors. Online eval scores and user feedback rates are tracked as metrics too ([topic 4](04-evals.md)).
</details>

### Data-heavy endpoints and schema changes

<details>
<summary><b>Q26. Design an endpoint that exports a query result of 10 million rows as a CSV.</b></summary>

Don't build the file inside the request:
- It takes minutes, longer than load balancer and client timeouts.
- It holds a database connection the whole time.
- Loading the rows into memory can crash the instance.

Treat it as a background job:
1. `POST /exports` validates the filters, checks that the caller may see that data, creates an export job and returns `202` with a job id. An `Idempotency-Key` stops a double click from starting two exports.
2. A worker streams rows from the database in batches: a server-side cursor in Postgres, or keyset pagination on an indexed column. It writes them, compressed, straight to object storage (S3 or GCS), so memory use doesn't grow with the row count.
3. The worker records progress and the final row count. When it finishes, `GET /exports/{id}` returns a short-lived presigned URL, so the file is downloaded from storage, not through the API servers.

Other parts of the design:
- **Consistency:** read from a replica, in one transaction or snapshot, so the file reflects one point in time. Write the snapshot time into the file name or metadata.
- **Limits:** cap the number of concurrent exports per user and per tenant, and delete files after a few days.
- **Personal data:** apply the same row- and column-level permissions as the screens, and log who exported what.

Small results (a few thousand rows) can be streamed directly as the response with `StreamingResponse`, because they finish within the timeout.
</details>

<details>
<summary><b>Q27. How do you change a database schema without downtime?</b></summary>

During a rolling deploy, old and new versions of the code run at the same time against one database. So each schema change must work with both. The standard pattern is **expand, migrate, contract**. To rename `name` to `full_name`:
1. **Expand:** add `full_name` as a nullable column. Deploy code that writes both columns and reads the old one.
2. **Migrate:** backfill `full_name` in batches of a few thousand rows, so no long transaction locks the table or blocks replication. Then deploy code that reads the new column.
3. **Contract:** once no running code uses `name`, drop it in a later release.

Postgres details that come up:
- Adding a nullable column, or since Postgres 11 a column with a constant default, only changes the catalog and is fast.
- Adding `NOT NULL` to an existing column scans the table. Add a `CHECK (col IS NOT NULL) NOT VALID` constraint, validate it separately, then set `NOT NULL`.
- `CREATE INDEX` blocks writes for the whole build. `CREATE INDEX CONCURRENTLY` doesn't, but takes longer and can't run inside a transaction.
- Set `lock_timeout` on migrations, so a migration waiting for a lock fails quickly instead of queueing every other query behind it.

Run migrations as their own step in the pipeline (Alembic, Flyway), never on application start-up, where several instances would race to run them. Test them against a copy of production-sized data.
</details>

## 10.13 Code

All scripts are in [`code/10_backend/`](code/10_backend/) and were run on 13 Dec 2026 on an Apple M3 laptop with Python 3.12, FastAPI 0.116 and SQLite 3.45; output is shown under each. They were re-run on 20 Dec 2026 with FastAPI 0.116 and, in a fresh environment, with the latest FastAPI (0.168.3): the output matched apart from timings, which vary by about 10% between runs. The code needs Python 3.10 or later. With the latest Starlette, the test client prints a deprecation warning about using `httpx`; the tests still pass. The Dockerfile and CI workflow in 10.13.6 were not run because Docker isn't installed on that machine.

### 10.13.1 Notes API

File: [`app.py`](code/10_backend/app.py). One FastAPI app with registration and login (scrypt, HS256 JWT written from scratch), notes stored in SQLite with a composite index and keyset pagination, cache-aside reads, a per-user token bucket, idempotency keys, ETag/If-Match updates, an SSE stream, JSON logs with request ids, and Prometheus-format metrics. Login attempts are rate-limited per email. Malformed tokens, cursors and `If-Match` values get 401 or 400, not 500. The app refuses to start with a `JWT_SECRET` shorter than 32 bytes. Run `uvicorn app:app --reload` and open `/docs` for the interactive API.

The JWT and password code:

```python
def make_jwt(sub: str, now: float | None = None, ttl: int = TOKEN_TTL_S) -> str:
    now = int(now if now is not None else time.time())
    header, payload = {"alg": "HS256", "typ": "JWT"}, {"sub": sub, "iat": now, "exp": now + ttl}
    signing_input = f"{_b64(json.dumps(header).encode())}.{_b64(json.dumps(payload).encode())}"
    sig = hmac.new(SECRET, signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64(sig)}"


def verify_jwt(token: str, now: float | None = None) -> dict:
    try:                                                     # any decoding problem is a 401, never a 500
        h, p, s = token.split(".")
        header, payload, sig = json.loads(_unb64(h)), json.loads(_unb64(p)), _unb64(s)
        if not isinstance(header, dict) or not isinstance(payload, dict):
            raise ValueError
    except ValueError:                                       # includes binascii.Error and JSONDecodeError
        raise HTTPException(401, "malformed token")
    if header.get("alg") != "HS256":                         # never accept "none" or an algorithm the client picks
        raise HTTPException(401, "unsupported algorithm")
    expected = hmac.new(SECRET, f"{h}.{p}".encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(expected, sig):               # constant-time comparison
        raise HTTPException(401, "bad signature")
    if not isinstance(payload.get("exp"), (int, float)) or payload["exp"] < (now if now is not None else time.time()):
        raise HTTPException(401, "token expired")
    if not str(payload.get("sub", "")).isdigit():
        raise HTTPException(401, "malformed token")
    return payload


SCRYPT_N = int(os.environ.get("SCRYPT_N", 2 ** 17))     # OWASP minimum for scrypt: N=2^17, r=8, p=1 (128 MiB)


def hash_password(password: str, n: int | None = None) -> str:
    n, salt = n or SCRYPT_N, os.urandom(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=n, r=8, p=1, maxmem=2 ** 28)
    return f"scrypt${n}${salt.hex()}${dk.hex()}"            # parameters stored with the hash, so N can be raised later


def check_password(password: str, stored: str) -> bool:
    _, n, salt, dk = stored.split("$")
    got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=8, p=1, maxmem=2 ** 28)
    return hmac.compare_digest(got.hex(), dk)
```

Create with an idempotency key, all in one transaction:

```python
    @app.post("/notes", status_code=201)
    def create_note(note: NoteIn, response: Response, user: int = Depends(current_user),
                    idempotency_key: str | None = Header(default=None)):
        request_hash = hashlib.sha256(note.model_dump_json().encode()).hexdigest()
        db, now = app.state.db, time.time()
        with db.lock:                           # check the key, insert the note and record the key in ONE transaction,
            db.conn.execute("BEGIN IMMEDIATE")  # so two concurrent retries can't both create a note
            try:
                prior = db.conn.execute("SELECT request_hash, response FROM idempotency WHERE user_id = ? AND key = ?",
                                        (user, idempotency_key)).fetchone() if idempotency_key else None
                if prior is None:
                    note_id = db.conn.execute(
                        "INSERT INTO notes (user_id, title, body, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                        (user, note.title, note.body, now, now)).lastrowid
                    body = note_json(db.conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone())
                    if idempotency_key:
                        db.conn.execute("INSERT INTO idempotency VALUES (?, ?, ?, ?, ?)",
                                        (user, idempotency_key, request_hash, json.dumps(body), now))
                db.conn.execute("COMMIT")
            except Exception:
                db.conn.execute("ROLLBACK")
                raise
        if prior is not None:
            if prior["request_hash"] != request_hash:
                raise HTTPException(422, "idempotency key reused with a different request")
            response.headers["Idempotent-Replayed"] = "true"
            return json.loads(prior["response"])
        return body
```

Update with a version check, then cache invalidation:

```python
    @app.patch("/notes/{note_id}")
    def update_note(note_id: int, patch: NotePatch, response: Response, user: int = Depends(current_user),
                    if_match: str | None = Header(default=None)):
        if if_match is None:
            raise HTTPException(428, "If-Match header required")
        try:
            version = int(if_match.strip('"'))
        except ValueError:
            raise HTTPException(400, 'If-Match must be a version ETag such as "3"')
        fields = {k: v for k, v in patch.model_dump().items() if v is not None}
        sets = ", ".join(f"{k} = ?" for k in fields)
        with app.state.db.lock:                 # compare-and-set in one statement: no lost updates
            cur = app.state.db.conn.execute(
                f"UPDATE notes SET {sets}{', ' if sets else ''}version = version + 1, updated_at = ? "
                "WHERE id = ? AND user_id = ? AND version = ?", (*fields.values(), time.time(), note_id, user, version))
        if cur.rowcount == 0:
            load_note(user, note_id)            # 404 if it doesn't exist or isn't the user's
            raise HTTPException(412, "version mismatch: reload and retry")
        app.state.cache.delete(f"note:{user}:{note_id}")      # invalidate after the write
        note = load_note(user, note_id)
        response.headers["ETag"] = f'"{note["version"]}"'
        return note
```

Running `python app.py` drives the API with a test client:

```text
register                                         201  {"email":"asha@example.com"}
register again                                   409  {"detail":"email already registered"}
login, wrong password                            401  {"detail":"invalid email or password"}
token (header.payload.signature)                      eyJhbGciOiAiSFMyNTYiLCAidHlwIjogIkpXVCJ9...
list notes without a token                       401  {"detail":"missing bearer token"}
create note (Idempotency-Key k-1)                201  {"id":1,"title":"RAG","body":"Chunk, embed, retrieve, rerank, generate.","version":1,"crea
retry with k-1 (replayed=true)                   201  {"id":1,"title":"RAG","body":"Chunk, embed, retrieve, rerank, generate.","version":1,"crea
reuse k-1 with a different body                  422  {"detail":"idempotency key reused with a different request"}
get note (cache miss)                            200  {"id":1,"title":"RAG","body":"Chunk, embed, retrieve, rerank, generate.","version":1,"crea
get note again (cache hit)                       200  {"id":1,"title":"RAG","body":"Chunk, embed, retrieve, rerank, generate.","version":1,"crea
patch with If-Match "1"                          200  {"id":1,"title":"RAG v2","body":"Chunk, embed, retrieve, rerank, generate.","version":2,"c
patch again with stale If-Match "1"              412  {"detail":"version mismatch: reload and retry"}
stream summary (SSE)                             200  text/event-stream; charset=utf-8, 7 lines, last: data: {"tokens": 5}
8 quick list requests (burst 12, 2/s)            [200, 200, 200, 200, 429, 429, 429, 429]
metrics excerpt:
  http_requests_total{route="/notes",status="200"} 4
  http_requests_total{route="/notes",status="201"} 2
  http_requests_total{route="/notes",status="401"} 1
  http_requests_total{route="/notes",status="422"} 1
  http_requests_total{route="/notes",status="429"} 4
  cache_hits_total 3
  cache_misses_total 2
```

The second registration gets 409, and a wrong password gets the same 401 message as an unknown email. Retrying the POST with the same key returns the stored note (`Idempotent-Replayed: true`); reusing the key with a different body gets 422. The second read is a cache hit. The first PATCH with `If-Match: "1"` succeeds and moves the note to version 2, so the second one with `"1"` gets 412. The SSE stream sends 5 `data:` events and a `done` event. The rate limiter allows a burst of 12 at 2 per second; earlier calls in the script had used 8 tokens, so 4 of the 8 quick list requests pass and 4 get 429. The metrics count requests by route template and status.

Six fixes came from reviewing earlier versions. The login skipped the hash for unknown emails, so they were answered faster than wrong passwords; it now checks a dummy hash. The idempotency check and the insert ran in separate transactions, so two concurrent retries could both create a note; they now run in one, and a test sends 8 concurrent requests. The scrypt cost was N=2^14; it is now the OWASP minimum, 2^17, stored with each hash. A bad base64 signature, cursor or `If-Match` value raised an exception and returned 500. Login had no rate limit, so passwords could be guessed at full speed; it now has a per-email bucket. The fallback secret was 25 bytes, below the 32 bytes HS256 needs, and nothing checked a secret passed in `JWT_SECRET`; PyJWT warned about it in the tests on 20 Dec 2026, and `load_secret` now refuses short secrets.

Production differences: Redis instead of the in-process cache and rate-limit dictionary (both are per instance here, and the bucket dictionary grows without bound); Postgres with a connection pool instead of SQLite with one lock; idempotency keys deleted after 24 hours; refresh tokens; the secret from a secrets manager.

### 10.13.2 API tests

File: [`test_app.py`](code/10_backend/test_app.py)

```python
def test_our_jwt_is_valid_for_pyjwt_and_rejects_tampering_and_expiry():
    token = make_jwt("42")
    assert pyjwt.decode(token, notes.SECRET, algorithms=["HS256"])["sub"] == "42"
    h, p, s = token.split(".")
    forged = base64.urlsafe_b64encode(json.dumps({"sub": "1", "iat": 0, "exp": 9e9}).encode()).rstrip(b"=").decode()
    with pytest.raises(Exception, match="bad signature"):
        verify_jwt(f"{h}.{forged}.{s}")
    with pytest.raises(Exception, match="expired"):
        verify_jwt(make_jwt("42", now=time.time() - 3600, ttl=60))
def test_malformed_input_gets_4xx_not_500(client):
    h = login(client)
    for bad in ["Bearer abc", "Bearer a.b.c", "Bearer e30.e30.!!!", f"Bearer {make_jwt('x')}"]:
        assert client.get("/notes", headers={"Authorization": bad}).status_code == 401
    assert client.get("/notes", params={"cursor": "nope"}, headers=h).status_code == 400
    nid = client.post("/notes", json={"title": "t"}, headers=h).json()["id"]
    assert client.patch(f"/notes/{nid}", json={"title": "x"}, headers={**h, "If-Match": "*"}).status_code == 400
def test_concurrent_retries_with_one_key_create_one_note(client):
    from concurrent.futures import ThreadPoolExecutor
    h = {**login(client), "Idempotency-Key": "same"}
    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda _: client.post("/notes", json={"title": "t"}, headers=h).json()["id"], range(8)))
    assert len(set(ids)) == 1
    assert len(client.get("/notes", headers=h).json()["items"]) == 1
def test_keyset_pagination_returns_every_note_once(client):
    h = login(client)
    for i in range(7):
        client.post("/notes", json={"title": f"n{i}"}, headers=h)
    seen, cursor = [], None
    while True:
        page = client.get("/notes", params={"limit": 3, **({"cursor": cursor} if cursor else {})}, headers=h).json()
        seen += [n["title"] for n in page["items"]]
        if not (cursor := page["next_cursor"]):
            break
    assert sorted(seen) == [f"n{i}" for i in range(7)] and len(seen) == 7
```

```text
$ pytest -q test_app.py test_backend.py
20 passed in 7.25s
```

The tests check that a JWT secret shorter than 32 bytes is refused; that the hand-written JWT verifies with PyJWT and that tampered, expired and `alg: none` tokens are rejected; that malformed tokens, cursors and `If-Match` values get 4xx; that login attempts are rate-limited; that login errors don't reveal which part was wrong; that users can't see each other's notes; idempotent replay, rejection of a reused key with a different body, and one note from 8 concurrent retries; cache invalidation after an update; 428 without `If-Match` and 412 with a stale one; that keyset pagination returns every note exactly once; 429 with `Retry-After`; and the SSE format and metrics. `test_backend.py` covers the code in 10.13.4 and 10.13.5.

### 10.13.3 Indexes, pagination and transactions

File: [`sql_demo.py`](code/10_backend/sql_demo.py). SQLite in memory with 200,000 notes; the ideas carry over to Postgres, though absolute times there include network round trips.

```python
def indexes(conn):
    q = "SELECT * FROM notes WHERE user_id = ? ORDER BY created_at DESC LIMIT 20"
    print(f"Query: latest 20 notes of one user ({N_NOTES:,} notes, {N_USERS:,} users)")
    for label, ddl in [("no index", None),
                       ("index on (user_id)", "CREATE INDEX i1 ON notes(user_id)"),
                       ("index on (user_id, created_at)", "CREATE INDEX i2 ON notes(user_id, created_at)")]:
        if ddl:
            conn.execute(ddl)
        print(f"  {label:<32}{timed(conn, q, (7,)):>8.3f} ms   plan: {plan(conn, q, (7,))}")
    q2 = "SELECT count(*) FROM notes WHERE created_at > ?"
    print(f"\nQuery filtering on created_at alone, with only the (user_id, ...) indexes:")
    print(f"  {'':<32}{timed(conn, q2, (999_000,)):>8.3f} ms   plan: {plan(conn, q2, (999_000,))}")
    conn.execute("CREATE INDEX i3 ON notes(created_at)")
    print(f"  {'after index on (created_at)':<32}{timed(conn, q2, (999_000,)):>8.3f} ms   plan: {plan(conn, q2, (999_000,))}")
```

```text
Query: latest 20 notes of one user (200,000 notes, 2,000 users)
  no index                           3.261 ms   plan: SCAN notes; USE TEMP B-TREE FOR ORDER BY
  index on (user_id)                 0.033 ms   plan: SEARCH notes USING INDEX i1 (user_id=?); USE TEMP B-TREE FOR ORDER BY
  index on (user_id, created_at)     0.009 ms   plan: SEARCH notes USING INDEX i2 (user_id=?)

Query filtering on created_at alone, with only the (user_id, ...) indexes:
                                     3.726 ms   plan: SCAN notes USING COVERING INDEX i2
  after index on (created_at)        0.002 ms   plan: SEARCH notes USING COVERING INDEX i3 (created_at>?)

N+1: 200 notes with their authors
  one query per note: 201 queries, 0.18 ms (in-process; each would be a network round trip to Postgres)
  one JOIN:           1 query,   0.08 ms
  with 0.5 ms per round trip: 101 ms vs 0.6 ms

Page 5,001 of a feed of all notes (20 per page), newest first:
  OFFSET 100,000:               0.381 ms (reads and discards 100,000 rows)
  keyset (created_at < last):   0.005 ms (seeks straight to the position)

Transactions: 4 threads each add 1 to a balance 500 times (expected 2,000)
  read-modify-write  final balance   500
  atomic UPDATE      final balance  2000

A transfer of 100 from account 2 to 1 that crashes between the two updates:
  no transaction     balances {1: 0, 2: 900}, total 900
  in a transaction   balances {1: 0, 2: 1000}, total 1000
```

The plans show what changed: without an index SQLite scans every row and sorts; with `(user_id)` it seeks but still sorts; with `(user_id, created_at)` it seeks and reads rows already in order. A filter on `created_at` alone can't seek in an index that starts with `user_id`, so it scans (here the whole index, since it covers the query) until an index on `created_at` exists. OFFSET reads 100,000 rows to skip them; the keyset query seeks. The read-modify-write workers lost about three quarters of their updates (the exact count varies by run); the single `UPDATE … SET balance = balance + 1` lost none. The transfer without a transaction lost 100 when the process failed between the two updates.

### 10.13.4 Job queue and webhooks

File: [`jobs.py`](code/10_backend/jobs.py). A queue table with leases and retries, simulated over an hour, and an HMAC-signed webhook receiver.

```python
    def claim(self, now: float):
        """Atomically take one ready job (or one whose lease expired). Postgres: SELECT ... FOR UPDATE SKIP LOCKED."""
        return self.db.execute(
            """UPDATE jobs SET status = 'running', attempts = attempts + 1, lease_until = ?
               WHERE id = (SELECT id FROM jobs
                           WHERE (status = 'queued' AND run_at <= ?) OR (status = 'running' AND lease_until < ?)
                           ORDER BY run_at LIMIT 1)
               RETURNING id, kind, payload, attempts""", (now + LEASE_S, now, now)).fetchone()

    def complete(self, job_id: int) -> None:
        self.db.execute("UPDATE jobs SET status = 'done', lease_until = NULL WHERE id = ?", (job_id,))

    def fail(self, job_id: int, attempts: int, error: str, now: float, rng: random.Random) -> None:
        if attempts >= MAX_ATTEMPTS:
            self.db.execute("UPDATE jobs SET status = 'dead', last_error = ? WHERE id = ?", (error, job_id))
        else:
            delay = rng.uniform(0, min(300, 2 * 2 ** attempts))      # full jitter, capped
            self.db.execute("UPDATE jobs SET status = 'queued', run_at = ?, last_error = ? WHERE id = ?",
                            (now + delay, error, job_id))
class Receiver:
    def __init__(self):
        self.seen: set[str] = set()

    def handle(self, body: str, header: str, now: int) -> str:
        parts = dict(kv.split("=", 1) for kv in header.split(","))
        ts, sig = int(parts["t"]), parts["v1"]
        expected = hmac.new(SECRET, f"{ts}.{body}".encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig):
            return "400 bad signature"
        if abs(now - ts) > TOLERANCE_S:
            return "400 timestamp too old"
        event_id = json.loads(body)["id"]
        if event_id in self.seen:
            return "200 duplicate, ignored"              # still 200, so the sender stops retrying
        self.seen.add(event_id)
        return "200 processed"
```

```text
Queue: 200 receipt jobs (about 20 duplicate submissions), 20% transient failures, 3 permanent failures,
5% of workers crash after sending the email but before marking the job done

  no idempotency on effects  jobs done 197, dead-lettered 3, attempts 290, emails sent 214 (should be 197)
  effects keyed by job id    jobs done 197, dead-lettered 3, attempts 290, emails sent 197 (should be 197)

Webhooks (signature over 'timestamp.body', 5-minute tolerance):
  header: t=1800000000,v1=d6ac9d915d4f09e03b3b7634...
  valid delivery                       -> 200 processed
  same event retried                   -> 200 duplicate, ignored
  body changed in transit              -> 400 bad signature
  signed with another secret           -> 400 bad signature
  captured and replayed 1 hour later   -> 400 timestamp too old
```

The duplicate submissions are ignored by the unique key. Transient failures retry with jittered backoff, so 200 jobs take 290 attempts; the 3 permanent failures are dead-lettered after 5 attempts. Workers that crash after sending leave the job leased; when the lease expires another worker runs it again. Without a unique constraint on the effect, that sends 17 extra emails; with it, each job's email is recorded once. In a real system the email provider's API would need the job id as its idempotency key, since the database constraint only protects your own records. The webhook receiver accepts a valid delivery once, acknowledges the retry without reprocessing, and rejects a changed body, the wrong secret and a replay an hour later.

### 10.13.5 Load-balancing policies

File: [`load_balancing.py`](code/10_backend/load_balancing.py). 10 servers, each running 4 requests at a time and queueing the rest; request durations are lognormal with a median of 1 s and a long tail, like model calls.

```python
        load = [running[s] + len(queues[s]) for s in range(SERVERS)]
        if policy == "random":
            s = rng.randrange(SERVERS)
        elif policy == "round robin":
            s, rr = rr, (rr + 1) % SERVERS
        elif policy == "least connections":
            s = min(range(SERVERS), key=lambda k: (load[k], rng.random()))
        else:
            a, b = rng.sample(range(SERVERS), 2)
            s = a if load[a] <= load[b] else b
        if running[s] < SLOTS:
            start(s, t, durations[i], t)
        else:
            queues[s].append((t, durations[i]))
    finish_until(float("inf"))                                      # include requests still running at the end
    assert len(latencies) == n
```

```text
10 servers x 4 concurrent requests; durations lognormal, median 1.0 s, mean 1.65 s

load  policy                   p50     p95     p99
60%   random                 1.28s   5.94s  10.86s
60%   round robin            1.10s   5.46s  10.51s
60%   least connections      1.00s   5.22s  10.28s
60%   power of two choices   1.02s   5.24s  10.28s
85%   random                 2.74s  12.59s  28.90s
85%   round robin            1.93s   9.61s  16.66s
85%   least connections      1.08s   5.30s  10.32s
85%   power of two choices   1.27s   5.55s  10.55s

With no queueing at all, the durations alone have p50 1.00 s, p95 5.18 s, p99 10.24 s.
```

At 60% load all policies are close to the no-queueing durations, except random, which already queues. At 85% load random and round robin build long queues on servers that happen to get several long requests (p95 12.6 s and 9.6 s; p99 28.9 s for random), while least connections stays at the floor (5.3 s against 5.2 s) and power of two choices is close (5.55 s). The no-queueing line in the output is calculated from the formula of the duration distribution (p95 5.18 s, p99 10.24 s); the durations drawn in the simulation have p95 5.22 s and p99 10.28 s, which is why least connections shows 10.28 s at 60% load. Every policy sees the same arrivals and durations, and requests still running when arrivals stop are finished before computing percentiles; an earlier version dropped them, which left out the longest-queued requests and understated random's p99 as 18.5 s. Round robin balances request counts but not work, because it ignores how long each request runs. The simulation gives least connections perfect, instant load information; with many balancers each seeing only its own traffic, that advantage shrinks and power of two choices is the usual choice.

### 10.13.6 Dockerfile and CI workflow

Files: [`Dockerfile`](code/10_backend/Dockerfile), [`ci.yml`](code/10_backend/ci.yml), [`requirements.txt`](code/10_backend/requirements.txt). Not run (no Docker on the test machine); the workflow file was checked to parse as YAML, and the action versions were still the latest major versions on 20 Dec 2026.

```dockerfile
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
# JWT_SECRET comes from the environment (a secrets manager in production), never from the image
# One worker: the demo keeps its database (SQLite), cache and rate-limit buckets in the process, and
# separate workers would each have their own copy. With Postgres and Redis, raise --workers or add replicas.
ENV DB_PATH=/tmp/notes.db
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

```yaml
name: notes-api
on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
          cache: pip
      - run: pip install -r code/10_backend/requirements.txt
      - run: pytest -q
        working-directory: code/10_backend

  image:
    needs: test
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v7
      - uses: docker/setup-buildx-action@v4
      - uses: docker/login-action@v4
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - uses: docker/build-push-action@v7
        with:
          context: code/10_backend
          push: true
          tags: ghcr.io/${{ github.repository }}/notes-api:${{ github.sha }}
```

The Dockerfile installs dependencies before copying the code so the dependency layer is reused when only code changes, runs as a non-root user, and takes `JWT_SECRET` from the environment. It runs one worker: the first version started two, but each worker process would have had its own in-memory database, cache and rate-limit buckets, so a user registered on one worker couldn't log in on the other. Scaling out needs the shared Postgres and Redis from the build project. The workflow runs the tests on every push and pull request and, on main only, builds the image and pushes it to GitHub Container Registry tagged with the commit SHA, using the job's built-in `GITHUB_TOKEN` with `packages: write` permission. A deploy step (to Kubernetes, Cloud Run, ECS or Fly) would follow, with a canary and rollback as in [topic 8](08-deployment.md).

## 10.14 Build project

**A notes and Q&A API with login, a Redis cache, a job queue and streaming answers.**

1. Start from [`app.py`](code/10_backend/app.py). Move storage to Postgres (SQLAlchemy or psycopg with a pool) with migrations (Alembic), and the cache and rate limiter to Redis; run both with Docker Compose.
2. Add refresh tokens stored in Postgres with rotation, and "Log in with GitHub" through OAuth with PKCE.
3. Add `POST /notes/{id}/embed` that queues a job (Postgres `SKIP LOCKED` or a Redis-based queue such as RQ or Celery): chunk, embed with a local model, store in pgvector. Jobs are idempotent and retried with backoff; failures go to a dead-letter table.
4. Add `POST /ask` that retrieves the caller's notes only and streams a model answer over SSE, with timeouts, retries and a fallback model ([topic 6](06-ai-system-design.md)), and a per-user token limit.
5. Send a signed webhook when an embedding job finishes, with retries, and write a receiver that verifies it.
6. Add JSON logs, Prometheus metrics and one alert rule on p95 latency; load-test with `locust` or `k6` at 2 instances behind nginx and compare round robin with least connections.
7. Set up GitHub Actions to run tests and an eval of `/ask`, build the image, and push it.

Done when: two instances serve the API behind a load balancer, a killed worker's job finishes on another worker without duplicate effects, the load test reports p50/p95 latency and error rate at three request rates, and CI is green.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who write SQL and Python every day but haven't built or run a web service.

### Before you start

- **From topic 6:** retries with backoff, circuit breakers and deadlines. **From topic 8:** canary releases and rollback.
- **What they already know maps directly:**

| What they know | The backend idea |
| --- | --- |
| Re-running a daily load with `MERGE` on a natural key, so a rerun doesn't double the rows | Idempotency keys and idempotent jobs |
| Incremental loads with a high-water mark (`WHERE updated_at > :last_loaded`) | Keyset (cursor) pagination |
| A sorted lookup table, `EXPLAIN` on a slow warehouse query | B-tree indexes and query plans |
| Hitting an API quota and waiting before pulling more data | Rate limits, 429 and `Retry-After` |
| p50, p95 and p99 of a distribution | Latency percentiles and why averages hide queueing |
| A scheduled job that failed overnight and was re-run | Queues, retries and dead letters |

- **Terms to explain the first time they appear:**
  - an HTTP request: method, path, headers, body;
  - a status code;
  - an endpoint;
  - a token, and why it has to be signed;
  - a worker;
  - a lease;
  - a container image.

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| Retrying a failed POST is harmless | If the request succeeded and only the response was lost, the retry creates a second note or a second charge. Idempotency keys prevent it | [10.3](#103-api-design), Q3 |
| A JWT is encrypted, so it can carry private data | It is only base64-encoded; anyone holding it can read it. The signature stops changes, not reading | [10.4](#104-authentication-and-authorization), Q7 |
| An index makes every query on the table faster | An index on `(user_id, created_at)` can't seek on `created_at` alone (3.7 ms scan against 0.002 ms with its own index), and every index slows writes | [10.13.3](#10133-indexes-pagination-and-transactions) |
| A database transaction makes concurrent updates safe | Under Postgres's default Read Committed, read-modify-write in application code loses updates: a test on Postgres 18 kept 545 to 570 of 2,000 (the SQLite demo ends at about 500) | [10.5](#105-postgres-sql-and-indexes), Q12 |
| A queue delivers each message exactly once | Delivery is at-least-once. A worker crash after sending an email sent 214 emails for 197 jobs until the effect was keyed by job id | [10.7](#107-queues-background-jobs-and-webhooks), Q17 |
| Round robin spreads load evenly | It spreads request counts, not work. At 85% load, p95 was 9.6 s with round robin and 5.3 s with least connections | [10.13.5](#10135-load-balancing-policies), Q22 |

### The hardest idea, explained

**Why a retried request or a redelivered job must be safe to run twice.**

Start with the data pipeline version, which analysts know. A nightly job loads yesterday's orders into the warehouse. It fails halfway and is re-run. If the load is a plain `INSERT`, the orders that loaded before the failure are now in the table twice, and revenue is overstated. Teams learn to write the load as a `MERGE` (or delete-then-insert for that day) keyed on the order id. Then running it once, twice or ten times gives the same table. That property is idempotency.

A web service has the same problem in a form that is harder to see. A client sends `POST /notes`, and after 30 seconds the request times out. From the client's side, two different things look identical:
- the request never reached the server, so nothing was created;
- the server created the note, but the response was lost on the way back.

The client can't tell which happened, so it retries, and in the second case the retry creates a duplicate. No protocol can remove this ambiguity over an unreliable network, so the server must make the retry harmless:
- **Requests:** the client sends an `Idempotency-Key`. The server records the key in the same transaction as the note and returns the stored result on a retry. In [10.13.2](#10132-api-tests), 8 concurrent requests with one key created one note.
- **Jobs:** queues redeliver a job whose worker crashed before acknowledging it. Every side effect is keyed by job id with a unique constraint, which is the `MERGE` key again. In [10.13.4](#10134-job-queue-and-webhooks), 5% of workers crashing after sending gave 214 emails for 197 jobs; keyed by job id, 197.
- **Calls to other systems:** your unique constraint protects only your database. The email provider or payment API needs the key too, or its side of the effect can still happen twice.

The question to ask of any endpoint or job: "what happens if this runs twice?"

### Exercises

**1. By hand: a token bucket.** A user's bucket holds at most 10 tokens and refills at 2 tokens per second; each request takes one. The bucket is full at t = 0, when the client sends 15 requests at once. It then sends one request every 0.25 s, from t = 0.25 to t = 5.0 (20 more requests). How many requests are accepted in total? What `Retry-After` does the request at t = 0.25 get? With a fixed window of 10 requests per 5 seconds instead, what is the most a client could send in one second?

<details>
<summary>Answer</summary>

- **At t = 0:** 10 accepted, 5 rejected; the bucket is empty.
- **From t = 0.25:** each 0.25 s adds 0.5 token, so every second request finds a full token. The requests at 0.5, 1.0, …, 5.0 are accepted: 10 of 20.
- **Total:** 20 accepted, 15 rejected. Over 5 seconds that is the burst (10) plus the refill (2/s × 5 s).
- **Retry-After at t = 0.25:** the bucket holds 0.5 token and needs 1, which takes 0.5 / 2 = **0.25 s**.
- **Fixed window:** a client can send 10 requests at the end of one window and 10 more at the start of the next, so **20 in about one second**, double the intended rate. The token bucket caps any period at the burst plus the refill.

Checked with the `TokenBucket` class in [`app.py`](code/10_backend/app.py) on 20 Dec 2026: 20 accepted, 15 rejected, and waits of 0.25 s and 0 s alternating from t = 0.25.

</details>

**2. Change a script: more worker crashes.** In [`jobs.py`](code/10_backend/jobs.py), workers crash after sending the email in 5% of successful attempts (`if rng.random() < 0.05:` inside `run`). Change it to 0.20. Predict how many emails go out without idempotent effects, and with them.

<details>
<summary>Answer</summary>

Run on 20 Dec 2026 (the script's header line still says 5%, because it is printed as fixed text):

```text
  no idempotency on effects  jobs done 196, dead-lettered 4, attempts 333, emails sent 252 (should be 196)
  effects keyed by job id    jobs done 196, dead-lettered 4, attempts 333, emails sent 196 (should be 196)
```

- **Without idempotent effects,** 56 extra emails go out for 196 jobs, against 17 at a 5% crash rate.
- **With effects keyed by job id,** it is exactly one email per completed job, whatever the crash rate.
- **Attempts rise from 290 to 333,** because every crash leaves the job leased until the lease expires and another worker runs it.
- **One more job is dead-lettered:** the random sequence changes, and in this run another job used up its 5 attempts.

The crash rate changes the cost of a missing constraint, but not the fix. That is why the constraint belongs in the design from the start, not after duplicates show up in production.

</details>

**3. Design: put the churn model behind an API.** Your team's churn model runs in a notebook every Monday. The product team wants the CRM to show each customer's churn risk on their page (about 50 page views a second at peak), with a sentence from an LLM explaining the main reasons. Sketch the design.

<details>
<summary>Answer</summary>

- **Compute scores in batch, not per request:**
  - Move the notebook to a scheduled job that writes `(customer_id, score_date, model_version, score, top_features)` to a Postgres table, with a unique key on `(customer_id, score_date, model_version)`.
  - The load is an upsert, so a re-run is idempotent.
  - At 50 reads a second, a lookup by primary key is cheap; no model runs in the request path.
- **The API:**
  - `GET /v1/customers/{id}/churn-risk` returns the score, the score date and the model version, so the CRM can show how fresh it is.
  - It needs a service token scoped to read scores. Check that the caller's tenant owns the customer, and return 404 otherwise.
  - Rate-limit per client, and cache in Redis with a TTL until the next scoring run.
- **The explanation:**
  - Generate it in the batch job from `top_features`, or on first request and then cache it by `(customer_id, score_date, model_version)`.
  - Don't make the page wait on a model call: if the text isn't ready, show the score without it.
  - Pass only the feature names and values the CRM user may see.
  - Check the explanations with an eval: does the sentence match the top features ([topic 4](04-evals.md))?
- **Operations:**
  - Alert if the scoring job didn't run, or if the score distribution shifts sharply.
  - Track the endpoint's error rate and p95 latency.
  - Log the model version with every response, so a complaint can be traced to the model that produced the score.

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"A customer was charged twice. The logs show two identical POSTs 30 seconds apart. What happened, and how do you prevent it?"**
   - The first request timed out on the client after the server had charged, so the client retried.
   - Fix it with an idempotency key stored in the same transaction as the charge, and passed to the payment provider too.
2. **"Our feed endpoint gets slower the further users scroll. Why, and what do you change?"**
   - OFFSET reads and discards every skipped row.
   - Use keyset pagination on `(created_at, id)` with a matching index, and confirm the change with `EXPLAIN ANALYZE`.
3. **"Why does a long report export go to a queue instead of running in the request?"**
   - Timeouts at the load balancer and client.
   - A database connection and memory held for minutes.
   - No way to resume after a failure.
   - With a job: 202 and a job id, streaming to object storage, and progress the client can poll.

---

[← Back to contents](README.md) · Previous: [← 9. Fine-tuning](09-fine-tuning.md) · Next: [11. Frameworks →](11-frameworks.md)
