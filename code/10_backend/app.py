"""Notes API: the backend pieces an AI service needs, in one small FastAPI app.

- Auth: passwords hashed with scrypt; HS256 JWT access tokens written from scratch (and checked against PyJWT in tests)
- Postgres-style schema in SQLite: foreign keys, a composite index for the list query, keyset pagination
- Cache-aside reads with a TTL cache that has Redis's get / set(ex=) / delete interface
- Per-user token-bucket rate limiting with 429 and Retry-After
- Idempotency keys on POST, optimistic concurrency with ETag / If-Match on PATCH
- Server-sent events (SSE) for a streamed response
- JSON logs with a request id, and Prometheus-format metrics
Run the walkthrough: python app.py        Serve: uvicorn app:app --reload
Needs: pip install fastapi uvicorn httpx
"""
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import sqlite3
import threading
import time
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

def load_secret(value: str | None) -> bytes:
    """HS256 needs a key of at least 32 bytes (RFC 7518 section 3.2). Make one with secrets.token_urlsafe(32)."""
    key = (value or "dev-only-secret-change-me-32-bytes-or-more").encode()   # from a secrets manager in production
    if len(key) < 32:
        raise ValueError(f"JWT_SECRET is {len(key)} bytes; HS256 needs at least 32")
    return key


SECRET = load_secret(os.environ.get("JWT_SECRET"))
TOKEN_TTL_S = 900


# ---- auth ----------------------------------------------------------------------------------------------
def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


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


# ---- storage ---------------------------------------------------------------------------------------------
SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE, password TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL, body TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS notes_by_user_time ON notes(user_id, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS idempotency (
    user_id INTEGER NOT NULL, key TEXT NOT NULL, request_hash TEXT NOT NULL, response TEXT NOT NULL,
    created_at REAL NOT NULL, PRIMARY KEY (user_id, key));
"""


class DB:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()

    def query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    def transaction(self, statements: list[tuple[str, tuple]]) -> list[int]:
        """Run statements atomically; return lastrowid of each. Either all apply or none do."""
        with self.lock:
            cur = self.conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                ids = []
                for sql, args in statements:
                    cur.execute(sql, args)
                    ids.append(cur.lastrowid)
                cur.execute("COMMIT")
                return ids
            except Exception:
                cur.execute("ROLLBACK")
                raise


class TTLCache:
    """In-process stand-in with the redis-py calls used here: get, set(key, value, ex=seconds), delete."""

    def __init__(self):
        self.data: dict[str, tuple[float, str]] = {}
        self.hits = self.misses = 0

    def get(self, key: str) -> str | None:
        item = self.data.get(key)
        if item and item[0] > time.time():
            self.hits += 1
            return item[1]
        self.data.pop(key, None)
        self.misses += 1
        return None

    def set(self, key: str, value: str, ex: int) -> None:
        self.data[key] = (time.time() + ex, value)

    def delete(self, key: str) -> None:
        self.data.pop(key, None)


class TokenBucket:
    def __init__(self, rate: float, burst: int):
        self.rate, self.burst, self.buckets = rate, burst, {}

    def take(self, key: str, now: float) -> float:
        """0 if allowed, otherwise seconds until a token is available."""
        tokens, last = self.buckets.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if tokens >= 1:
            self.buckets[key] = (tokens - 1, now)
            return 0.0
        self.buckets[key] = (tokens, now)
        return (1 - tokens) / self.rate


class Metrics:
    BUCKETS = (0.005, 0.01, 0.05, 0.1, 0.5, 1.0)

    def __init__(self):
        self.requests: dict[tuple[str, int], int] = {}
        self.latency = [0] * (len(self.BUCKETS) + 1)
        self.latency_sum = 0.0

    def observe(self, route: str, status: int, seconds: float) -> None:
        self.requests[(route, status)] = self.requests.get((route, status), 0) + 1
        self.latency[next((i for i, b in enumerate(self.BUCKETS) if seconds <= b), len(self.BUCKETS))] += 1
        self.latency_sum += seconds

    def render(self, cache: TTLCache) -> str:
        lines = ["# TYPE http_requests_total counter"]
        lines += [f'http_requests_total{{route="{r}",status="{s}"}} {n}' for (r, s), n in sorted(self.requests.items())]
        lines.append("# TYPE http_request_duration_seconds histogram")
        cum = 0
        for b, n in zip(list(self.BUCKETS) + ["+Inf"], self.latency):
            cum += n
            lines.append(f'http_request_duration_seconds_bucket{{le="{b}"}} {cum}')
        lines += [f"http_request_duration_seconds_sum {self.latency_sum:.6f}",
                  f"http_request_duration_seconds_count {cum}",
                  f"cache_hits_total {cache.hits}", f"cache_misses_total {cache.misses}"]
        return "\n".join(lines) + "\n"


# ---- app ------------------------------------------------------------------------------------------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({"level": record.levelname, "msg": record.getMessage(), **getattr(record, "extra", {})})


log = logging.getLogger("notes")
_handler = logging.StreamHandler()
_handler.setFormatter(JsonFormatter())
log.addHandler(_handler)
log.setLevel(logging.INFO)


def create_app(db_path: str = ":memory:", rate: float = 5.0, burst: int = 10) -> FastAPI:
    app = FastAPI(title="Notes API")
    app.state.db, app.state.cache = DB(db_path), TTLCache()
    app.state.limiter, app.state.metrics = TokenBucket(rate, burst), Metrics()
    dummy_hash = hash_password("not-a-real-password")       # checked for unknown emails so both paths take as long

    @app.middleware("http")
    async def observe(request: Request, call_next):
        rid = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        route = request.scope.get("route").path if request.scope.get("route") else "unmatched"
        app.state.metrics.observe(route, response.status_code, elapsed)
        response.headers["X-Request-ID"] = rid
        log.info("request", extra={"extra": {"request_id": rid, "method": request.method, "route": route,
                                             "status": response.status_code, "ms": round(elapsed * 1000, 2)}})
        return response

    def current_user(request: Request, authorization: str = Header(default="")) -> int:
        if not authorization.startswith("Bearer "):
            raise HTTPException(401, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
        user_id = int(verify_jwt(authorization.removeprefix("Bearer "))["sub"])
        wait = app.state.limiter.take(f"user:{user_id}", time.monotonic())
        if wait:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(max(1, round(wait)))})
        return user_id

    class Credentials(BaseModel):
        email: str = Field(min_length=3, max_length=254)
        password: str = Field(min_length=8, max_length=128)

    class NoteIn(BaseModel):
        title: str = Field(min_length=1, max_length=200)
        body: str = Field(default="", max_length=20_000)

    class NotePatch(BaseModel):
        title: str | None = Field(default=None, min_length=1, max_length=200)
        body: str | None = Field(default=None, max_length=20_000)

    def note_json(row) -> dict:
        return {k: row[k] for k in ("id", "title", "body", "version", "created_at", "updated_at")}

    @app.post("/auth/register", status_code=201)
    def register(c: Credentials):
        try:
            app.state.db.transaction([("INSERT INTO users (email, password) VALUES (?, ?)",
                                       (c.email.lower(), hash_password(c.password)))])
        except sqlite3.IntegrityError:
            raise HTTPException(409, "email already registered")
        return {"email": c.email.lower()}

    @app.post("/auth/login")
    def login(c: Credentials):
        wait = app.state.limiter.take(f"login:{c.email.lower()}", time.monotonic())   # slows password guessing
        if wait:
            raise HTTPException(429, "too many login attempts", headers={"Retry-After": str(max(1, round(wait)))})
        rows = app.state.db.query("SELECT id, password FROM users WHERE email = ?", (c.email.lower(),))
        ok = check_password(c.password, rows[0]["password"] if rows else dummy_hash)
        if not rows or not ok:
            raise HTTPException(401, "invalid email or password")          # same message either way
        return {"access_token": make_jwt(str(rows[0]["id"])), "token_type": "bearer", "expires_in": TOKEN_TTL_S}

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

    @app.get("/notes")
    def list_notes(user: int = Depends(current_user), limit: int = 20, cursor: str | None = None):
        limit = max(1, min(limit, 100))
        sql, args = "SELECT * FROM notes WHERE user_id = ?", [user]
        if cursor:                              # keyset pagination: continue after the last (created_at, id) seen
            try:
                created, nid = cursor.split("_")
                args += [float(created), int(nid)]
            except ValueError:
                raise HTTPException(400, "invalid cursor")
            sql += " AND (created_at, id) < (?, ?)"
        rows = app.state.db.query(sql + " ORDER BY created_at DESC, id DESC LIMIT ?", (*args, limit + 1))
        items = [note_json(r) for r in rows[:limit]]
        nxt = f"{rows[limit - 1]['created_at']}_{rows[limit - 1]['id']}" if len(rows) > limit else None
        return {"items": items, "next_cursor": nxt}

    def load_note(user: int, note_id: int) -> dict:
        key = f"note:{user}:{note_id}"
        if (cached := app.state.cache.get(key)) is not None:
            return json.loads(cached)
        rows = app.state.db.query("SELECT * FROM notes WHERE id = ? AND user_id = ?", (note_id, user))
        if not rows:
            raise HTTPException(404, "note not found")       # 404, not 403: don't reveal that it exists
        note = note_json(rows[0])
        app.state.cache.set(key, json.dumps(note), ex=60)
        return note

    @app.get("/notes/{note_id}")
    def get_note(note_id: int, response: Response, user: int = Depends(current_user)):
        note = load_note(user, note_id)
        response.headers["ETag"] = f'"{note["version"]}"'
        return note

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

    @app.delete("/notes/{note_id}", status_code=204)
    def delete_note(note_id: int, user: int = Depends(current_user)):
        load_note(user, note_id)
        app.state.db.transaction([("DELETE FROM notes WHERE id = ? AND user_id = ?", (note_id, user))])
        app.state.cache.delete(f"note:{user}:{note_id}")

    @app.get("/notes/{note_id}/summary/stream")
    async def stream_summary(note_id: int, user: int = Depends(current_user)):
        note = load_note(user, note_id)
        words = (note["body"] or note["title"]).split()[:30]   # stands in for tokens from a model

        async def events():
            for i, w in enumerate(words):
                yield f"id: {i}\ndata: {json.dumps({'text': w + ' '})}\n\n"
                await asyncio.sleep(0)
            yield f"event: done\ndata: {json.dumps({'tokens': len(words)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/healthz")
    def health():
        app.state.db.query("SELECT 1")
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return app.state.metrics.render(app.state.cache)

    return app


app = create_app(os.environ.get("DB_PATH", ":memory:"))

if __name__ == "__main__":
    from fastapi.testclient import TestClient
    log.setLevel(logging.WARNING)
    c = TestClient(create_app(rate=2, burst=12))
    show = lambda label, r: print(f"{label:<48} {r.status_code}  {r.text[:90]}")
    show("register", c.post("/auth/register", json={"email": "asha@example.com", "password": "correct-horse"}))
    show("register again", c.post("/auth/register", json={"email": "asha@example.com", "password": "correct-horse"}))
    show("login, wrong password", c.post("/auth/login", json={"email": "asha@example.com", "password": "wrong-pass"}))
    token = c.post("/auth/login", json={"email": "asha@example.com", "password": "correct-horse"}).json()["access_token"]
    auth = {"Authorization": f"Bearer {token}"}
    print(f"{'token (header.payload.signature)':<48}      {token[:40]}...")
    show("list notes without a token", c.get("/notes"))
    r1 = c.post("/notes", json={"title": "RAG", "body": "Chunk, embed, retrieve, rerank, generate."},
                headers={**auth, "Idempotency-Key": "k-1"})
    show("create note (Idempotency-Key k-1)", r1)
    r2 = c.post("/notes", json={"title": "RAG", "body": "Chunk, embed, retrieve, rerank, generate."},
                headers={**auth, "Idempotency-Key": "k-1"})
    show(f"retry with k-1 (replayed={r2.headers.get('Idempotent-Replayed')})", r2)
    show("reuse k-1 with a different body", c.post("/notes", json={"title": "other"}, headers={**auth, "Idempotency-Key": "k-1"}))
    nid = r1.json()["id"]
    show("get note (cache miss)", c.get(f"/notes/{nid}", headers=auth))
    show("get note again (cache hit)", c.get(f"/notes/{nid}", headers=auth))
    show("patch with If-Match \"1\"", c.patch(f"/notes/{nid}", json={"title": "RAG v2"}, headers={**auth, "If-Match": '"1"'}))
    show("patch again with stale If-Match \"1\"", c.patch(f"/notes/{nid}", json={"title": "RAG v3"}, headers={**auth, "If-Match": '"1"'}))
    with c.stream("GET", f"/notes/{nid}/summary/stream", headers=auth) as s:
        events = [line for line in s.iter_lines() if line.startswith(("data:", "event:"))]
    print(f"{'stream summary (SSE)':<48} {s.status_code}  {s.headers['content-type']}, {len(events)} lines, last: {events[-1]}")
    statuses = [c.get("/notes", headers=auth).status_code for _ in range(8)]
    print(f"{'8 quick list requests (burst 12, 2/s)':<48} {statuses}")
    print("metrics excerpt:")
    for line in c.get("/metrics").text.splitlines():
        if line.startswith(("cache_", 'http_requests_total{route="/notes",')):
            print("  " + line)
