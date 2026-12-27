"""Experiments for the topic 10 video, on a real Postgres and Redis. Results go to backend_figures.json.

  python backend_figures.py                 all parts, one after the other (about two minutes)
  python backend_figures.py index queue     only these parts

Needs postgres, redis-server, psycopg, redis, fastapi, uvicorn and httpx in one environment. The servers run in a
temporary folder, listen only on this computer, and are stopped at the end.
"""
import asyncio
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import redis

BIN, OUT = Path(sys.prefix) / "bin", Path(__file__).with_suffix(".json")
PG, RD = 55432, 56379
DSN = f"host=127.0.0.1 port={PG} user=shop dbname=postgres"
ORDERS, CUSTOMERS = 1_000_000, 5_000
ms = lambda t: round(t * 1000, 3)
med = lambda f, n=30: ms(statistics.median(f() for _ in range(n)))


def clock(f) -> float:
    t = time.perf_counter()
    f()
    return time.perf_counter() - t


def db(auto=True):
    return psycopg.connect(DSN, autocommit=auto)


def together(n, f):
    """Runs f(i) in n threads that start at the same moment."""
    gate = threading.Barrier(n)
    def go(i):
        gate.wait()
        return f(i)
    with ThreadPoolExecutor(n) as p:
        return list(p.map(go, range(n)))


def orders(c):
    c.execute("DROP TABLE IF EXISTS orders, customers")
    c.execute("CREATE TABLE customers (id int PRIMARY KEY, name text NOT NULL)")
    c.execute("INSERT INTO customers SELECT i, 'customer ' || i FROM generate_series(1, %s) i" % CUSTOMERS)
    c.execute("SELECT setseed(0.5)")
    c.execute("CREATE TABLE orders (id bigserial PRIMARY KEY, customer_id int NOT NULL, created_at timestamptz NOT NULL, total numeric NOT NULL, item text NOT NULL)")
    c.execute(f"INSERT INTO orders (customer_id, created_at, total, item) SELECT 1 + floor(random() * {CUSTOMERS})::int, now() - random() * interval '365 days', "
              f"round((random() * 200)::numeric, 2), 'item ' || i FROM generate_series(1, {ORDERS}) i")
    c.execute("VACUUM ANALYZE orders")


def explain(c, q):
    c.execute(q)
    p = c.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + q).fetchone()[0][0]["Plan"]
    nodes, todo = [], [p]
    while todo:
        x = todo.pop(0)
        nodes.append(x["Node Type"])
        todo += x.get("Plans", [])
    return {"ms": med(lambda: clock(lambda: c.execute(q).fetchall()), 15), "pages": p["Shared Hit Blocks"] + p["Shared Read Blocks"], "plan": nodes}


def index():
    """The latest 20 orders of one customer; a filter on the date alone; the cost for writes."""
    c = db()
    orders(c)
    q = "SELECT * FROM orders WHERE customer_id = 7 ORDER BY created_at DESC LIMIT 20"
    day = "SELECT count(*), sum(total) FROM orders WHERE created_at > now() - interval '1 hour'"
    out = {"orders": ORDERS, "customers": CUSTOMERS, "version": c.execute("SHOW server_version").fetchone()[0], "none": explain(c, q)}
    c.execute("CREATE INDEX a ON orders (customer_id)")
    out["customer"] = explain(c, q)
    c.execute("DROP INDEX a")
    c.execute("CREATE INDEX b ON orders (customer_id, created_at)")
    c.execute("VACUUM ANALYZE orders")
    out["both"], out["date_wrong_index"] = explain(c, q), explain(c, day)
    c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off; SET enable_indexonlyscan = off")
    out["date_full_scan"] = explain(c, day)
    c.execute("RESET ALL")
    c.execute("CREATE INDEX d ON orders (created_at)")
    out["date_own_index"] = explain(c, day)
    out["index_mb"] = round(c.execute("SELECT pg_relation_size('b')").fetchone()[0] / 1e6, 1)
    out["table_mb"] = round(c.execute("SELECT pg_relation_size('orders')").fetchone()[0] / 1e6, 1)
    w = {}
    for n in (0, 1, 3, 5):
        runs = []
        for _ in range(3):
            c.execute("DROP TABLE IF EXISTS w; CREATE TABLE w (LIKE orders)")
            for k in ["customer_id", "created_at", "total", "item", "customer_id, created_at"][:n]:
                c.execute(f"CREATE INDEX ON w ({k})")
            runs.append(clock(lambda: c.execute("INSERT INTO w SELECT * FROM orders LIMIT 100000")))
        w[n] = ms(statistics.median(runs))
    c.execute("DROP TABLE w")
    out["insert_100k_ms_by_indexes"] = w
    return out


def pages():
    """Page n of all orders, newest first: OFFSET against continuing after the last row. Also N+1 queries and new connections."""
    c = db()
    if not c.execute("SELECT to_regclass('orders')").fetchone()[0]:
        orders(c)
    c.execute("DROP INDEX IF EXISTS d; CREATE INDEX d ON orders (created_at DESC, id DESC)")
    c.execute("VACUUM ANALYZE orders")
    rows = []
    for page in (1, 100, 1000, 5001, 25000):
        off = (page - 1) * 20
        last = c.execute("SELECT created_at, id FROM orders ORDER BY created_at DESC, id DESC OFFSET %s LIMIT 1", (max(0, off - 1),)).fetchone()
        a = med(lambda: clock(lambda: c.execute("SELECT * FROM orders ORDER BY created_at DESC, id DESC OFFSET %s LIMIT 20", (off,)).fetchall()), 7)
        b = med(lambda: clock(lambda: c.execute("SELECT * FROM orders WHERE (created_at, id) < (%s, %s) ORDER BY created_at DESC, id DESC LIMIT 20", last).fetchall()), 15)
        rows.append({"page": page, "offset_ms": a, "keyset_ms": b})
    ids = [r[0] for r in c.execute("SELECT customer_id FROM orders ORDER BY created_at DESC, id DESC LIMIT 200")]
    def loop():
        c.execute("SELECT * FROM orders ORDER BY created_at DESC, id DESC LIMIT 200").fetchall()
        for i in ids:
            c.execute("SELECT name FROM customers WHERE id = %s", (i,)).fetchone()
    join = lambda: c.execute("SELECT o.*, k.name FROM orders o JOIN customers k ON k.id = o.customer_id ORDER BY o.created_at DESC, o.id DESC LIMIT 200").fetchall()
    def fresh():
        with db() as n:
            n.execute("SELECT 1").fetchone()
    return {"pages": rows, "n1_queries": 201, "n1_ms": med(lambda: clock(loop), 9), "join_ms": med(lambda: clock(join), 9),
            "new_connection_ms": med(lambda: clock(fresh), 20), "open_connection_ms": med(lambda: clock(lambda: c.execute("SELECT 1").fetchone()), 100)}


def stock():
    """4 workers sell 500 pieces each; the stock starts at 2,000 and should end at 0."""
    c = db()
    c.execute("DROP TABLE IF EXISTS stock; CREATE TABLE stock (id int PRIMARY KEY, n int NOT NULL)")
    c.execute("INSERT INTO stock VALUES (1, 2000)")
    READ, WRITE = "SELECT n FROM stock WHERE id = 1", "UPDATE stock SET n = %s WHERE id = 1"
    def worker(mode):
        w, tries = db(), 0
        for _ in range(500):
            if mode == "one statement":
                w.execute("UPDATE stock SET n = n - 1 WHERE id = 1")
                continue
            while True:
                tries += 1
                try:
                    with w.transaction():
                        if mode == "repeatable read":
                            w.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                        n = w.execute(READ + (" FOR UPDATE" if mode == "lock" else "")).fetchone()[0]
                        w.execute(WRITE, (n - 1,))
                    break
                except psycopg.errors.SerializationFailure:
                    pass
        w.close()
        return tries
    out = {}
    for mode in ("read and write", "lock", "repeatable read", "one statement"):
        out[mode] = []
        for _ in range(3):
            c.execute(WRITE, (2000,))
            t = time.perf_counter()
            tries = sum(together(4, lambda i: worker(mode)))
            out[mode].append({"left": c.execute(READ).fetchone()[0], "s": round(time.perf_counter() - t, 2), "tries": tries})
    return out


def crash():
    """A gift card of 100 is moved to an order; the process is really killed between the two updates."""
    c, out = db(), {}
    for tx in (False, True):
        c.execute("DROP TABLE IF EXISTS money; CREATE TABLE money (id text PRIMARY KEY, n int NOT NULL)")
        c.execute("INSERT INTO money VALUES ('card', 100), ('order', 0)")
        src = f"""import psycopg, os, signal
c = psycopg.connect({DSN!r}, autocommit={not tx})
c.execute("UPDATE money SET n = n - 100 WHERE id = 'card'")
os.kill(os.getpid(), signal.SIGKILL)"""
        code = subprocess.run([sys.executable, "-c", src]).returncode
        time.sleep(.3)
        out["transaction" if tx else "none"] = {"exit": code, **dict(c.execute("SELECT id, n FROM money").fetchall())}
    return out


def idem():
    """8 identical payment requests at the same moment, 100 rounds: how many charges are made?"""
    c, out = db(), {}
    for mode in ("no key", "look first", "unique key"):
        c.execute("DROP TABLE IF EXISTS charges; CREATE TABLE charges (id bigserial, key text, amount int)")
        if mode == "unique key":
            c.execute("CREATE UNIQUE INDEX ON charges (key)")
        conns = [db() for _ in range(8)]
        per = []
        for r in range(100):
            k = f"order-{r}"
            def pay(i):
                w = conns[i]
                if mode == "look first" and w.execute("SELECT 1 FROM charges WHERE key = %s", (k,)).fetchone():
                    return
                w.execute("INSERT INTO charges (key, amount) VALUES (%s, 49)" + (" ON CONFLICT (key) DO NOTHING" if mode == "unique key" else ""), (k,))
            together(8, pay)
            per.append(c.execute("SELECT count(*) FROM charges WHERE key = %s", (k,)).fetchone()[0])
        out[mode] = {"charges": sum(per), "rounds_with_more_than_one": sum(p > 1 for p in per), "most": max(per)}
        [w.close() for w in conns]
    return out


def queue():
    """200 jobs of 20 ms in a Postgres table, taken by 1 to 8 workers in three ways."""
    c, out = db(), {}
    for mode, lock in (("no lock", ""), ("wait", "FOR UPDATE"), ("skip", "FOR UPDATE SKIP LOCKED")):
        out[mode] = []
        for n in (1, 2, 4, 8):
            c.execute("DROP TABLE IF EXISTS jobs, sent; CREATE TABLE jobs (id int PRIMARY KEY, done bool NOT NULL DEFAULT false); CREATE TABLE sent (job int)")
            c.execute("INSERT INTO jobs SELECT i FROM generate_series(1, 200) i; ANALYZE jobs")
            def work(_):
                w = db()
                while True:
                    with w.transaction():
                        j = w.execute(f"SELECT id FROM jobs WHERE NOT done ORDER BY id LIMIT 1 {lock}").fetchone()
                        if j:
                            time.sleep(.02)
                            w.execute("INSERT INTO sent VALUES (%s)", j)
                            w.execute("UPDATE jobs SET done = true WHERE id = %s", j)
                    if not j and not w.execute("SELECT 1 FROM jobs WHERE NOT done LIMIT 1").fetchone():
                        return w.close()
            t = time.perf_counter()
            together(n, work)
            out[mode].append({"workers": n, "s": round(time.perf_counter() - t, 2), "emails": c.execute("SELECT count(*) FROM sent").fetchone()[0]})
    return out


def cache():
    """Redis against a query that adds up a day; 100 requests when a popular key expires; hits by lifetime."""
    c, r = db(), redis.Redis(port=RD)
    if not c.execute("SELECT to_regclass('orders')").fetchone()[0]:
        orders(c)
    slow = "SELECT customer_id, sum(total) FROM orders WHERE created_at > now() - interval '30 days' GROUP BY 1 ORDER BY 2 DESC LIMIT 10"
    val = json.dumps([[a, float(b)] for a, b in c.execute(slow).fetchall()])
    r.set("top", val)
    out = {"query_ms": med(lambda: clock(lambda: c.execute(slow).fetchall()), 9), "redis_ms": med(lambda: clock(lambda: r.get("top")), 200)}
    conns = [db() for _ in range(50)]
    for mode in ("no lock", "lock"):
        r.flushall()
        asked = []
        def ask(i):
            t = time.perf_counter()
            while (v := r.get("top")) is None:
                if mode == "no lock" or r.set("lock", i, nx=True, ex=5):
                    if mode == "lock" and r.get("top") is not None:      # filled between the look and the lock
                        break
                    asked.append(i)
                    r.set("top", json.dumps([[a, float(b)] for a, b in conns[i].execute(slow).fetchall()]), ex=60)
                    r.delete("lock")
                    break
                time.sleep(.005)
            return time.perf_counter() - t
        times = sorted(together(50, ask))
        out["stampede " + mode] = {"requests": 50, "queries": len(asked), "median_ms": ms(statistics.median(times)), "slowest_ms": ms(times[-1])}
    # simulated: 10 requests a second for a day, 5,000 products, popularity 1/rank
    rng, P = random.Random(0), 5000
    seq = rng.choices(range(P), [1 / (i + 1) for i in range(P)], k=200_000)
    out["hits"] = []
    for ttl in (1, 10, 60, 300, 1800):
        until, hit, t = {}, 0, 0.0
        for k in seq:
            t += .1
            if until.get(k, 0) > t:
                hit += 1
            else:
                until[k] = t + ttl
        out["hits"].append({"ttl": ttl, "hit": round(hit / len(seq), 3)})
    return out


def password():
    """Guesses per second on one core: a fast hash against scrypt with the values that OWASP recommends."""
    n = 300_000
    fast = n / clock(lambda: [hashlib.sha256(b"salt%d" % i).digest() for i in range(n)])
    slow = statistics.median(clock(lambda: hashlib.scrypt(b"secret", salt=os.urandom(16), n=2 ** 17, r=8, p=1, maxmem=2 ** 28)) for _ in range(7))
    return {"sha256_per_s": round(fast), "scrypt_s": round(slow, 3), "scrypt_per_s": round(1 / slow, 1)}


APP = '''
import asyncio, json, time
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
app = FastAPI()
@app.get("/blocking")
async def blocking():
    time.sleep(.5); return 1
@app.get("/waiting")
async def waiting():
    await asyncio.sleep(.5); return 1
@app.get("/healthz")
async def health(): return 1
WORDS = 240
async def model():
    await asyncio.sleep(.5)
    for i in range(WORDS):
        yield f"word{i} "
        await asyncio.sleep(.02)
@app.get("/full")
async def full(): return "".join([w async for w in model()])
@app.get("/stream")
async def stream():
    async def ev():
        async for w in model(): yield "data: " + json.dumps(w) + "\\n\\n"
    return StreamingResponse(ev(), media_type="text/event-stream")
'''


def web():
    """A real FastAPI server: 10 requests that wait for a (simulated) model, and one answer in one piece or streamed."""
    import httpx
    d = tempfile.mkdtemp()
    Path(d, "shop.py").write_text(APP)
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "shop:app", "--port", "58000", "--log-level", "error"], cwd=d)
    u, out = "http://127.0.0.1:58000", {}
    async def run():
        async with httpx.AsyncClient(timeout=60, limits=httpx.Limits(max_connections=50)) as h:
            for _ in range(100):
                try:
                    await h.get(u + "/healthz"); break
                except httpx.ConnectError:
                    await asyncio.sleep(.1)
            async def one(path, delay=0):
                await asyncio.sleep(delay)
                t = time.perf_counter(); await h.get(u + path); return time.perf_counter() - t
            for path in ("/blocking", "/waiting"):
                t = time.perf_counter()
                *each, health = await asyncio.gather(*[one(path) for _ in range(10)], one("/healthz", .1))
                out[path[1:]] = {"all_s": round(time.perf_counter() - t, 2), "each_s": sorted(round(e, 2) for e in each), "health_s": round(health, 3)}
            out["full_s"] = round(await one("/full"), 2)
            t = time.perf_counter(); first = None
            async with h.stream("GET", u + "/stream") as s:
                async for line in s.aiter_lines():
                    first = first or (time.perf_counter() - t if line else None)
            out["first_word_s"], out["stream_s"] = round(first, 2), round(time.perf_counter() - t, 2)
    try:
        asyncio.run(run())
    finally:
        p.terminate(); p.wait(); shutil.rmtree(d)
    return out


def migrate():
    """The shop keeps writing orders while an index is built on 3 million rows: how long does the longest write wait?"""
    c, out = db(), {}
    c.execute("DROP TABLE IF EXISTS big; CREATE TABLE big (id bigserial PRIMARY KEY, customer_id int, item text)")
    c.execute("INSERT INTO big (customer_id, item) SELECT (random() * 5000)::int, md5(i::text) FROM generate_series(1, 3000000) i")
    c.execute("VACUUM ANALYZE big")
    for mode in ("", "CONCURRENTLY"):
        stop, waits, w = threading.Event(), [], db()
        t0 = time.perf_counter()
        def write():
            while not stop.is_set():
                s = time.perf_counter()
                w.execute("INSERT INTO big (customer_id, item) VALUES (1, 'x')")
                waits.append([round(s - t0, 3), ms(time.perf_counter() - s)])
                time.sleep(.01)
        th = threading.Thread(target=write); th.start()
        time.sleep(.5)
        build = clock(lambda: c.execute(f"CREATE INDEX {mode} big_i ON big (item)"))
        time.sleep(.5); stop.set(); th.join(); w.close()
        c.execute("DROP INDEX big_i")
        out[mode.lower() or "normal"] = {"build_s": round(build, 2), "longest_wait_ms": max(x[1] for x in waits), "median_ms": statistics.median(x[1] for x in waits), "writes": len(waits)}
    c.execute("DROP TABLE big")
    return out


PARTS = [index, pages, stock, crash, idem, queue, cache, password, web, migrate]

if __name__ == "__main__":
    todo = [p for p in PARTS if len(sys.argv) == 1 or p.__name__ in sys.argv[1:]]
    tmp = tempfile.mkdtemp(prefix="shop-")
    env = {**os.environ, "LC_ALL": "C"}
    subprocess.run([BIN / "initdb", "-D", f"{tmp}/pg", "-U", "shop", "-A", "trust", "-E", "UTF8"], check=True, stdout=subprocess.DEVNULL, env=env)
    subprocess.run([BIN / "pg_ctl", "-D", f"{tmp}/pg", "-w", "-l", f"{tmp}/log", "-o", f"-p {PG} -h 127.0.0.1 -k {tmp} -c shared_buffers=512MB", "start"], check=True, stdout=subprocess.DEVNULL, env=env)
    rd = subprocess.Popen([BIN / "redis-server", "--port", str(RD), "--bind", "127.0.0.1", "--save", "", "--dir", tmp], stdout=subprocess.DEVNULL)
    try:
        for p in todo:
            t = time.perf_counter()
            r = p()
            all_ = json.loads(OUT.read_text()) if OUT.exists() else {}
            all_[p.__name__] = r
            OUT.write_text(json.dumps(all_, indent=1))
            print(f"{p.__name__} ({time.perf_counter() - t:.0f} s)", json.dumps(r), flush=True)
    finally:
        rd.terminate(); rd.wait()
        subprocess.run([BIN / "pg_ctl", "-D", f"{tmp}/pg", "-m", "immediate", "stop"], stdout=subprocess.DEVNULL)
        shutil.rmtree(tmp)
