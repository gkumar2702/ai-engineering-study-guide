"""SQL behaviour that backend interviews ask about, measured on SQLite (the same ideas apply to Postgres):
indexes and query plans, the leading-column rule, the N+1 query problem, OFFSET vs keyset pagination,
and transactions (lost updates and atomic transfers).
Run: python sql_demo.py
"""
import os
import random
import sqlite3
import statistics
import tempfile
import threading
import time

N_USERS, N_NOTES = 2_000, 200_000


def build(conn):
    conn.executescript("""
        CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE notes (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, created_at REAL NOT NULL, title TEXT);
    """)
    rng = random.Random(0)
    conn.executemany("INSERT INTO users VALUES (?, ?)", [(i, f"user{i}") for i in range(N_USERS)])
    conn.executemany("INSERT INTO notes (user_id, created_at, title) VALUES (?, ?, ?)",
                     [(rng.randrange(N_USERS), rng.random() * 1e6, f"note {i}") for i in range(N_NOTES)])
    conn.commit()


def timed(conn, sql, args=(), reps=30) -> float:
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        conn.execute(sql, args).fetchall()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def plan(conn, sql, args=()) -> str:
    return "; ".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, args))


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


def n_plus_one(conn):
    notes = conn.execute("SELECT id, user_id FROM notes ORDER BY id LIMIT 200").fetchall()
    start = time.perf_counter()
    queries = 1
    for _, uid in notes:                                       # one extra query per row
        conn.execute("SELECT name FROM users WHERE id = ?", (uid,)).fetchone()
        queries += 1
    loop_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    conn.execute("SELECT n.id, u.name FROM notes n JOIN users u ON u.id = n.user_id ORDER BY n.id LIMIT 200").fetchall()
    join_ms = (time.perf_counter() - start) * 1000
    print(f"\nN+1: 200 notes with their authors")
    print(f"  one query per note: {queries} queries, {loop_ms:.2f} ms (in-process; each would be a network round trip to Postgres)")
    print(f"  one JOIN:           1 query,   {join_ms:.2f} ms")
    rtt = 0.5                                                  # ms per round trip to a database in the same region
    print(f"  with {rtt} ms per round trip: {queries * rtt + loop_ms:.0f} ms vs {rtt + join_ms:.1f} ms")


def pagination(conn):
    print("\nPage 5,001 of a feed of all notes (20 per page), newest first:")
    off = "SELECT id, created_at FROM notes ORDER BY created_at DESC LIMIT 20 OFFSET ?"
    last = conn.execute("SELECT created_at FROM notes ORDER BY created_at DESC LIMIT 1 OFFSET ?", (99_999,)).fetchone()[0]
    key = "SELECT id, created_at FROM notes WHERE created_at < ? ORDER BY created_at DESC LIMIT 20"
    print(f"  OFFSET 100,000:            {timed(conn, off, (100_000,), 10):8.3f} ms (reads and discards 100,000 rows)")
    print(f"  keyset (created_at < last): {timed(conn, key, (last,), 10):7.3f} ms (seeks straight to the position)")


def transactions():
    path = os.path.join(tempfile.mkdtemp(), "bank.db")
    setup = sqlite3.connect(path)
    setup.executescript("PRAGMA journal_mode=WAL; CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER NOT NULL);"
                        "INSERT INTO accounts VALUES (1, 0), (2, 1000);")
    setup.commit()

    def worker(mode: str, n: int):
        conn = sqlite3.connect(path, timeout=30, isolation_level=None)
        for _ in range(n):
            if mode == "read-modify-write":                  # read, compute in the app, write back
                bal = conn.execute("SELECT balance FROM accounts WHERE id = 1").fetchone()[0]
                time.sleep(0)                                # let other threads interleave here
                conn.execute("UPDATE accounts SET balance = ? WHERE id = 1", (bal + 1,))
            else:                                            # one atomic statement
                conn.execute("UPDATE accounts SET balance = balance + 1 WHERE id = 1")
        conn.close()

    print("\nTransactions: 4 threads each add 1 to a balance 500 times (expected 2,000)")
    for mode in ("read-modify-write", "atomic UPDATE"):
        setup.execute("UPDATE accounts SET balance = 0 WHERE id = 1")
        setup.commit()
        threads = [threading.Thread(target=worker, args=(mode, 500)) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        print(f"  {mode:<18} final balance {setup.execute('SELECT balance FROM accounts WHERE id = 1').fetchone()[0]:>5}")

    print("\nA transfer of 100 from account 2 to 1 that crashes between the two updates:")
    for use_tx in (False, True):
        setup.execute("UPDATE accounts SET balance = CASE id WHEN 1 THEN 0 ELSE 1000 END")
        setup.commit()
        conn = sqlite3.connect(path, isolation_level=None)
        try:
            if use_tx:
                conn.execute("BEGIN")
            conn.execute("UPDATE accounts SET balance = balance - 100 WHERE id = 2")
            raise RuntimeError("process crashed")
        except RuntimeError:
            if use_tx:
                conn.execute("ROLLBACK")
        rows = dict(setup.execute("SELECT id, balance FROM accounts").fetchall())
        print(f"  {'in a transaction' if use_tx else 'no transaction':<18} balances {rows}, total {sum(rows.values())}")


if __name__ == "__main__":
    conn = sqlite3.connect(":memory:")
    build(conn)
    indexes(conn)
    n_plus_one(conn)
    pagination(conn)
    transactions()
