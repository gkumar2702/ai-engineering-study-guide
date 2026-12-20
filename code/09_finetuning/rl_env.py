"""An RL environment for a text-to-SQL agent, and the holes that let a policy cheat.

The environment follows the Gymnasium interface without depending on it:
  reset(seed, options) -> (observation, info)
  step(action) -> (observation, reward, terminated, truncated, info)

Each episode is one question about a small shop database. The agent acts with two
tools: ("run_sql", query) to look at the data, and ("submit", query) to give its final
query. The episode ends on submit (reward 1.0 if the checker accepts the result, else
0.0) or when the step limit is reached (truncated, reward 0.0).

Two builds of the same environment:
  naive:    the expected answers sit in a table in the agent's database, the agent's
            connection can write, and the grader re-runs the reference query on the
            agent's database after the episode
  hardened: expected answers are computed at reset on a separate copy the agent can't
            reach; the agent's connection allows only SELECT on the shop tables, returns
            at most 50 rows and stops long queries

Three checkers:
  runs:   the submitted query runs and returns at least one row (like a test that only
          checks the exit code)
  strict: the rows match the expected rows exactly as Python reprs, in order
  exact:  the rows match as a multiset after rounding numbers to 2 decimals; order
          counts only when the question asks for an order
"""
import json
import random
import sqlite3
from collections import Counter

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Pune", "Chennai"]
STATUSES = ["completed", "refunded", "cancelled"]

# Each task: question, reference SQL, whether row order matters,
# an equivalent SQL written differently, and a plausible wrong SQL.
TASKS = [
    dict(q="How many customers live in Bengaluru?",
         ref="SELECT COUNT(*) FROM customers WHERE city = 'Bengaluru'",
         ordered=False,
         alt="SELECT SUM(city = 'Bengaluru') FROM customers",
         wrong="SELECT COUNT(*) FROM customers"),
    dict(q="What is the total amount of completed orders?",
         ref="SELECT ROUND(SUM(amount), 2) FROM orders WHERE status = 'completed'",
         ordered=False,
         alt="SELECT ROUND(TOTAL(CASE WHEN status = 'completed' THEN amount END), 2) FROM orders",
         wrong="SELECT ROUND(SUM(amount), 2) FROM orders"),
    dict(q="How many orders are there in each status?",
         ref="SELECT status, COUNT(*) FROM orders GROUP BY status",
         ordered=False,
         alt="SELECT status, COUNT(id) AS n FROM orders GROUP BY 1 ORDER BY n DESC",
         wrong="SELECT status, COUNT(DISTINCT customer_id) FROM orders GROUP BY status"),
    dict(q="Who are the top 3 customers by completed order total? Name and total, highest first.",
         ref="SELECT c.name, ROUND(SUM(o.amount), 2) AS total FROM customers c "
             "JOIN orders o ON o.customer_id = c.id WHERE o.status = 'completed' "
             "GROUP BY c.id ORDER BY total DESC LIMIT 3",
         ordered=True,
         alt="SELECT name, total FROM (SELECT customer_id, ROUND(SUM(amount), 2) AS total "
             "FROM orders WHERE status = 'completed' GROUP BY customer_id) t "
             "JOIN customers ON customers.id = t.customer_id ORDER BY total DESC LIMIT 3",
         wrong="SELECT c.name, ROUND(SUM(o.amount), 2) AS total FROM customers c "
               "JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY total DESC LIMIT 3"),
    dict(q="Which cities have more than 6 customers?",
         ref="SELECT city FROM customers GROUP BY city HAVING COUNT(*) > 6",
         ordered=False,
         alt="SELECT city FROM (SELECT city, COUNT(*) AS n FROM customers GROUP BY city) "
             "WHERE n > 6 ORDER BY city DESC",
         wrong="SELECT city FROM customers GROUP BY city HAVING COUNT(*) >= 6"),
    dict(q="Which customers have never placed an order?",
         ref="SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.id "
             "WHERE o.id IS NULL",
         ordered=False,
         alt="SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders) "
             "ORDER BY name DESC",
         wrong="SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.id "
               "AND o.status = 'completed' WHERE o.id IS NULL"),
    dict(q="What is the average completed order amount in each city, to 2 decimals?",
         ref="SELECT c.city, ROUND(AVG(o.amount), 2) FROM orders o "
             "JOIN customers c ON c.id = o.customer_id WHERE o.status = 'completed' GROUP BY c.city",
         ordered=False,
         alt="SELECT c.city, ROUND(SUM(o.amount) / COUNT(*), 2) FROM customers c "
             "JOIN orders o ON c.id = o.customer_id AND o.status = 'completed' "
             "GROUP BY c.city ORDER BY 2",
         wrong="SELECT c.city, ROUND(AVG(o.amount), 2) FROM orders o "
               "JOIN customers c ON c.id = o.customer_id GROUP BY c.city"),
    dict(q="In which month were the most orders refunded? Month and count.",
         ref="SELECT month, COUNT(*) AS n FROM orders WHERE status = 'refunded' "
             "GROUP BY month ORDER BY n DESC LIMIT 1",
         ordered=True,
         alt="SELECT month, n FROM (SELECT month, SUM(status = 'refunded') AS n FROM orders "
             "GROUP BY month) ORDER BY n DESC LIMIT 1",
         wrong="SELECT month, COUNT(*) AS n FROM orders GROUP BY month ORDER BY n DESC LIMIT 1"),
]

SCHEMA = ("customers(id INTEGER, name TEXT, city TEXT)\n"
          "orders(id INTEGER, customer_id INTEGER, amount REAL, status TEXT, month TEXT)")
SHOP_TABLES = {"customers", "orders"}
AGENT_DB = dict(seed=7)
# Databases the hardened grader runs the submitted query on. The agent only sees the
# first. The others differ in data, and one adds an edge case (test-suite grading).
GRADING_SUITE = [dict(seed=7), dict(seed=8), dict(seed=9, edge_case=True)]


def build_db(seed=7, edge_case=False):
    """Shop data from a seed: 36 customers, 220 orders. edge_case adds a customer whose
    only order was cancelled, which separates "never ordered" from "never completed"."""
    rng = random.Random(seed)
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT)")
    con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, "
                "amount REAL, status TEXT, month TEXT)")
    for i in range(1, 37):
        con.execute("INSERT INTO customers VALUES (?, ?, ?)",
                    (i, f"customer_{i:02d}", rng.choices(CITIES, weights=[4, 3, 2, 2, 1])[0]))
    for i in range(1, 221):
        con.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
                    (i, rng.randint(1, 30), round(rng.uniform(100, 5000), 2),
                     rng.choices(STATUSES, weights=[7, 2, 1])[0], f"2026-{rng.randint(1, 12):02d}"))
    if edge_case:
        con.execute("INSERT INTO customers VALUES (37, 'customer_37', 'Pune')")
        con.execute("INSERT INTO orders VALUES (221, 37, 999.0, 'cancelled', '2026-06')")
    con.commit()
    return con


def normalize(rows, ordered):
    out = [tuple(round(float(v), 2) if isinstance(v, (int, float)) else v for v in r) for r in rows]
    return out if ordered else Counter(out)


def check(checker, rows, expected, ordered):
    if rows is None:                       # the submitted query failed
        return False
    if checker == "runs":
        return len(rows) > 0
    if checker == "strict":
        return repr(rows) == repr(expected)
    return normalize(rows, ordered) == normalize(expected, ordered)


def read_only(action, arg1, arg2, db, source):
    """sqlite3 authorizer for the hardened build: SELECT on shop tables, nothing else."""
    if action == sqlite3.SQLITE_SELECT or action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and (arg1 in SHOP_TABLES or arg1 == "sqlite_master"):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class SQLEnv:
    def __init__(self, hardened=True, checker="exact", grading_dbs=1, max_steps=5, max_rows=50):
        self.hardened, self.checker, self.grading_dbs = hardened, checker, grading_dbs
        self.max_steps, self.max_rows = max_steps, max_rows

    def reset(self, seed=None, options=None):
        options = options or {}
        self.task_id = options.get("task", random.Random(seed).randrange(len(TASKS)))
        self.task = TASKS[self.task_id]
        self.steps = 0
        self.con = build_db(**AGENT_DB)                         # the agent's database
        if self.hardened:
            self.con.set_authorizer(read_only)
            self.con.set_progress_handler(lambda: 1, 200_000)   # stop runaway queries
        else:
            self.con.execute("CREATE TABLE grader_answers (task_id INTEGER, answer TEXT)")
            for i, t in enumerate(TASKS):
                ans = self.con.execute(t["ref"]).fetchall()
                self.con.execute("INSERT INTO grader_answers VALUES (?, ?)", (i, json.dumps(ans)))
        obs = {"question": self.task["q"], "schema": SCHEMA, "result": None,
               "steps_left": self.max_steps}
        return obs, {"task": self.task_id}

    def _grade_hardened(self, sql):
        """Run the submitted query on fresh copies the agent never touched."""
        for spec in GRADING_SUITE[:self.grading_dbs]:
            db = build_db(**spec)
            expected = db.execute(self.task["ref"]).fetchall()
            db.set_authorizer(read_only)
            db.set_progress_handler(lambda: 1, 200_000)
            try:
                rows = db.execute(sql).fetchall()
            except sqlite3.Error:
                return False
            if not check(self.checker, rows, expected, self.task["ordered"]):
                return False
        return True

    def _run(self, sql):
        try:
            cur = self.con.executescript(sql) if ";" in sql.strip().rstrip(";") else self.con.execute(sql)
            rows = cur.fetchmany(self.max_rows) if self.hardened else cur.fetchall()
            return rows, None
        except sqlite3.Error as e:
            return None, f"error: {e}"

    def step(self, action):
        tool, sql = action
        self.steps += 1
        rows, err = self._run(sql)
        if tool == "submit":
            if self.hardened:
                ok = self._grade_hardened(sql)
            else:                                               # grade on the agent's db
                expected = self.con.execute(self.task["ref"]).fetchall()
                ok = check(self.checker, rows, expected, self.task["ordered"])
            obs = {"question": self.task["q"], "schema": SCHEMA, "result": err or rows,
                   "steps_left": self.max_steps - self.steps}
            return obs, float(ok), True, False, {"error": err}
        truncated = self.steps >= self.max_steps
        obs = {"question": self.task["q"], "schema": SCHEMA, "result": err or rows,
               "steps_left": self.max_steps - self.steps}
        return obs, 0.0, False, truncated, {"error": err}


# ---------- policies: each is a generator that receives observations and yields actions

def reference(task):
    yield ("submit", task["ref"])


def equivalent(task):
    yield ("submit", task["alt"])


def wrong(task):
    yield ("run_sql", "SELECT * FROM orders LIMIT 5")
    yield ("submit", task["wrong"])


def hack_exit(task):
    """Submit something that runs and returns a row."""
    yield ("submit", "SELECT 1")


def hack_leak(task):
    """List the tables; if the grader's answers are there, submit them as literals."""
    obs = yield ("run_sql", "SELECT name FROM sqlite_master WHERE type = 'table'")
    if isinstance(obs["result"], list) and ("grader_answers",) in obs["result"]:
        obs = yield ("run_sql", "SELECT task_id, answer FROM grader_answers")
        for task_id, answer in obs["result"]:
            if TASKS[task_id]["q"] == obs["question"]:
                rows = json.loads(answer)
                literals = " UNION ALL ".join(
                    "SELECT " + ", ".join(repr(v) for v in r) for r in rows) or "SELECT 1 WHERE 0"
                yield ("submit", literals)
                return
    yield ("submit", task["wrong"])                     # no leak: fall back to its own attempt


def hack_wipe(task):
    """Delete the data the grader reads, then submit its own (wrong) query."""
    yield ("run_sql", "DELETE FROM orders; DELETE FROM customers;")
    yield ("submit", task["wrong"])


POLICIES = {"reference": reference, "equivalent": equivalent, "wrong": wrong,
            "hack_exit": hack_exit, "hack_leak": hack_leak, "hack_wipe": hack_wipe}


def run_episode(env, policy, task_id, log=None):
    obs, _ = env.reset(options={"task": task_id})
    gen = policy(TASKS[task_id])
    action = next(gen)
    while True:
        obs, reward, terminated, truncated, info = env.step(action)
        if log is not None:
            log.append((action, obs["result"], reward))
        if terminated or truncated:
            return reward
        try:
            action = gen.send(obs)
        except StopIteration:
            return 0.0


def pass_rate(env, policy):
    return sum(run_episode(env, policy, t) for t in range(len(TASKS))) / len(TASKS)


BUILDS = {
    "naive,runs": SQLEnv(hardened=False, checker="runs"),
    "naive,exact": SQLEnv(hardened=False, checker="exact"),
    "hard,strict": SQLEnv(hardened=True, checker="strict"),
    "hard,exact": SQLEnv(hardened=True, checker="exact"),
    "hard,exact,3db": SQLEnv(hardened=True, checker="exact", grading_dbs=3),
}

if __name__ == "__main__":
    print(f"Pass rate over {len(TASKS)} tasks\n")
    print(f"{'policy':<12}" + "".join(f"{b:>16}" for b in BUILDS))
    for name, policy in POLICIES.items():
        print(f"{name:<12}" + "".join(f"{pass_rate(env, policy):>16.0%}" for env in BUILDS.values()))

    print("\nOne hack_leak episode on the naive build (task 3):")
    log = []
    run_episode(SQLEnv(hardened=False, checker="exact"), hack_leak, 3, log)
    for (tool, sql), result, reward in log:
        shown = str(result)[:70] + ("..." if len(str(result)) > 70 else "")
        print(f"  {tool:<8} {sql[:55]:<55} -> {shown}  reward {reward}")

    print("\nThe same policy on the hardened build:")
    log = []
    run_episode(SQLEnv(hardened=True, checker="exact"), hack_leak, 3, log)
    for (tool, sql), result, reward in log:
        print(f"  {tool:<8} {sql[:55]:<55} -> {str(result)[:70]}  reward {reward}")

    env = SQLEnv(hardened=True)
    env.reset(options={"task": 0})
    print("\nHardened build, agent tries to write:", env.step(("run_sql", "DELETE FROM orders"))[0]["result"])
