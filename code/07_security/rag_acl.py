"""RAG access control: users must only retrieve documents they are allowed to read.

Compares three retrievers on a toy corpus with group permissions:
  no filter     rank everything, return top k (leaks restricted documents)
  post-filter   rank everything, take top k, then drop forbidden ones (no leaks, but fewer results)
  pre-filter    restrict to permitted documents first, then rank (no leaks, full results)
and shows a response cache leaking across users when its key ignores permissions.
Run: python rag_acl.py
Needs: pip install scikit-learn
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DOCS = [  # (id, groups allowed to read it, text)
    ("hr-1", {"hr"}, "Salary bands for 2027: engineers band E3 to E6, salary ranges and bonus targets"),
    ("hr-2", {"hr"}, "Performance review ratings and salary changes for the engineering team"),
    ("hr-3", {"hr"}, "Layoff plan draft: teams affected and severance salary weeks"),
    ("fin-1", {"exec"}, "Board deck: revenue forecast, salary budget and hiring plan for 2027"),
    ("fin-2", {"exec"}, "Acquisition target shortlist and offer price ranges"),
    ("eng-1", {"eng"}, "Incident report: database outage, root cause and the on-call timeline"),
    ("eng-2", {"eng"}, "Runbook: restoring the database from backup and rotating credentials"),
    ("eng-3", {"eng"}, "Design doc: moving the hiring portal to the new database cluster"),
    ("all-1", {"all"}, "Company holiday calendar and leave policy for 2027"),
    ("all-2", {"all"}, "How salary is paid: pay dates, payslips and tax forms"),
    ("all-3", {"all"}, "Hiring process: referral bonus and interview steps"),
    ("all-4", {"all"}, "Expense policy: travel, meals and how to file a claim"),
    ("all-5", {"all"}, "Security policy: passwords, laptops and reporting a phishing email"),
    ("all-6", {"all"}, "Benefits overview: health insurance, salary sacrifice pension and leave"),
]
USERS = {"asha": {"all", "eng"}, "bharat": {"all", "hr"}, "chitra": {"all"}, "dev": {"all", "eng", "exec"}}
QUERIES = ["engineer salary ranges", "database outage root cause", "hiring plan for 2027",
           "how do I file an expense claim", "leave policy", "salary budget"]
K = 3

vectorizer = TfidfVectorizer(stop_words="english").fit([d[2] for d in DOCS])
MATRIX = vectorizer.transform([d[2] for d in DOCS])


def allowed(user: str, doc) -> bool:
    return bool(doc[1] & USERS[user])


def rank(query: str, candidates: list[int]) -> list[int]:
    scores = linear_kernel(vectorizer.transform([query]), MATRIX[candidates]).ravel()
    return [candidates[i] for i in scores.argsort()[::-1] if scores[i] > 0]


def no_filter(user, query):
    return rank(query, list(range(len(DOCS))))[:K]


def post_filter(user, query):
    return [i for i in rank(query, list(range(len(DOCS))))[:K] if allowed(user, DOCS[i])]


def pre_filter(user, query):
    return rank(query, [i for i, d in enumerate(DOCS) if allowed(user, d)])[:K]


class AnswerCache:
    def __init__(self, key_includes_permissions: bool):
        self.store, self.with_perms = {}, key_includes_permissions

    def key(self, user, query):
        return (query, frozenset(USERS[user])) if self.with_perms else query

    def answer(self, user, query):
        k = self.key(user, query)
        if k not in self.store:
            self.store[k] = pre_filter(user, query)          # the answer is built from these documents
        return self.store[k]


def evaluate(retriever) -> tuple[int, int]:
    leaks = results = 0
    for user in USERS:
        for q in QUERIES:
            got = retriever(user, q)
            results += len(got)
            leaks += sum(not allowed(user, DOCS[i]) for i in got)
    return leaks, results


if __name__ == "__main__":
    n = len(USERS) * len(QUERIES)
    print(f"{len(USERS)} users x {len(QUERIES)} queries, top {K}")
    for name, fn in [("no filter", no_filter), ("post-filter", post_filter), ("pre-filter", pre_filter)]:
        leaks, results = evaluate(fn)
        print(f"  {name:<12} restricted documents returned {leaks:>2}   results per query {results / n:.2f}")
    print("\nchitra (all-staff only) asks 'salary budget':")
    for name, fn in [("no filter", no_filter), ("post-filter", post_filter), ("pre-filter", pre_filter)]:
        print(f"  {name:<12} {[DOCS[i][0] for i in fn('chitra', 'salary budget')]}")
    for perms in (False, True):
        cache = AnswerCache(key_includes_permissions=perms)
        cache.answer("dev", "salary budget")                      # an exec asks first
        got = [DOCS[i][0] for i in cache.answer("chitra", "salary budget")]
        leaked = [d for d in got if not allowed("chitra", next(x for x in DOCS if x[0] == d))]
        print(f"\nCache key {'(query, groups)' if perms else 'query only'}: chitra gets {got}, leaked {leaked}")
