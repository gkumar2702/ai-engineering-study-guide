"""Load-balancing policies on requests with long-tailed durations (like LLM calls), in simulated time.

10 servers, each running up to 4 requests at once and queueing the rest. Durations are lognormal with a
median of 1 s and a long tail. Policies: random, round robin, least connections (fewest requests in flight),
and power of two choices (pick two servers at random, send to the less loaded one).
Run: python load_balancing.py
"""
import heapq
import random
import statistics

SERVERS, SLOTS = 10, 4


def simulate(policy: str, utilization: float, n: int = 40_000, seed: int = 0) -> tuple[float, float, float]:
    work = random.Random(seed)                                     # same arrivals and durations for every policy
    durations = [work.lognormvariate(0, 1.0) for _ in range(n)]
    rate = utilization * SERVERS * SLOTS / statistics.fmean(durations)   # arrivals per second for the target load
    gaps = [work.expovariate(rate) for _ in range(n)]
    rng = random.Random(seed + 1)                                  # the policy's own random choices
    t, events = 0.0, []                                             # events: (finish time, server)
    running = [0] * SERVERS
    queues: list[list[tuple[float, float]]] = [[] for _ in range(SERVERS)]   # (arrival, duration)
    latencies, rr = [], 0

    def start(s, arrival, dur, now):
        running[s] += 1
        heapq.heappush(events, (now + dur, s, arrival))

    def finish_until(limit):
        while events and events[0][0] <= limit:                   # finish requests that end before `limit`
            end, s, arrival = heapq.heappop(events)
            latencies.append(end - arrival)
            running[s] -= 1
            if queues[s]:
                a, d = queues[s].pop(0)
                start(s, a, d, end)

    for i in range(n):
        t += gaps[i]
        finish_until(t)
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
    lat = sorted(latencies)
    return statistics.median(lat), lat[int(0.95 * len(lat))], lat[int(0.99 * len(lat))]


if __name__ == "__main__":
    print(f"{SERVERS} servers x {SLOTS} concurrent requests; durations lognormal, median 1.0 s, mean 1.65 s\n")
    print(f"{'load':<6}{'policy':<20}{'p50':>8}{'p95':>8}{'p99':>8}")
    for u in (0.6, 0.85):
        for policy in ("random", "round robin", "least connections", "power of two choices"):
            p50, p95, p99 = simulate(policy, u)
            print(f"{u:<6.0%}{policy:<20}{p50:>7.2f}s{p95:>7.2f}s{p99:>7.2f}s")
    print("\nWith no queueing at all, the durations alone have p50 1.00 s, p95 5.18 s, p99 10.24 s.")
