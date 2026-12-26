from agent_cache_cost import MODES, READ, STEPS, WRITE, run


def test_every_mode_sends_the_same_tokens():
    assert len({run(m)["input_tokens"] for m in MODES}) == 1


def test_timestamp_costs_more_than_no_caching():
    r = run("timestamp at the top")
    assert r["hit_rate"] == 0
    assert r["input_cost"] > run("no caching")["input_cost"]


def test_stable_prefix_is_cheapest_and_matches_a_hand_count():
    stable = run("stable, append-only")
    assert stable["input_cost"] == min(run(m)["input_cost"] for m in MODES)
    write = 8_000 + (STEPS - 1) * 1_200          # each token is written once
    read = stable["input_tokens"] - write
    assert abs(stable["input_cost"] - (write * WRITE + read * READ) / 1e6) < 1e-12


def test_one_tool_change_costs_one_rewrite_of_the_prompt():
    extra = run("tool list changes once")["input_cost"] - run("stable, append-only")["input_cost"]
    cached_at_24 = 8_000 + 23 * 1_200
    assert abs(extra - cached_at_24 * (WRITE - READ) / 1e6) < 1e-12
