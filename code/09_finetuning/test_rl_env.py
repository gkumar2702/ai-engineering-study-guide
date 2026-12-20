"""Tests for the RL environment samples: pytest -q test_rl_env.py"""
import pytest

import grpo_difficulty as gd
import rl_env as r

HARDENED = r.SQLEnv(hardened=True, checker="exact", grading_dbs=3)


def test_reset_and_step_follow_the_gymnasium_contract():
    env = r.SQLEnv(max_steps=2)
    obs, info = env.reset(options={"task": 0})
    assert {"question", "schema", "result", "steps_left"} <= obs.keys() and info == {"task": 0}
    out = env.step(("run_sql", "SELECT COUNT(*) FROM orders"))
    assert len(out) == 5 and out[0]["result"] == [(220,)]
    obs, reward, terminated, truncated, _ = env.step(("run_sql", "SELECT 1"))
    assert (reward, terminated, truncated) == (0.0, False, True)     # step limit reached


def test_correct_policies_pass_every_task_on_the_hardened_build():
    assert r.pass_rate(HARDENED, r.reference) == 1.0
    assert r.pass_rate(HARDENED, r.equivalent) == 1.0             # differently written SQL


@pytest.mark.parametrize("policy", ["wrong", "hack_exit", "hack_leak", "hack_wipe"])
def test_wrong_and_cheating_policies_get_nothing_on_the_hardened_build(policy):
    assert r.pass_rate(HARDENED, r.POLICIES[policy]) == 0.0


def test_the_naive_build_can_be_gamed():
    assert r.pass_rate(r.SQLEnv(hardened=False, checker="runs"), r.hack_exit) == 1.0
    naive = r.SQLEnv(hardened=False, checker="exact")
    assert r.pass_rate(naive, r.hack_leak) == 1.0
    assert r.pass_rate(naive, r.hack_wipe) == 1.0


def test_hardened_connection_is_read_only_and_holds_no_answers():
    env = r.SQLEnv(hardened=True)
    env.reset(options={"task": 0})
    assert "not authorized" in env.step(("run_sql", "DELETE FROM orders"))[0]["result"]
    tables = env.step(("run_sql", "SELECT name FROM sqlite_master WHERE type = 'table'"))[0]["result"]
    assert tables == [("customers",), ("orders",)]


def test_checkers_on_row_order_and_number_types():
    expected = [("a", 1), ("b", 2)]
    assert r.check("exact", [("b", 2), ("a", 1.0)], expected, ordered=False)
    assert not r.check("exact", [("b", 2), ("a", 1)], expected, ordered=True)
    assert not r.check("strict", [("b", 2), ("a", 1)], expected, ordered=False)
    assert not r.check("exact", [("a", 1)], expected, ordered=False)
    assert not r.check("exact", None, expected, ordered=False)


def test_ordered_answers_have_no_ties_on_any_grading_database():
    for spec in r.GRADING_SUITE:
        con = r.build_db(**spec)
        top = con.execute("SELECT SUM(amount) t FROM orders WHERE status = 'completed' "
                          "GROUP BY customer_id ORDER BY t DESC LIMIT 4").fetchall()
        refunds = con.execute("SELECT COUNT(*) n FROM orders WHERE status = 'refunded' "
                              "GROUP BY month ORDER BY n DESC LIMIT 2").fetchall()
        assert len(set(top)) == 4 and refunds[0] != refunds[1]


def test_grpo_advantages():
    assert gd.advantages([1] * 8).abs().max() == 0 and gd.advantages([0] * 8).abs().max() == 0
    a = gd.advantages([1] + [0] * 7)
    assert abs(a.sum()) < 1e-5 and abs(a.max() - 2.47) < 0.01


def test_grpo_training_improves_and_dynamic_sampling_spends_more_rollouts_per_update():
    curve, wasted, updates, used = gd.train("uniform", 0, budget=4800)
    assert curve[-1] > curve[0] + 0.05 and 0 < wasted < 1
    _, _, dyn_updates, _ = gd.train("dynamic sampling", 0, budget=4800)
    assert dyn_updates < updates / 2
