"""Tests for the topic 11 code: pytest -q test_frameworks.py"""
import asyncio
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_langgraph_resumes_after_a_crash_without_rerunning_finished_nodes(tmp_path):
    out = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "langgraph_durable.py")],
                         env={**os.environ, "WORK_DIR": str(tmp_path)}, capture_output=True, text=True, check=True)
    log = (tmp_path / "executions.log").read_text().splitlines()
    assert log.count("plan") == 1 and log.count("search:orders") == 1          # not repeated after the crash
    assert [l for l in log if l.startswith("call_refund_api")][-1] == "call_refund_api attempt 4"
    assert "refund issued" in out.stdout and "-> refund cancelled" in out.stdout
    assert "GraphRecursionError" in out.stdout


def test_agents_sdk_handoff_tool_guardrail_and_turn_limit():
    import agents_sdk_demo as d
    from agents import InputGuardrailTripwireTriggered, MaxTurnsExceeded, Runner

    result = asyncio.run(Runner.run(d.build(d.ScriptedModel()), "refund for A1001 please"))
    assert result.last_agent.name == "refund_agent" and "approved" in result.final_output
    d.MODEL_CALLS[0] = 0
    with pytest.raises(InputGuardrailTripwireTriggered):
        asyncio.run(Runner.run(d.build(d.ScriptedModel(), d.no_card_numbers_first), "refund, card 4111 1111 1111 1111"))
    assert d.MODEL_CALLS[0] == 0                     # the blocking guardrail ran before any model call
    with pytest.raises(MaxTurnsExceeded):
        asyncio.run(Runner.run(d.build(d.ScriptedModel(always_call_tool=True)), "refund A1001", max_turns=3))


def test_matched_chunks_fit_the_embedder_and_beat_defaults_at_a_fixed_budget():
    import rag_frameworks as r
    sections = r.load_sections()
    assert all(any(p in b for *_, b in sections) for _, p in r.QUESTIONS)
    assert all(int(f[:2]) <= 10 for f, *_ in sections)                       # topics 1-10 only
    assert not any(h == "Teaching notes" for _, h, _ in sections)            # explanatory sections only
    index, _, embedded = r.llamaindex_retriever(sections, chunk_size=160, chunk_overlap=30)
    assert max(r.n_tokens(c) for c in embedded) <= r.MAX_TOKENS              # metadata included
    search = lambda q, k: [n.node.get_content() for n in index.as_retriever(similarity_top_k=k).retrieve(q)]
    d_index, *_ = r.llamaindex_retriever(sections)
    d_search = lambda q, k: [n.node.get_content() for n in d_index.as_retriever(similarity_top_k=k).retrieve(q)]
    assert r.evaluate(search)["hit@400"] > r.evaluate(d_search)["hit@400"]


def test_dspy_signature_becomes_a_prompt_with_typed_outputs():
    import dspy
    from dspy.utils import DummyLM
    import dspy_demo as d
    dspy.configure(lm=DummyLM([{"plan": "p", "intent": "track", "order_id": "B2002"}]))
    pred = dspy.ChainOfThought(d.Route)(message="where is B2002")
    assert (pred.intent, pred.order_id) == ("track", "B2002")
    system = dspy.settings.lm.history[-1]["messages"][0]["content"]
    assert "refund; track; cancel; other" in system


@pytest.mark.parametrize("engine", ["dbos", "temporal"])
def test_durable_engines_skip_finished_steps_and_replay_the_workflow_code(engine, tmp_path):
    out = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "durable_engines.py"), engine],
                         env={**os.environ, "WORK_DIR": str(tmp_path)}, capture_output=True, text=True, check=True)
    log = (tmp_path / "executions.log").read_text().splitlines()
    assert log.count("plan") == 1 and log.count("search:tickets") == 1         # recorded results, not re-run
    assert [l for l in log if l.startswith("call_refund_api")][-1] == "call_refund_api attempt 4"
    assert "refund issued" in out.stdout
    if engine == "dbos":                             # the workflow function re-ran on recovery and on the fork
        assert log.count("workflow body") == 3 and "-> refund cancelled" in out.stdout
    else:                                            # the new worker replayed the history
        assert log[0] == "workflow body (replaying=False)" and "workflow body (replaying=True)" in log
