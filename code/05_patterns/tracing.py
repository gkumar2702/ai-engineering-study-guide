"""Tracing a RAG request with OpenTelemetry, using the GenAI semantic conventions
(gen_ai.* attributes, status: Development), then computing p50/p95 latency, error rate
and cost per request from the recorded spans, and checking alert thresholds.

Requests are simulated (seeded random latencies and token counts) and spans are given
explicit start and end times, so 300 requests take well under a second to run.
Run: python tracing.py
Needs: pip install numpy opentelemetry-sdk
"""
import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode

exporter = InMemorySpanExporter()                 # in production: an OTLP exporter to your backend
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
tracer = provider.get_tracer("support-bot")

MODEL = "claude-sonnet-5-5"
PRICE = {"input": 2.00, "cache_read": 0.10, "output": 10.00}   # USD per million tokens, Sonnet 5.5
MS = 1_000_000                                                  # nanoseconds per millisecond


def child(parent, name, start, dur_ms, kind=SpanKind.INTERNAL, attrs=None, error=None):
    span = tracer.start_span(name, context=trace.set_span_in_context(parent), kind=kind,
                             start_time=start, attributes=attrs or {})
    if error:
        span.set_attribute("error.type", error)
        span.set_status(Status(StatusCode.ERROR, error))
    end = start + int(dur_ms * MS)
    span.end(end_time=end)
    return end


def simulate_request(i: int, rng: np.random.Generator, t: int) -> None:
    root = tracer.start_span("POST /chat", kind=SpanKind.SERVER, start_time=t,
                             attributes={"app.request_id": f"req-{i}", "app.prompt_version": "v7"})
    t = child(root, "input_guardrail", t, rng.uniform(1, 4))
    t = child(root, "retrieval", t, rng.lognormal(np.log(40), 0.3),
              attrs={"gen_ai.operation.name": "retrieval", "gen_ai.retrieval.top_k": 5})
    if rng.random() < 0.25:                        # a quarter of requests look up an order first
        t = child(root, "execute_tool get_order", t, rng.lognormal(np.log(80), 0.4),
                  attrs={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "get_order"})
    # Anthropic usage reports cache reads separately; OTel input_tokens SHOULD include them
    uncached, cache_read, output = int(rng.integers(300, 900)), 2400, int(rng.integers(80, 400))
    slow = rng.random() < 0.06                     # a slow tail, e.g. long outputs or queueing
    error = "overloaded_error" if rng.random() < 0.02 else None
    attrs = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "anthropic", "gen_ai.request.model": MODEL}
    if not error:                                  # a failed call returns no usage or finish reason
        attrs |= {"gen_ai.usage.input_tokens": uncached + cache_read,
                  "gen_ai.usage.cache_read.input_tokens": cache_read,
                  "gen_ai.usage.output_tokens": output,
                  "gen_ai.response.finish_reasons": ["end_turn"]}
    t = child(root, f"chat {MODEL}", t, rng.lognormal(np.log(1800 if slow else 700), 0.25),
              kind=SpanKind.CLIENT, error=error, attrs=attrs)
    t = child(root, "output_guardrail", t, rng.uniform(2, 8))
    if error:                                      # no fallback here, so the request fails too
        root.set_status(Status(StatusCode.ERROR, error))
    root.end(end_time=t)


def print_tree(spans, trace_id) -> None:
    mine = sorted((s for s in spans if s.context.trace_id == trace_id), key=lambda s: (s.start_time, s.parent is not None))
    t0 = mine[0].start_time
    for s in mine:
        indent = "  " if s.parent else ""
        tokens = s.attributes.get("gen_ai.usage.input_tokens")
        extra = f"  in={tokens} out={s.attributes['gen_ai.usage.output_tokens']}" if tokens else ""
        print(f"  {indent}{s.name:<30} start +{(s.start_time - t0) / MS:7.1f} ms  "
              f"duration {(s.end_time - s.start_time) / MS:7.1f} ms{extra}")


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    t = 1_700_000_000 * 10**9
    for i in range(300):
        simulate_request(i, rng, t)
        t += 2_000 * MS
    spans = exporter.get_finished_spans()
    print(f"{len(spans)} spans from 300 requests. One trace:")
    print_tree(spans, spans[0].context.trace_id)

    print("Latency by span name (ms):")
    by_name: dict[str, list] = {}
    for s in spans:
        key = "chat" if s.name.startswith("chat") else s.name
        by_name.setdefault(key, []).append(s)
    for name, group in by_name.items():
        d = np.array([(s.end_time - s.start_time) / MS for s in group])
        errors = sum(s.status.status_code == StatusCode.ERROR for s in group)
        print(f"  {name:<24} n={len(group):<4} p50={np.percentile(d, 50):7.1f}  "
              f"p95={np.percentile(d, 95):7.1f}  errors={errors}")

    chats = by_name["chat"]
    cost = [((s.attributes["gen_ai.usage.input_tokens"] - s.attributes["gen_ai.usage.cache_read.input_tokens"])
             * PRICE["input"] + s.attributes["gen_ai.usage.cache_read.input_tokens"] * PRICE["cache_read"]
             + s.attributes["gen_ai.usage.output_tokens"] * PRICE["output"]) / 1e6
            for s in chats if "gen_ai.usage.input_tokens" in s.attributes]
    print(f"Cost per successful request: mean ${np.mean(cost):.5f}, p95 ${np.percentile(cost, 95):.5f}, "
          f"total ${sum(cost):.3f} for {len(cost)} requests")

    request_p95 = np.percentile([(s.end_time - s.start_time) / MS for s in by_name["POST /chat"]], 95)
    error_rate = sum(s.status.status_code == StatusCode.ERROR for s in chats) / len(chats)
    for metric, value, limit in [("request p95 latency ms", request_p95, 1500),
                                 ("LLM error rate", error_rate, 0.01)]:
        print(f"Alert check: {metric} = {value:.3f}, limit {limit} -> {'ALERT' if value > limit else 'ok'}")
