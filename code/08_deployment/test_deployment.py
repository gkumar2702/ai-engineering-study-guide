"""Tests for the deployment calculators and simulations: pytest -q test_deployment.py"""
import numpy as np
import pytest

from batching_sim import kv_capacity, simulate, workload
from cost_compare import api_cost_per_1k, gpu_cost_per_1k
from gpu_memory import MODELS, Model, concurrency
from release import psi, psi_categories, run_canary


def test_kv_cache_per_token_for_llama_8b():
    llama = next(m for m in MODELS if m.name == "Llama-3.1-8B")
    assert llama.kv_bytes_per_token() == 2 * 32 * 8 * 128 * 2 == 131_072      # 128 KiB


def test_quantized_weights_leave_room_for_more_requests():
    llama = next(m for m in MODELS if m.name == "Llama-3.1-8B")
    _, fp16 = concurrency(llama, 24, 2, 4096)
    _, int4 = concurrency(llama, 24, 0.5, 4096)
    assert int4 > 4 * fp16


def test_model_that_does_not_fit_reports_zero():
    assert concurrency(Model("big", 70.6, 80, 8, 128), 80, 2, 4096)[1] == 0


def test_overhead_is_counted_on_every_gpu():
    llama = next(m for m in MODELS if m.name == "Llama-3.1-70B")
    assert concurrency(llama, 160, 2, 4096, gpus=2)[1] == 0
    budget, n = concurrency(llama, 320, 2, 4096, gpus=4)
    assert budget == pytest.approx(320 * 0.9 - 141.2 - 4 * 2) and n == 103


def test_continuous_batching_beats_static_at_moderate_load():
    arrivals, out_len = workload(400, 3, seed=2)
    static, cont = simulate(arrivals, out_len, False), simulate(arrivals, out_len, True)
    assert cont["throughput"] > static["throughput"]
    assert cont["lat_p95"] < static["lat_p95"]


def test_static_batching_records_each_request_when_it_finishes():
    arrivals, out_len = np.zeros(2), np.array([10, 1000])         # two requests in one static batch
    r = simulate(arrivals, out_len, False)
    assert r["lat_p50"] < 0.8 * r["lat_p95"]      # equal if the short request were timed at the batch's end


def test_paged_allocation_fits_more_requests():
    rng = np.random.default_rng(0)
    res = kv_capacity(100_000, 4096, 16, rng.integers(100, 500, 1000), rng.integers(10, 300, 1000))
    (cont_fit, cont_eff), (paged_fit, paged_eff) = res.values()
    assert paged_fit > 3 * cont_fit and paged_eff > 0.95


def test_cost_formulas():
    assert api_cost_per_1k(0.10, 0.50) == pytest.approx(0.30)          # 1,500 in and 300 out tokens
    assert gpu_cost_per_1k(0.5) == pytest.approx(2 * gpu_cost_per_1k(1.0))


def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 50_000)
    bins = np.quantile(ref, np.linspace(0, 1, 11))
    bins[0], bins[-1] = -np.inf, np.inf
    assert psi(ref, rng.normal(0, 1, 50_000), bins) < 0.01
    assert psi(ref, rng.normal(1, 1, 50_000), bins) > 0.25
    assert psi_categories(["a", "b"] * 50, ["a", "b"] * 50) == pytest.approx(0)


def test_canary_rolls_back_a_bad_release_and_promotes_a_good_one():
    rng = np.random.default_rng(0)
    assert sum(run_canary(0.04, 0.08, rng)[0].startswith("rolled back") for _ in range(50)) == 50
    assert sum(run_canary(0.04, 0.04, rng)[0] == "promoted" for _ in range(50)) >= 45
