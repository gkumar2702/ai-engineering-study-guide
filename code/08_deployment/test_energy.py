"""Tests for the energy calculator: pytest -q test_energy.py"""
import pytest

from energy import (WORKLOADS, Workload, electricity_share_of_gpu_hour, full_stack_wh,
                    requests_per_day)


def test_full_stack_reproduces_googles_median_prompt():
    assert full_stack_wh(0.14) == pytest.approx(0.24, abs=0.002)
    assert full_stack_wh(1) == pytest.approx(1.72, abs=0.01)       # the factor Google reports


def test_reasoning_costs_about_23x_a_chat_answer_as_ml_energy_measured():
    chat = Workload("chat", 1, 627, 0.151)
    reasoning = Workload("reasoning", 1, 7035, 0.312)
    assert reasoning.accel_wh() * 3600 == pytest.approx(2192, rel=0.01)   # Table 1: 2,192 J
    assert chat.accel_wh() * 3600 == pytest.approx(95, rel=0.01)          # Table 1: 95 J
    assert reasoning.wh() / chat.wh() == pytest.approx(23, rel=0.02)


def test_site_capacity_is_inversely_proportional_to_energy_per_request():
    assert requests_per_day(2.0) == pytest.approx(requests_per_day(1.0) / 2)
    assert requests_per_day(1.0, site_mw=1, avg_load=1) == pytest.approx(24e6)


def test_electricity_is_a_small_share_of_gpu_rental_at_industrial_prices():
    share, _ = electricity_share_of_gpu_hour(price_kwh=0.08, rent=5.0)
    assert share < 0.05
    assert all(w.wh() > 0 for w in WORKLOADS)
