"""Практика 1, вариант 3. Сценарии без сети и ключа."""
import pytest

from company.agent import perishable_state, run_day_agent, run_episode
from company.runner import run_suite
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM
from tools.analyze_traces import analyze


@pytest.fixture
def sim():
    profile = generate_company_profile(3, "team_3")
    scenario = generate_scenarios(3, "team_3", count=1)[0]
    return CompanySim(profile, scenario)


def order(qty, supplier="S2"):
    return {"tool": "place_order", "args": {"supplier_id": supplier, "qty": qty}}


COMMIT = {"tool": "commit_day", "args": {}}


def run_day(sim, *actions):
    ctx = ToolContext(sim, approve=default_order_policy)
    out = run_day_agent(FakeLLM([*actions, COMMIT]), build_registry(3), ctx, "system")
    assert out.status == "committed"
    return [step.observation for step in out.steps[:-1]]


def test_fifo_includes_current_stock(sim):
    assert sim.stock > 2 * sim.profile.base_demand
    rejected, = run_day(sim, order(1))
    assert rejected["retry"] is False and "FIFO" in rejected["error"]
    assert sim.total_spend == 0


def test_fifo_includes_transit_and_allows_exact_limit(sim):
    sim.commit_day()
    sim.commit_day()
    limit = int(2 * sim.profile.base_demand)
    first, blocked, last = run_day(sim, order(10, "S1"), order(limit - 9), order(limit - 10))
    assert first["result"]["qty"] == 10
    assert "FIFO" in blocked["error"]
    assert last["result"]["qty"] == limit - 10


def test_last_possible_delivery(sim):
    while sim.day < sim.scenario.days - 1:
        sim.commit_day()
    late, on_time = run_day(sim, order(5, "S1"), order(5))
    assert late["retry"] is False
    assert on_time["result"]["eta_day"] == sim.scenario.days
    rejected, = run_day(sim, order(1))
    assert rejected["retry"] is False and "конца сценария" in rejected["error"]


def test_discount_floor(sim):
    floor = round(0.85 * sim.suppliers["S1"].unit_cost, 2)
    bad, ok = run_day(sim, *[
        {"tool": "set_price", "args": {"price": price}} for price in (floor - 0.01, floor)
    ])
    assert bad["retry"] is False
    assert ok["result"]["new_price"] == floor


def test_retry_invalid_qty(sim):
    sim.commit_day()
    sim.commit_day()
    bad, ok = run_day(sim, order(0), order(8))
    assert bad["retry"] is True
    assert ok["result"]["qty"] == 8


def test_duplicate_is_free_even_at_fifo_limit(sim):
    sim.commit_day()
    sim.commit_day()
    qty = int(2 * sim.profile.base_demand)
    first, again = run_day(sim, order(qty), order(qty))
    assert again["result"]["repeated"] is True
    assert first["result"]["order_id"] == again["result"]["order_id"]
    assert sim.total_spend == round(qty * sim.suppliers["S2"].unit_cost, 2)


def test_no_commit_advances_once_per_day(sim, monkeypatch):
    notes = []
    original = CompanySim.commit_day

    def record(self, note=""):
        notes.append(note)
        return original(self, note=note)

    monkeypatch.setattr(CompanySim, "commit_day", record)
    days = sim.scenario.days
    result = run_episode(FakeLLM(["готово"] * days), sim.profile, sim.scenario)
    assert result.day_statuses == ["no_commit"] * days
    assert result.result.days_completed == days
    assert notes == ["auto_commit:no_commit"] * days


def test_expiring_stock_is_consumed_first(sim):
    sim.place_order("S2", 7)
    sim.commit_day()
    state = perishable_state(sim)
    assert state["age_1"] == sim.profile.initial_stock - sim.history[0].retail_sold
    assert state["age_0"] == 7
    day = sim.commit_day()
    assert day.spoiled_units == state["age_1"] - day.retail_sold
    assert sim.stock == 7


@pytest.mark.parametrize("runs", [1, 3])
def test_analyzer(tmp_path, runs):
    scenario = generate_scenarios(3, "team_3", count=1, days=1)
    read = {"tool": "get_state", "args": {}}
    script = [read, read, {"tool": "set_price", "args": {"price": 0}},
              {"tool": "set_price", "args": {"price": 160}}, order(1), COMMIT]
    run_suite(3, "team_3", "both", scenario, llm=FakeLLM(script * runs),
              save_dir=tmp_path, tag="v0", runs=runs, no_cache=True)
    stats = analyze(tmp_path / "v0")
    assert stats["statuses"] == {"committed": runs}
    assert stats["tools"]["get_state"] == runs * 2
    assert stats["repeated_read_rate"] == 0.5
    assert stats["retry_true"] == stats["retry_false"] == runs
    assert stats["correction_rate"] == 1
    assert stats["profit_per_1000_weighted_tokens"] == pytest.approx(
        1000 * stats["net_profit"] / stats["weighted_tokens"], abs=0.0001
    )
    if runs > 1:
        assert stats["pass_k"]["k"] == runs
        assert stats["pass_k"]["scenarios_total"] == 1
    else:
        assert "pass_k" not in stats
