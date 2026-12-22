"""Проверка контекста варианта 3 без обращения к шлюзу."""
import json

from company.agent import perishable_state, run_episode
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim
from tests.fakes import FakeLLM


def make_case():
    return generate_company_profile(3, "team_3"), generate_scenarios(3, "team_3")[0]


def test_fifo_and_arrivals():
    profile, scenario = make_case()
    sim = CompanySim(profile, scenario)
    sim.place_order("S1", 7)
    sim.place_order("S2", 5)
    assert perishable_state(sim)["tomorrow"] == 5
    sim.commit_day()
    state = perishable_state(sim)
    assert state["age_0"] == 5
    assert state["age_1"] == profile.initial_stock - sim.history[0].retail_sold
    assert state["tomorrow"] == 7
    sim.commit_day()
    assert perishable_state(sim)["age_1"] == 5


def test_forecast_uses_current_price_and_respects_floor():
    profile, scenario = make_case()
    sim = CompanySim(profile, scenario)
    sim.set_price(180)
    forecast = perishable_state(sim)["forecast"]
    for key, price in [("current", 180), ("minus10", 162), ("minus15", 153)]:
        assert forecast[key]["price"] == price
        assert forecast[key]["demand"] == round(
            profile.base_demand * (profile.base_price / price) ** profile.price_elasticity
        )
    floor = perishable_state(sim)["min_price"]
    sim.set_price(floor)
    assert perishable_state(sim)["forecast"]["minus15"]["price"] == floor


def test_v1_prefix_reports_and_tools():
    profile, scenario = make_case()
    llm = FakeLLM([{"tool": "commit_day", "args": {}}] * scenario.days)
    run_episode(llm, profile, scenario, agent_name="v1")
    assert len({c["messages"][0]["content"] for c in llm.calls}) == 1
    for day, call in enumerate(llm.calls, 1):
        assert not {"get_state", "get_reports"} & {t["name"] for t in call["tools"]}
        state, reports = call["messages"][1]["content"].split("\n<reports>")
        assert json.loads(state)["day"] == day
        assert [r["day"] for r in json.loads(reports.removesuffix("</reports>"))] == [
            event.day for event in scenario.events if day - 2 <= event.day <= day
        ]


def test_v0_keeps_original_context():
    profile, scenario = make_case()
    llm = FakeLLM([{"tool": "commit_day", "args": {}}] * scenario.days)
    run_episode(llm, profile, scenario, agent_name="v0")
    assert {"get_state", "get_reports"} <= {t["name"] for t in llm.calls[0]["tools"]}
    assert "stock_by_age" in llm.calls[0]["messages"][1]["content"]
