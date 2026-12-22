import json
from pathlib import Path

from company.agent import _day_prompt, run_day_agent
from company.offline_agents import OfflineAgent, Solo
from company.scenarios import generate_company_profile, load_custom_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy, order_limits
from tests.fakes import FakeLLM
from tools.p2_demo import script


def high():
    scenarios = load_custom_scenarios(Path("examples/counterexamples.json"), 3, "team_3")
    return next(s for s in scenarios if s.scenario_id == "high")


def replay(days):
    scenario = high()
    sim = CompanySim(generate_company_profile(3, "team_3"), scenario)
    ctx = ToolContext(sim, approve=default_order_policy)
    registry = build_registry(3)
    llm = FakeLLM(list(script([scenario], "v1")))
    for _ in range(days):
        run_day_agent(llm, registry, ctx, "test")
    return sim, registry, ctx


def test_replay_high_same_state():
    sim, reg, ctx = replay(3)
    assert sim.day == 4 and sim.stock == 60 and order_limits(sim)["S2"] == 1
    assert "max_order_now" not in _day_prompt(sim)
    assert json.loads(_day_prompt(sim, v2=True).splitlines()[0])["max_order_now"]["S2"] == 1
    for _ in range(2):
        out = run_day_agent(OfflineAgent(Solo()), reg, ctx, "test", v2=True)
        assert out.status == "committed"
        assert not any("error" in step.observation for step in out.steps)
    assert sim.history[4].stockout_units <= 40


def test_transit_duplicate_and_cash():
    sim, reg, ctx = replay(2)
    assert sim.stock == 0 and order_limits(sim)["S2"] == 61
    args = {"supplier_id": "S2", "qty": 60}
    reg.call("place_order", args, ctx)
    assert order_limits(sim)["S1"] == 1
    assert reg.call("place_order", args, ctx)["result"]["repeated"]
    assert order_limits(sim)["S2"] == 1
    sim.cash = sim.suppliers["S2"].unit_cost - 0.01
    assert order_limits(sim)["S2"] == 0


def test_deadline_and_initial_excess():
    sim, _, _ = replay(0)
    assert not any(order_limits(sim).values())
    while sim.day < sim.scenario.days - 1:
        sim.commit_day()
    assert order_limits(sim)["S1"] == 0 < order_limits(sim)["S2"]
    sim.commit_day()
    assert not any(order_limits(sim).values())
