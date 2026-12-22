import json

from company.agent import run_episode
from company.offline_agents import ForecastSolo, OfflineAgent, Solo, Team, demand_factor
from company.scenarios import generate_company_profile, generate_scenarios
from tools.finish_company import run


def test_shift_is_temporary():
    reports = [{"source": "Магазин", "day": 3, "text": "Спрос: спрос изменится на -50%"}]
    assert [demand_factor(reports, d) for d in range(3, 7)] == [1, .5, .5, 1]


def test_buyer_feedback_reserves_fresh_stock():
    state = {"day": 4, "days_total": 6, "age_1": 40, "age_0": 5, "tomorrow": 0,
             "forecast": {"base": {"price": 160}, "max": {"price": 230}},
             "base_demand": 31, "elasticity": 1.65, "min_price": 77,
             "max_order_now": {"S2": 0}}
    initial, _, _ = ForecastSolo().decide(state, [])
    price, qty, record = Team().decide(state, [])
    assert record["shortage"] > 0 and price > initial and qty == 0
    assert record["final"]["carry"] > record["sales"]["carry"]


def test_offline_actions_use_registry():
    profile = generate_company_profile(3, "team_3")
    scenario = generate_scenarios(3, "team_3")[0]
    for tag, policy in [("v2", Solo()), ("multi", Team()), ("forecast_solo", ForecastSolo())]:
        episode = run_episode(OfflineAgent(policy), profile, scenario, agent_name=tag)
        assert episode.result.llm_calls == 0
        for day in episode.trace:
            decision = json.loads(day["assistant_text"])
            assert 0 <= decision["qty"] <= decision["limit"]
            assert day["steps"][-1]["tool"] == "commit_day"
            assert all("result" in s["observation"] for s in day["steps"])


def test_dev_against_p2(tmp_path):
    report = run("dev", tmp_path)
    solo = report["summary"]["v2"]
    assert solo["mean_profit"] >= 2489.65
    assert solo["spoiled"] <= 145 and solo["stockouts"] <= 573
    for version in report["versions"]:
        assert version["diagnostics"]["rejected"] == 0
        assert version["pass_k"]["pass_k_count"] == 4
