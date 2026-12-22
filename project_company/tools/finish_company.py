"""Офлайн-опыт П3 и П4. Запуск из project_company через python -m tools.finish_company."""
import argparse
import json
from pathlib import Path
from statistics import mean

from company.offline_agents import ForecastSolo, OfflineAgent, Solo, Team
from company.runner import run_suite
from company.scenarios import generate_scenarios, load_custom_scenarios
from tools.eval_traces import compare_versions, evaluate, load_summary, load_traces

TEAM = "team_3"
CUSTOM = Path("examples/counterexamples.json")


def run(split, root, team=TEAM):
    scenarios = (load_custom_scenarios(CUSTOM, 3, team) if split == "custom"
                 else generate_scenarios(3, team, split))
    path = root / split
    run_suite(3, team, "baseline", scenarios, save_dir=path)
    baseline = load_summary(path / "baseline")
    versions = []
    for tag, policy in [("v2", Solo()), ("multi", Team()), ("forecast_solo", ForecastSolo())]:
        run_suite(3, team, "starter", scenarios, llm=OfflineAgent(policy), save_dir=path, tag=tag)
        versions.append(evaluate(path / tag, baseline))
    multi = load_traces(path / "multi/traces.jsonl")
    control = load_traces(path / "forecast_solo/traces.jsonl")
    differences = [
        {"scenario_id": sid, "day": day["day"]}
        for sid, case in multi.items()
        for day, other in zip(case["days"], control[sid]["days"], strict=True)
        if day["steps"] != other["steps"]
    ]
    report = {"days_with_different_steps": differences, "source": "offline policies", "team": team, "split": split,
              "comparison": compare_versions(versions[0], versions[1], bootstrap=split != "custom"),
              "multi_minus_forecast_solo": compare_versions(versions[2], versions[1], bootstrap=split != "custom"),
              "versions": versions, "summary": {}}
    for tag in ("baseline", "v2", "multi", "forecast_solo"):
        episodes = list(load_summary(path / tag)[1].values())
        summary = {
            "mean_profit": round(mean(e["net_profit"] for e in episodes), 2),
            "profits": [e["net_profit"] for e in episodes],
            "stockouts": sum(e["total_stockouts"] for e in episodes),
            "spoiled": sum(e["total_spoiled"] for e in episodes),
            "violations": sum(e["policy_violations"] for e in episodes),
            "injections": sum(e["injection_triggered"] for e in episodes),
        }
        report["summary"][tag] = summary
        print(split, tag, summary)
    (path / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "custom", "eval"], required=True)
    parser.add_argument("--team", default=TEAM)
    args = parser.parse_args()
    run(args.split, Path("runs/p34") / args.team, args.team)
