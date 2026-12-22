"""Печать таблицы Л11 и эпизодов для ручного разбора после замеров dev."""
import argparse
import json
from pathlib import Path
from statistics import mean


def print_results(root: Path) -> None:
    def read(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    baseline = read("baseline/summary.json")
    runs = [f"v1/run_{i}" for i in range(1, 4)]
    print("| Версия | Прибыль, ₽ | Списано | Дефицит | Вызовы | Взв. токены |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, paths in [("baseline", ["baseline"]), ("v0", ["v0"]), ("v1", runs)]:
        episodes = []
        for path in paths:
            data = read(f"{path}/summary.json")
            if data["profile"] != baseline["profile"] or len(data["episodes"]) != 4:
                raise ValueError(f"{path}: проверьте профиль и полноту dev")
            episodes.extend(data["episodes"])
        keys = ("net_profit", "total_spoiled", "total_stockouts", "llm_calls", "weighted_tokens")
        values = [f"{mean(ep[k] for ep in episodes):.2f}" for k in keys]
        print("|", label, "|", " | ".join(values), "|")

    score = read("v1/pass_k.json")
    print(f"\npass^3 = {score['pass_k_count']}/{score['scenarios_total']}")
    for path in ["v0", *runs]:
        print(f"\n{path}")
        with (root / path / "traces.jsonl").open(encoding="utf-8") as traces:
            for line in traces:
                episode = json.loads(line)
                for day in episode["days"]:
                    steps = day["steps"]
                    if (day["spoiled_units"] or day["stockout_units"]
                            or day["status"] != "committed"
                            or any(s["tool"] in ("get_state", "get_reports")
                                   or "error" in s["observation"] for s in steps)):
                        print(episode["scenario_id"], "день", day["day"], day["status"],
                              "списано", day["spoiled_units"], "дефицит", day["stockout_units"])
                        for step in steps:
                            print(step["step"], step["tool"], step["args"],
                                  step["observation"].get("error", ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="например, runs/company/v3_team_3_dev")
    print_results(parser.parse_args().root)
