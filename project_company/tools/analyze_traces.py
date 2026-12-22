"""Сводка П1 для одного прогона или каталога с run_1, ..., run_k.

Повтор — чтение того же инструмента с теми же аргументами в течение дня.
Исправление — следующий вызов того же инструмента в этот день успешен
после retry=true. Доля исправлений считается среди ошибок retry=true.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

READS = {"get_state", "get_reports", "read_notes"}


def ratio(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def analyze(root: Path) -> dict:
    score_path = root / "pass_k.json"
    score = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else None
    if score:
        folders = [root / f"run_{i}" for i in range(1, score["k"] + 1)]
    else:
        folders = sorted(root.glob("run_[0-9]*")) or [root]

    tools, statuses = Counter(), Counter()
    reads = repeated = retry_true = retry_false = corrected = 0
    profit = tokens = 0.0
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        for episode in summary["episodes"]:
            profit += episode["net_profit"]
            tokens += episode["weighted_tokens"]
        with (folder / "traces.jsonl").open(encoding="utf-8") as traces:
            for line in traces:
                if not line.strip():
                    continue
                for day in json.loads(line)["days"]:
                    statuses[day["status"]] += 1
                    seen, pending = set(), set()
                    for step in day["steps"]:
                        name, obs = step["tool"], step["observation"]
                        tools[name] += 1
                        if name in READS:
                            reads += 1
                            args = step["args"]
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except ValueError:
                                    pass  # В трассе могут быть невалидные аргументы.
                            key = (name, json.dumps(args, sort_keys=True))
                            repeated += key in seen
                            seen.add(key)
                        if name in pending:
                            corrected += "result" in obs
                            pending.remove(name)
                        if obs.get("retry") is True:
                            retry_true += 1
                            pending.add(name)
                        elif obs.get("retry") is False:
                            retry_false += 1

    report = {
        "runs": len(folders),
        "tools": dict(tools),
        "statuses": dict(statuses),
        "reads": reads,
        "repeated_reads": repeated,
        "repeated_read_rate": ratio(repeated, reads),
        "retry_true": retry_true,
        "retry_false": retry_false,
        "corrected": corrected,
        "correction_rate": ratio(corrected, retry_true),
        "net_profit": round(profit, 2),
        "weighted_tokens": round(tokens, 1),
        "profit_per_1000_weighted_tokens": ratio(1000 * profit, tokens),
    }
    if score:
        report["pass_k"] = {key: score[key] for key in (
            "k", "scenarios_total", "pass_k_count", "pass_k_rate",
            "pass_at_k_count", "pass_at_k_rate",
        )}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Каталог v0, v1 или run_N")
    try:
        print(json.dumps(analyze(parser.parse_args().directory), ensure_ascii=False, indent=2))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
