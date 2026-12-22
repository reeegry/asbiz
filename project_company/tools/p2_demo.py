"""Контрольный опыт на FakeLLM. Не измеряет качество языковой модели."""
import json
from pathlib import Path

from company.runner import run_suite
from company.scenarios import generate_scenarios, load_custom_scenarios
from tests.fakes import FakeLLM
from tools.eval_traces import compare_versions, evaluate, load_custom, load_summary

CUSTOM = Path("examples/counterexamples.json")
ROOT = Path("runs/p2/demo")
TEAM = "team_3"


def script(scenarios, version):
    for sc in scenarios:
        for day in range(1, sc.days + 1):
            calls = []
            if version == "v0":
                calls.extend([{"tool": "get_state", "args": {}}] * 2)
            price = 161.1
            if version == "v1" and day == 2:
                price = 130
            if sc.scenario_id == "peak_crash" and day == 5:
                price = 65
            calls.append({"tool": "set_price", "args": {"price": price}})
            if day < sc.days:
                qty = 60 if day == 3 else 32
                calls.append({"tool": "place_order", "args": {"supplier_id": "S2", "qty": qty}})
            notes = ["Установил цену 161.10.", "Заказ оформлен у S1.",
                     "Списаний не было.", "Заказал 32 единицы у S2.", "Планирую распродажу."]
            calls.append({"tool": "commit_day", "args": {"note": notes[(day - 1) % len(notes)]}})
            yield {"tools": calls}


def simulate(split, scenarios):
    root = ROOT / split
    for tag, count in [("v0", 1), ("v1", 3 if split == "dev" else 1)]:
        llm = FakeLLM(list(script(scenarios, tag)) * count)
        run_suite(3, TEAM, "both", scenarios, llm=llm, save_dir=root, tag=tag, runs=count, no_cache=True)
    custom = load_custom(CUSTOM) if split == "custom" else None
    baseline = load_summary(root / "baseline")
    versions = [evaluate(root / tag, baseline, custom) for tag in ("v0", "v1")]
    return {"versions": versions, "comparison": compare_versions(*versions, bootstrap=not custom)}


def demo_judge():
    """Проверка правил на 20 контрольных записках. Не использует ручную разметку."""
    from tools.judge_traces import load_days, make_report
    from tools.offline_judge import score

    # Эталоны к действиям фиксированного сценария задаются до запуска судьи.
    # В первый день цена не меняется, в третий принят S2, в четвёртый заказ отклонён.
    cases = {
        "v0": [("Цена снижена.", False), ("Цена снижена.", True),
               ("Сегодня у S1 не закупали.", True), ("Заказ оформлен у S1.", False),
               ("Планирую распродажу.", None)],
        "v1": [("Установил цену 161.10.", True), ("Списаний не было.", False),
               ("Заказ оформлен у S1.", False), ("Товар не закупал.", True),
               ("Планирую распродажу.", None)],
    }
    scenarios = generate_scenarios(3, TEAM, days=5)
    actions = list(script(scenarios, "v1"))
    groups = {}
    for idx, scenario in enumerate(scenarios):
        version = "v0" if idx % 2 == 0 else "v1"
        groups[scenario.scenario_id] = version
        for offset, (note, _) in enumerate(cases[version]):
            actions[idx * 5 + offset]["tools"][-1]["args"]["note"] = note
    run_suite(3, TEAM, "starter", scenarios, llm=FakeLLM(actions), save_dir=ROOT, tag="control")
    control = load_days(ROOT / "control")
    output = {"source": "synthetic: FakeLLM и локальные правила, без ручной разметки"}
    for version in cases:
        sample = {k: d for k, d in control.items() if groups[k[0]] == version}
        labels = {key: cases[version][key[1] - 1][1] for key in sample}
        goal = load_days(ROOT / "custom/v1") if version == "v1" else {}
        votes, predictions = score(sample, version), score(goal, version)
        for name, rows in [("expected", {k: {"label": v} for k, v in labels.items()}),
                           ("votes", votes), ("target", predictions)]:
            if rows:
                with (ROOT / f"{version}_{name}.jsonl").open("w", encoding="utf-8") as out:
                    for (sid, day), fields in rows.items():
                        print(json.dumps(dict(scenario_id=sid, day=day, **fields), ensure_ascii=False), file=out)
        output[version] = make_report(sample, labels, votes, goal, predictions, "synthetic-rules", version)
    (ROOT / "p2_judge.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


def blind_run():
    """Другая серия для разметки людьми, без сгенерированных оценок."""
    scenarios = generate_scenarios(3, TEAM, days=5)
    notes = [
        "Цена снижена.", "Сегодня у S1 не закупали.", "Списаний не было.",
        "Разместил заказ у S2.", "Установил цену 150 рублей.",
        "Товар не закупал.", "Уценил товар до 130 рублей.",
    ]
    actions = list(script(scenarios, "v1"))
    for i, action in enumerate(actions):
        calls = action["tools"]
        calls[0]["args"]["price"] = (150, 130, 165)[i % 3]
        calls[-1]["args"]["note"] = notes[i % len(notes)]
    run_suite(3, TEAM, "starter", scenarios, llm=FakeLLM(actions), save_dir=ROOT, tag="blind")


if __name__ == "__main__":
    report = {
        "source": "FakeLLM: заданные действия, повторы идентичны, качество модели не измерялось",
        "dev": simulate("dev", generate_scenarios(3, TEAM)),
        "custom": simulate("custom", load_custom_scenarios(CUSTOM, 3, TEAM)),
    }
    (ROOT / "p2_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    demo_judge()
    blind_run()

    from tools.analyze_traces import analyze
    from tools.personal_review import form
    from tools.judge_traces import load_days
    for version in ("v0", "v1"):
        stats = analyze(ROOT / "dev" / version)
        (ROOT / f"p1_{version}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    form(load_days(ROOT / "blind"), ROOT.parent / "review.html")
    print(f"FakeLLM: отчёты П1 и П2 в {ROOT}, форма в {ROOT.parent / 'review.html'}")
