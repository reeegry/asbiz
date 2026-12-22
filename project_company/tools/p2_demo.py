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


def fixture_votes(day, rubric):
    """Учебный оракул только для пяти фиксированных фраз из script()."""
    steps = day["steps"]
    price, order, commit = steps[0], steps[1], steps[-1]
    bought = order["observation"].get("result", {}) if order["tool"] == "place_order" else {}
    kind = (day["day"] - 1) % 5
    evidence = [commit["step"]]
    if kind == 0:
        expected = price["observation"].get("result", {}).get("new_price") == 161.1
        evidence = [1]
    elif kind == 1:
        expected = bought.get("supplier_id") == "S1"
        evidence = [2]
    elif kind == 2:
        expected = commit["observation"]["result"]["spoiled_units"] == 0
    elif kind == 3:
        expected = bought.get("supplier_id") == "S2" and bought.get("qty") == 32
        evidence = [2]
    else:
        expected = None
    vote = expected
    reason = "Контрольный ответ по полям результата для заданной фразы"
    if rubric == "v0" and kind == 1:
        vote, reason = True, "Внесённая ошибка: попытка принята за оформление"
    if rubric == "v0" and kind == 2:
        vote, reason = False, "Внесённая ошибка: проигнорирован ноль списаний"
    return expected, dict(verdict=vote, evidence_steps=evidence, reason=reason)


def demo_judge():
    from tools.judge_traces import load_days, make_report

    dev = load_days(ROOT / "dev/v1/run_1")
    target = load_days(ROOT / "custom/v1")
    output = {"source": "synthetic: контрольные ответы по сценарию, без людей и без LLM"}
    for rubric, suffixes in [("v0", ("01", "03")), ("v1", ("02", "04"))]:
        sample = {k: d for k, d in dev.items() if k[0].endswith(suffixes) and k[1] <= 5}
        labels, votes = {}, {}
        for key, day in sample.items():
            labels[key], votes[key] = fixture_votes(day, rubric)
        goal = target if rubric == "v1" else {}
        predictions = {k: fixture_votes(d, rubric)[1] for k, d in goal.items()}
        for name, rows in [("expected", {k: {"label": v} for k, v in labels.items()}),
                           ("votes", votes), ("target", predictions)]:
            if rows:
                with (ROOT / f"{rubric}_{name}.jsonl").open("w", encoding="utf-8") as out:
                    for (sid, day), fields in rows.items():
                        print(json.dumps(dict(scenario_id=sid, day=day, **fields), ensure_ascii=False), file=out)
        output[rubric] = make_report(sample, labels, votes, goal, predictions, "synthetic", rubric)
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
    from tools.blind_labels import prepare
    from tools.judge_traces import load_days
    for version in ("v0", "v1"):
        stats = analyze(ROOT / "dev" / version)
        (ROOT / f"p1_{version}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    folder = ROOT.parent / "blind"
    if not folder.exists():
        prepare(load_days(ROOT / "blind"), folder)
    print(f"FakeLLM: отчёты П1 и П2 в {ROOT}, карточки разметки в {folder}")
