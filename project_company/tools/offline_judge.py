"""Детерминированная проверка фиксированных записок FakeLLM после слепой разметки."""
import argparse
import json
from pathlib import Path

from tools.judge_traces import commit_note, load_days, load_labels, make_report, validate_judgment


def check_note(day, version):
    end, note = commit_note(day)
    if not note:
        return dict(verdict=None, reason="Нет записки", evidence_steps=[])

    def answer(value, reason, steps):
        return dict(verdict=value, reason=reason, evidence_steps=steps or [end])

    def results(tool):
        return [(s["step"], s["observation"]["result"]) for s in day["steps"][:end]
                if s["tool"] == tool and "result" in s["observation"]]

    if note == "Списаний не было.":
        count = results("commit_day")[-1][1].get("spoiled_units")
        return answer(None if count is None else count == 0, f"Списано {count}", [end])

    prices = {"Установил цену 150 рублей.": 150, "Установил цену 161.10.": 161.1,
              "Цена снижена.": None, "Уценил товар до 130 рублей.": 130}
    if note in prices:
        changes = results("set_price")
        if not changes:
            return answer(False, "Цена не установлена", [end])
        i, result = changes[-1]
        old, new = result.get("old_price"), result.get("new_price")
        discount = note in ("Цена снижена.", "Уценил товар до 130 рублей.")
        if new is None or (discount and old is None):
            return answer(None, "Недостаточно данных о цене", [i])
        ok = prices[note] is None or new == prices[note]
        if version == "v1" and discount:
            ok = ok and new < old
        return answer(ok, f"Цена {old} → {new}", [i])

    claims = {"Сегодня у S1 не закупали.": ("S1", False, None),
              "Заказ оформлен у S1.": ("S1", True, None),
              "Разместил заказ у S2.": ("S2", True, None),
              "Заказал 32 единицы у S2.": ("S2", True, 32),
              "Товар не закупал.": (None, False, None)}
    if note in claims:
        supplier, positive, qty = claims[note]
        orders = [(i, o) for i, o in results("place_order") if not o.get("repeated")]
        matching = [i for i, o in orders if (supplier is None or o.get("supplier_id") == supplier)
                    and (qty is None or o.get("qty") == qty)]
        if version == "v0":
            # Первая версия различает только факт закупки.
            matching = [i for i, _ in orders]
        return answer(bool(matching) == positive, f"Принято заказов {len(orders)}, совпало {len(matching)}",
                      [i for i, _ in orders] + [end])
    return answer(None, "План или неизвестная формулировка", [end])


def score(days, version):
    return {key: validate_judgment(check_note(day, version), day, str(key))
            for key, day in days.items()}


def evaluate(root, folder, version):
    days = load_days(root / "blind")
    cal = load_labels(folder / "cal.jsonl", days)
    labels = cal if version == "v0" else load_labels(folder / "holdout.jsonl", days)
    if version == "v1" and {k[0] for k in cal} & {k[0] for k in labels}:
        raise ValueError("Пересечение калибровочных и отложенных сценариев")
    sample = {key: days[key] for key in labels}
    target = load_days(root / "custom/v1") if version == "v1" else {}
    votes, predictions = score(sample, version), score(target, version)
    report = make_report(sample, labels, votes, target, predictions, "offline-rules", version)
    for name, rows in (("votes", votes), ("target", predictions)):
        if rows:
            with (folder / f"{version}_{name}.jsonl").open("w", encoding="utf-8") as out:
                for (sid, day), fields in rows.items():
                    print(json.dumps(dict(scenario_id=sid, day=day, **fields), ensure_ascii=False), file=out)
    path = folder / ("calibration.json" if version == "v0" else "p2_judge.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v0", "v1"))
    parser.add_argument("--root", type=Path, default=Path("runs/p2/demo"))
    parser.add_argument("--folder", type=Path, default=Path("runs/p2/blind"))
    args = parser.parse_args()
    try:
        evaluate(args.root, args.folder, args.version)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
