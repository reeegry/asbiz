"""Офлайн-карточки и проверка одного файла личной разметки."""
import argparse
import json
from pathlib import Path

from tools.judge_traces import commit_note, indexed_rows, load_days, load_labels
from tools.offline_judge import evaluate


def form(days, output):
    cards = []
    for (sid, day), trace in sorted(days.items(), key=lambda item: item[0][::-1]):
        end, note = commit_note(trace)
        if note:
            cards.append(dict(scenario_id=sid, day=day, note=note, steps=trace["steps"][:end]))
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    payload = json.dumps(cards, ensure_ascii=False).replace("<", "\\u003c")
    output.write_text(template.replace("/*CARDS*/", payload), encoding="utf-8")


def split(days, path, output):
    labels = load_labels(path, days)
    if labels.keys() != days.keys() or not 16 <= len(labels) <= 20:
        raise ValueError("Нужна полная серия из 16–20 дней")
    for key, where, row in indexed_rows(path, days):
        refs = row.get("evidence_steps")
        if (not isinstance(refs, list) or (not refs and labels[key] is not None)
                or any(type(i) is not int or not 1 <= i <= len(days[key]["steps"]) for i in refs)
                or len(set(refs)) != len(refs)):
            raise ValueError(f"{where}: проверьте номера шагов")
    cal = set(sorted({sid for sid, _ in labels})[::2])
    subsets = {"cal": [], "holdout": []}
    for (sid, day), label in labels.items():
        subsets["cal" if sid in cal else "holdout"].append(
            dict(scenario_id=sid, day=day, label=label))
    if any(not {True, False} <= {r["label"] for r in rows} for rows in subsets.values()):
        print("В части выборки нет обоих классов. Не меняйте разметку ради баланса.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "personal.jsonl").write_bytes(path.read_bytes())
    for name, rows in subsets.items():
        (output / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["form", "calibrate", "holdout"])
    parser.add_argument("--root", type=Path, default=Path("submission/p2/demo"))
    parser.add_argument("--folder", type=Path, default=Path("runs/p2/personal"))
    parser.add_argument("--file", type=Path, default=Path("personal.jsonl"))
    args = parser.parse_args()
    try:
        days = load_days(args.root / "blind")
        if args.action == "form":
            form(days, args.root.parent / "review.html")
        elif args.action == "calibrate":
            split(days, args.file, args.folder)
            evaluate(args.root, args.folder, "v0")
        else:
            if not (args.folder / "calibration.json").exists():
                parser.error("Сначала выполните calibrate и разберите ошибки")
            evaluate(args.root, args.folder, "v1")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
