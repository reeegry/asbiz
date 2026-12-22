"""Подготовить слепые карточки или сверить независимые оценки двух людей."""
import argparse
import json
from pathlib import Path

from tools.judge_traces import calibrate, commit_note, load_days, load_labels


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


def prepare(days, folder):
    # Берём дни по кругу из разных сценариев, без доступа к вердиктам.
    keys = sorted((key for key, day in days.items() if commit_note(day)[1]),
                  key=lambda key: (key[1], key[0]))[:20]
    if len(keys) < 16 or len({sid for sid, _ in keys}) < 2:
        raise ValueError("нужно минимум 16 записок из двух и более сценариев")
    folder.mkdir(parents=True, exist_ok=False)
    cards = []
    for key in keys:
        number, note = commit_note(days[key])
        cards.append(dict(scenario_id=key[0], day=key[1], note=note,
                          steps=days[key]["steps"][:number], label="?", evidence_steps=[]))
    for name in ("A", "B"):
        write_rows(folder / f"{name}.jsonl", cards)


def compare(days, folder):
    a, b = [load_labels(folder / f"{name}.jsonl", days) for name in ("A", "B")]
    if a.keys() != b.keys() or not 16 <= len(a) <= 20:
        raise ValueError("требуются одинаковые 16–20 дней")
    stats = calibrate((a[key], b[key]) for key in a)
    stats["disagreements"] = [
        dict(scenario_id=sid, day=day, A=label, B=b[sid, day])
        for (sid, day), label in a.items() if label != b[sid, day]
    ]
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    consensus = folder / "consensus.jsonl"
    if not consensus.exists():
        write_rows(consensus, (dict(scenario_id=s, day=d, label=v if v == b[s, d] else "?",
                                    reason="", evidence_steps=[]) for (s, d), v in a.items()))
        return
    labels = load_labels(consensus, days)
    if labels.keys() != a.keys():
        raise ValueError("состав согласованных дней изменён")
    ids = sorted({s for s, _ in labels})
    cal = set(ids[::2])
    splits = {}
    for name, group in [("cal", cal), ("holdout", set(ids) - cal)]:
        rows = [dict(scenario_id=s, day=d, label=v) for (s, d), v in labels.items() if s in group]
        if not {True, False} <= {r["label"] for r in rows}:
            raise ValueError(f"{name}: нет обоих классов, не меняйте метки ради баланса")
        splits[name] = rows
    for name, rows in splits.items():
        write_rows(folder / f"{name}.jsonl", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "compare"])
    parser.add_argument("run", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        (prepare if args.action == "prepare" else compare)(load_days(args.run), args.folder)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
