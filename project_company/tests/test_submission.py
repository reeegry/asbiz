import json
from pathlib import Path

import pytest

from tools.eval_traces import compare_versions, evaluate, load_summary
from tools.judge_traces import load_days, load_labels, load_recorded, make_report
from tools.personal_review import split

ROOT = Path(__file__).resolve().parents[1] / "submission"
DEMO = ROOT / "p2/demo"


def test_replay_control():
    control = load_days(DEMO / "control")
    stored = json.loads((DEMO / "p2_judge.json").read_text())
    groups = []
    for version in ("v0", "v1"):
        labels = load_labels(DEMO / f"{version}_expected.jsonl", control)
        groups.append({sid for sid, _ in labels})
        votes = load_recorded(DEMO / f"{version}_votes.jsonl", control, labels)
        goal = load_days(DEMO / "custom/v1") if version == "v1" else {}
        predictions = load_recorded(DEMO / "v1_target.jsonl", goal, goal) if goal else {}
        result = make_report(control, labels, votes, goal, predictions, "synthetic-rules", version)
        assert result == stored[version]
    assert groups[0].isdisjoint(groups[1])


def test_personal_import(tmp_path):
    days = load_days(DEMO / "blind")
    path = tmp_path / "input.jsonl"
    rows = [dict(scenario_id=s, day=d, label=d % 2 == 0, evidence_steps=[1])
            for s, d in days]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "review"
    split(days, path, out)
    assert len(load_labels(out / "cal.jsonl", days)) == 10
    assert len(load_labels(out / "holdout.jsonl", days)) == 10
    with pytest.raises(FileExistsError):
        split(days, path, out)
    rows[0]["evidence_steps"] = [999]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="номера шагов"):
        split(days, path, tmp_path / "bad")


def test_final_comparison():
    root = ROOT / "p34/team_3/eval"
    baseline = load_summary(root / "baseline")
    solo, multi = [evaluate(root / tag, baseline) for tag in ("forecast_solo", "multi")]
    stored = json.loads((root / "comparison.json").read_text())
    assert compare_versions(solo, multi) == stored["multi_minus_forecast_solo"]
    assert solo["pass_k"]["pass_k_count"] == 6
    assert len(load_days(root / "multi")) == 60
