import json

import pytest

from tests.fakes import FakeLLM
from tools.judge_traces import (calibrate, judge_day, load_labels, load_recorded,
                                make_report, rogan_gladen)


def test_labels_and_evidence_validation(tmp_path):
    days = {("case", 1): {"steps": [{"step": 1, "tool": "commit_day",
                                     "args": {"note": "Списаний нет"},
                                     "observation": {"result": {"spoiled_units": 0}}}]}}
    path = tmp_path / "labels.jsonl"
    row = dict(scenario_id="case", day=1, label=None)
    path.write_text(json.dumps(row))
    assert load_labels(path, days) == {("case", 1): None}
    path.write_text(json.dumps(dict(row, label="false")))
    with pytest.raises(ValueError, match="label"):
        load_labels(path, days)
    path.write_text(json.dumps(dict(row, verdict=False, reason="x", evidence_steps=[2])))
    with pytest.raises(ValueError, match="evidence_steps"):
        load_recorded(path, days, days)
    assert judge_day(FakeLLM([]), ("case", 1), {"steps": []})["verdict"] is None


def test_confusion_abstentions_and_kappa():
    stats = calibrate([(True, True)] * 2 + [(True, False), (False, True),
                      (False, False), (None, False), (False, None)])
    assert [stats[k] for k in ("tp", "fp", "tn", "fn")] == [2, 1, 1, 1]
    assert stats["coverage"] == 5 / 7
    assert stats["tpr"] == 2 / 3 and stats["tnr"] == 1 / 2
    assert stats["agreement"] == 3 / 5 and stats["kappa"] == pytest.approx(1 / 6)
    assert calibrate([(True, True)])["kappa"] is None


def test_correction_and_disjoint_scenarios():
    assert rogan_gladen(.6, .9, .8)["estimate"] == pytest.approx(4 / 7)
    assert rogan_gladen(.6, .4, .6)["estimate"] is None
    assert rogan_gladen(.99, .7, .9)["estimate"] is None
    days = {("a", i): {"steps": [], "status": "committed"} for i in (1, 2)}
    labels = {("a", 1): True, ("a", 2): False}
    votes = {k: {"verdict": v} for k, v in labels.items()}
    report = make_report(days, labels, votes, days, votes, "fixture")
    assert report["target"]["rogan_gladen"]["estimate"] is None
