from __future__ import annotations

import json
from pathlib import Path

from llm_judge_calibration import CalibrationReport, JudgeScore


def _score(item_id: str, judge: str, score: int | None) -> JudgeScore:
    return JudgeScore(item_id=item_id, judge=judge, score=score)


def test_report_from_scores_basic():
    scores = [
        _score("1", "j1", 3),
        _score("1", "j2", 3),
        _score("2", "j1", 4),
        _score("2", "j2", 4),
        _score("3", "j1", 5),
        _score("3", "j2", 5),
    ]
    report = CalibrationReport.from_scores(scores, rubric="rate it")
    assert report.n_items == 3
    assert report.n_judges == 2
    assert report.exact_match == 1.0
    assert report.pairwise_kappa == 1.0
    assert report.n_excluded_items == 0
    assert report.rubric == "rate it"


def test_report_excludes_items_with_judge_failure():
    scores = [
        _score("1", "j1", 3),
        _score("1", "j2", None),  # one judge failed on item 1
        _score("2", "j1", 4),
        _score("2", "j2", 4),
    ]
    report = CalibrationReport.from_scores(scores)
    assert report.n_items == 2  # raw count
    assert report.n_excluded_items == 1
    # only item 2 should be used for agreement metrics
    assert report.exact_match == 1.0


def test_report_per_judge_stats_track_failures():
    scores = [
        _score("1", "j1", 3),
        _score("1", "j2", None),
        _score("2", "j1", 5),
        _score("2", "j2", 4),
    ]
    report = CalibrationReport.from_scores(scores)
    stats = {p.judge: p for p in report.per_judge}
    assert stats["j1"].n_scored == 2
    assert stats["j1"].n_failed == 0
    assert stats["j2"].n_scored == 1
    assert stats["j2"].n_failed == 1


def test_report_to_json_writes_file(tmp_path: Path):
    scores = [
        _score("1", "j1", 3),
        _score("1", "j2", 4),
    ]
    report = CalibrationReport.from_scores(scores)
    out = tmp_path / "nested" / "report.json"
    report.to_json(out)
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["n_judges"] == 2
    assert "agreement" in data
    assert "per_judge" in data


def test_top_disagreement_sorted_by_stdev():
    scores = [
        # item 1: low disagreement
        _score("1", "j1", 3),
        _score("1", "j2", 3),
        _score("1", "j3", 3),
        # item 2: high disagreement
        _score("2", "j1", 1),
        _score("2", "j2", 5),
        _score("2", "j3", 3),
        # item 3: medium disagreement
        _score("3", "j1", 2),
        _score("3", "j2", 3),
        _score("3", "j3", 4),
    ]
    report = CalibrationReport.from_scores(scores, top_n=3)
    item_order = [d.item_id for d in report.top_disagreement]
    # item 2 should be on top, item 1 (zero disagreement) last
    assert item_order[0] == "2"
    assert item_order[-1] == "1"


def test_report_summary_contains_key_lines(capsys):
    scores = [
        _score("1", "j1", 3),
        _score("1", "j2", 4),
        _score("2", "j1", 4),
        _score("2", "j2", 4),
    ]
    report = CalibrationReport.from_scores(scores, rubric="check it")
    report.print_summary()
    captured = capsys.readouterr().out
    assert "calibration report" in captured
    assert "cohen's kappa" in captured
    assert "krippendorff" in captured
    assert "j1" in captured and "j2" in captured
