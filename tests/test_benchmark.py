from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_judge_calibration import Benchmark, BenchmarkItem


def test_benchmark_item_from_dict_preserves_metadata():
    row = {
        "id": "001",
        "candidate_response": "Paris",
        "prompt": "Capital of France?",
        "source": "wikipedia",
        "weight": 0.5,
    }
    item = BenchmarkItem.from_dict(row)
    assert item.id == "001"
    assert item.candidate_response == "Paris"
    assert item.prompt == "Capital of France?"
    assert item.metadata == {"source": "wikipedia", "weight": 0.5}


def test_benchmark_item_optional_prompt():
    item = BenchmarkItem.from_dict({"id": "x", "candidate_response": "ok"})
    assert item.prompt is None


def test_benchmark_id_coerced_to_string():
    item = BenchmarkItem.from_dict({"id": 7, "candidate_response": "ok"})
    assert item.id == "7"


def test_benchmark_from_jsonl_roundtrip(tmp_path: Path):
    rows = [
        {"id": "1", "candidate_response": "a", "prompt": "Q1"},
        {"id": "2", "candidate_response": "b", "prompt": "Q2"},
    ]
    p = tmp_path / "bench.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    bench = Benchmark.from_jsonl(p)
    assert len(bench) == 2
    assert bench.items[0].id == "1"
    assert bench.items[1].candidate_response == "b"
    assert bench.name == "bench"


def test_benchmark_from_jsonl_skips_blank_lines(tmp_path: Path):
    p = tmp_path / "with_blanks.jsonl"
    p.write_text(
        '{"id":"1","candidate_response":"a"}\n\n{"id":"2","candidate_response":"b"}\n',
        encoding="utf-8",
    )
    bench = Benchmark.from_jsonl(p)
    assert len(bench) == 2


def test_benchmark_from_jsonl_reports_bad_line(tmp_path: Path):
    p = tmp_path / "bad.jsonl"
    p.write_text(
        '{"id":"1","candidate_response":"a"}\n{ not json }\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        Benchmark.from_jsonl(p)


def test_benchmark_iterates_items():
    items = [
        BenchmarkItem(id="a", candidate_response="x"),
        BenchmarkItem(id="b", candidate_response="y"),
    ]
    bench = Benchmark.from_items(items, name="custom")
    ids = [it.id for it in bench]
    assert ids == ["a", "b"]
    assert bench.name == "custom"
