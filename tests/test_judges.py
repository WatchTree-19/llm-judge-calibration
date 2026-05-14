from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from llm_judge_calibration import Benchmark, BenchmarkItem, JudgeConfig, JudgeRunner


def _bench(n: int = 3) -> Benchmark:
    items = [
        BenchmarkItem(id=str(i), candidate_response=f"resp {i}", prompt=f"q {i}")
        for i in range(n)
    ]
    return Benchmark.from_items(items)


def test_parse_score_returns_first_in_scale():
    score = JudgeRunner._parse_score("The answer is 4", (1, 5))
    assert score == 4


def test_parse_score_rejects_out_of_scale():
    # 99 is outside the 1-5 scale; the parser should keep scanning. There's no
    # other integer in this string, so the result should be None.
    score = JudgeRunner._parse_score("99 stars but lol", (1, 5))
    assert score is None


def test_parse_score_handles_no_integer():
    score = JudgeRunner._parse_score("good", (1, 5))
    assert score is None


def test_parse_score_handles_negative_marker():
    # First integer the regex sees is "-1"; -1 is outside the (1,5) scale and
    # gets rejected, but the bare "4" after it should be picked up.
    score = JudgeRunner._parse_score("score: -1, on a 4 scale", (1, 5))
    assert score == 4


def test_runner_requires_at_least_one_judge():
    with pytest.raises(ValueError, match="at least one judge"):
        JudgeRunner(bench=_bench(), judges=[])


def test_runner_dispatches_one_call_per_item_per_judge():
    bench = _bench(2)
    judges = [
        JudgeConfig(model="model-a", label="a"),
        JudgeConfig(model="model-b", label="b"),
    ]
    runner = JudgeRunner(bench=bench, judges=judges)

    async def fake_call_judge(item, judge):  # noqa: ARG001
        # Return a deterministic score based on judge label so we can assert.
        return "5" if judge.display == "a" else "3"

    with patch.object(JudgeRunner, "_call_judge", new=AsyncMock(side_effect=fake_call_judge)):
        results = runner.run()

    assert len(results) == 4  # 2 items * 2 judges
    by_judge: dict[str, list[int]] = {}
    for r in results:
        by_judge.setdefault(r.judge, []).append(r.score)
    assert sorted(by_judge["a"]) == [5, 5]
    assert sorted(by_judge["b"]) == [3, 3]


def test_runner_marks_unparseable_response_as_error():
    bench = _bench(1)
    judges = [JudgeConfig(model="model-a", label="a")]
    runner = JudgeRunner(bench=bench, judges=judges)

    async def fake_call_judge(item, judge):  # noqa: ARG001
        return "I don't know"

    with patch.object(JudgeRunner, "_call_judge", new=AsyncMock(side_effect=fake_call_judge)):
        results = runner.run()

    assert len(results) == 1
    assert results[0].score is None
    assert "unparseable" in (results[0].error or "")


def test_runner_marks_judge_exception_as_error():
    bench = _bench(1)
    judges = [JudgeConfig(model="model-a", label="a")]
    runner = JudgeRunner(bench=bench, judges=judges)

    async def fake_call_judge(item, judge):  # noqa: ARG001
        raise RuntimeError("provider down")

    with patch.object(JudgeRunner, "_call_judge", new=AsyncMock(side_effect=fake_call_judge)):
        results = runner.run()

    assert results[0].score is None
    assert results[0].error == "provider down"


@pytest.mark.asyncio
async def test_run_async_obeys_concurrency_limit():
    bench = _bench(20)
    judges = [JudgeConfig(model="m", label="m")]
    runner = JudgeRunner(bench=bench, judges=judges, max_concurrency=3)

    in_flight = 0
    peak = 0
    lock = asyncio.Lock()

    async def fake_call_judge(item, judge):  # noqa: ARG001
        nonlocal in_flight, peak
        async with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        async with lock:
            in_flight -= 1
        return "3"

    with patch.object(JudgeRunner, "_call_judge", new=AsyncMock(side_effect=fake_call_judge)):
        await runner.run_async()

    assert peak <= 3
