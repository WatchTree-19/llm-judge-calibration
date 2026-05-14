"""Judge runner. Runs N judge models against a benchmark in parallel."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import BaseModel, Field

from llm_judge_calibration.benchmark import Benchmark, BenchmarkItem

logger = logging.getLogger(__name__)


DEFAULT_RUBRIC = (
    "On a scale of 1 to 5, rate the quality of the response. "
    "Reply with only a single integer 1, 2, 3, 4, or 5."
)


@dataclass(frozen=True)
class JudgeConfig:
    """Configuration for one judge model.

    `model` is any model string `litellm` understands ("gpt-4o-mini",
    "claude-3-5-sonnet-20240620", "together_ai/...", etc).
    """

    model: str
    scale: tuple[int, int] = (1, 5)
    temperature: float = 0.0
    max_tokens: int = 8
    timeout_s: float = 30.0
    label: str | None = None  # display label; defaults to `model`

    @property
    def display(self) -> str:
        return self.label or self.model


class JudgeScore(BaseModel):
    """One judge's score on one item."""

    item_id: str
    judge: str
    score: int | None  # None when the judge failed to return a parseable score
    raw_response: str = ""
    error: str | None = None

    model_config = {"frozen": True}


class JudgeRunner:
    """Runs each judge against each item in a benchmark.

    Uses `litellm` for provider abstraction. All API calls go through
    `litellm.acompletion`. Set the relevant env vars (`OPENAI_API_KEY`,
    `ANTHROPIC_API_KEY`, etc) before running.
    """

    def __init__(
        self,
        bench: Benchmark,
        judges: Iterable[JudgeConfig],
        rubric: str = DEFAULT_RUBRIC,
        max_concurrency: int = 8,
    ):
        self.bench = bench
        self.judges = list(judges)
        if not self.judges:
            raise ValueError("at least one judge required")
        self.rubric = rubric
        self.max_concurrency = max_concurrency
        self._sem = asyncio.Semaphore(max_concurrency)

    def run(self) -> list[JudgeScore]:
        """Blocking entry point. Runs the async pipeline to completion."""
        return asyncio.run(self.run_async())

    async def run_async(self) -> list[JudgeScore]:
        tasks: list[asyncio.Task[JudgeScore]] = []
        for item in self.bench:
            for judge in self.judges:
                tasks.append(asyncio.create_task(self._score_one(item, judge)))
        return list(await asyncio.gather(*tasks))

    async def _score_one(self, item: BenchmarkItem, judge: JudgeConfig) -> JudgeScore:
        async with self._sem:
            try:
                raw = await self._call_judge(item, judge)
            except Exception as exc:  # noqa: BLE001 - judge failures are surfaced, not raised
                logger.warning("judge %s failed on %s: %s", judge.display, item.id, exc)
                return JudgeScore(
                    item_id=item.id,
                    judge=judge.display,
                    score=None,
                    error=str(exc),
                )

        score = self._parse_score(raw, judge.scale)
        return JudgeScore(
            item_id=item.id,
            judge=judge.display,
            score=score,
            raw_response=raw,
            error=None if score is not None else f"unparseable: {raw!r}",
        )

    async def _call_judge(self, item: BenchmarkItem, judge: JudgeConfig) -> str:
        # litellm is imported lazily so unit tests can mock it via monkeypatch
        # without requiring the dep to be installed at test time.
        from litellm import acompletion  # type: ignore[import-not-found]

        user_msg = _build_prompt(item, self.rubric, judge.scale)
        response = await acompletion(
            model=judge.model,
            messages=[{"role": "user", "content": user_msg}],
            temperature=judge.temperature,
            max_tokens=judge.max_tokens,
            timeout=judge.timeout_s,
        )
        return response["choices"][0]["message"]["content"]

    @staticmethod
    def _parse_score(raw: str, scale: tuple[int, int]) -> int | None:
        """Extract the first integer in `raw` that falls within `scale`."""
        lo, hi = scale
        for match in re.finditer(r"-?\d+", raw):
            try:
                n = int(match.group())
            except ValueError:
                continue
            if lo <= n <= hi:
                return n
        return None


def _build_prompt(item: BenchmarkItem, rubric: str, scale: tuple[int, int]) -> str:
    lo, hi = scale
    parts: list[str] = []
    parts.append(rubric)
    parts.append(f"Use the scale {lo} (worst) to {hi} (best).")
    parts.append("Reply with only the integer score, nothing else.")
    parts.append("")
    if item.prompt is not None:
        parts.append("=== PROMPT ===")
        parts.append(item.prompt)
        parts.append("")
    parts.append("=== RESPONSE ===")
    parts.append(item.candidate_response)
    parts.append("")
    parts.append("Score:")
    return "\n".join(parts)
