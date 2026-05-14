"""Minimal usage example. Set OPENAI_API_KEY (and ANTHROPIC_API_KEY etc.) before running.

```bash
export OPENAI_API_KEY=...
python examples/basic_run.py
```
"""

from __future__ import annotations

from pathlib import Path

from llm_judge_calibration import Benchmark, CalibrationReport, JudgeConfig, JudgeRunner

DATA = Path(__file__).with_name("data") / "mini_eval.jsonl"


def main() -> None:
    bench = Benchmark.from_jsonl(DATA)

    judges = [
        JudgeConfig(model="gpt-4o-mini", scale=(1, 5)),
        # Add more judges by uncommenting:
        # JudgeConfig(model="claude-3-5-sonnet-20240620", scale=(1, 5)),
        # JudgeConfig(model="gpt-4o", scale=(1, 5)),
    ]

    runner = JudgeRunner(
        bench=bench,
        judges=judges,
        rubric="Rate the response on factual accuracy.",
        max_concurrency=4,
    )
    scores = runner.run()

    report = CalibrationReport.from_scores(
        scores, rubric="Rate the response on factual accuracy."
    )
    report.print_summary()
    report.to_json("out/report.json")


if __name__ == "__main__":
    main()
