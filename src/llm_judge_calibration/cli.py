"""Command-line entry point. Run `llm-judge-calibration --help` after install."""

from __future__ import annotations

import argparse
import logging
import sys

from llm_judge_calibration.benchmark import Benchmark
from llm_judge_calibration.judges import DEFAULT_RUBRIC, JudgeConfig, JudgeRunner
from llm_judge_calibration.report import CalibrationReport

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-judge-calibration",
        description="Measure inter-judge agreement and calibration for LLM-as-judge evals.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run judges on a benchmark and produce a report.")
    run.add_argument("--bench", required=True, help="Path to a JSONL benchmark file.")
    run.add_argument(
        "--judge",
        action="append",
        required=True,
        help="A judge model string (litellm-compatible). Pass multiple times.",
    )
    run.add_argument(
        "--rubric",
        default=DEFAULT_RUBRIC,
        help="The grading instruction sent to each judge.",
    )
    run.add_argument(
        "--scale-lo",
        type=int,
        default=1,
        help="Low end of the score scale (default 1).",
    )
    run.add_argument(
        "--scale-hi",
        type=int,
        default=5,
        help="High end of the score scale (default 5).",
    )
    run.add_argument(
        "--max-concurrency",
        type=int,
        default=8,
        help="Maximum parallel judge calls (default 8).",
    )
    run.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for judges (default 0.0).",
    )
    run.add_argument("--out", default=None, help="Optional output JSON path.")
    run.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "verbose", False):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING)

    if args.cmd == "run":
        return _cmd_run(args)
    parser.error(f"unknown command: {args.cmd}")
    return 2


def _cmd_run(args: argparse.Namespace) -> int:
    bench = Benchmark.from_jsonl(args.bench)
    if len(bench) == 0:
        print(f"error: benchmark {args.bench} has no items", file=sys.stderr)
        return 1

    if args.scale_lo >= args.scale_hi:
        print("error: --scale-lo must be strictly less than --scale-hi", file=sys.stderr)
        return 1

    judges = [
        JudgeConfig(
            model=model,
            scale=(args.scale_lo, args.scale_hi),
            temperature=args.temperature,
        )
        for model in args.judge
    ]

    runner = JudgeRunner(
        bench=bench,
        judges=judges,
        rubric=args.rubric,
        max_concurrency=args.max_concurrency,
    )
    scores = runner.run()

    report = CalibrationReport.from_scores(scores, rubric=args.rubric)
    report.print_summary()
    if args.out:
        report.to_json(args.out)
        print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
