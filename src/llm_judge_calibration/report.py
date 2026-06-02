"""CalibrationReport: aggregate JudgeScores into agreement + bias + variance metrics."""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from llm_judge_calibration.judges import JudgeScore
from llm_judge_calibration.metrics import (
    exact_match_agreement,
    fleiss_kappa,
    intraclass_correlation,
    krippendorffs_alpha,
    pairwise_kappa_mean,
)


@dataclass
class PerJudgeStats:
    judge: str
    mean: float
    stdev: float
    n_scored: int
    n_failed: int


@dataclass
class DisagreementItem:
    item_id: str
    stdev: float
    scores_by_judge: dict[str, int]


@dataclass
class CalibrationReport:
    """Aggregate report produced from a list of JudgeScores."""

    n_items: int
    n_judges: int
    rubric: str = ""

    pairwise_kappa: float = float("nan")
    krippendorff_alpha: float = float("nan")
    fleiss_kappa: float = float("nan")
    icc: float = float("nan")
    exact_match: float = float("nan")

    per_judge: list[PerJudgeStats] = field(default_factory=list)
    top_disagreement: list[DisagreementItem] = field(default_factory=list)
    n_excluded_items: int = 0

    @classmethod
    def from_scores(
        cls,
        scores: Sequence[JudgeScore],
        rubric: str = "",
        top_n: int = 5,
    ) -> CalibrationReport:
        """Build a report from a flat list of JudgeScores.

        Items where any judge failed to produce a parseable score are
        excluded from the agreement metrics (they're counted in
        `n_excluded_items` so the user sees the loss).
        """
        # Index scores by (item_id, judge)
        judges = sorted({s.judge for s in scores})
        items = sorted({s.item_id for s in scores})

        score_grid: dict[tuple[str, str], JudgeScore] = {}
        for s in scores:
            score_grid[(s.item_id, s.judge)] = s

        usable_items = [
            it for it in items
            if all(score_grid.get((it, j)) is not None and score_grid[(it, j)].score is not None
                   for j in judges)
        ]
        excluded = len(items) - len(usable_items)

        scores_by_judge: dict[str, list[int]] = {j: [] for j in judges}
        for it in usable_items:
            for j in judges:
                s = score_grid[(it, j)]
                assert s.score is not None  # filtered above
                scores_by_judge[j].append(s.score)

        per_judge = _per_judge_stats(scores, judges)

        if len(usable_items) >= 1 and len(judges) >= 2:
            kappa = pairwise_kappa_mean(scores_by_judge)
            alpha = krippendorffs_alpha(scores_by_judge)
            fleiss = fleiss_kappa(scores_by_judge)
            icc = intraclass_correlation(scores_by_judge)
            ema = exact_match_agreement(scores_by_judge)
        else:
            kappa = alpha = fleiss = icc = ema = float("nan")

        top = _top_disagreement(usable_items, judges, score_grid, top_n)

        return cls(
            n_items=len(items),
            n_judges=len(judges),
            rubric=rubric,
            pairwise_kappa=kappa,
            krippendorff_alpha=alpha,
            fleiss_kappa=fleiss,
            icc=icc,
            exact_match=ema,
            per_judge=per_judge,
            top_disagreement=top,
            n_excluded_items=excluded,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "n_judges": self.n_judges,
            "rubric": self.rubric,
            "agreement": {
                "pairwise_kappa": self.pairwise_kappa,
                "krippendorff_alpha": self.krippendorff_alpha,
                "fleiss_kappa": self.fleiss_kappa,
                "icc": self.icc,
                "exact_match": self.exact_match,
            },
            "per_judge": [asdict(p) for p in self.per_judge],
            "top_disagreement": [asdict(d) for d in self.top_disagreement],
            "n_excluded_items": self.n_excluded_items,
        }

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def print_summary(self) -> None:
        print(_format_summary(self))


def _per_judge_stats(scores: Sequence[JudgeScore], judges: Sequence[str]) -> list[PerJudgeStats]:
    out: list[PerJudgeStats] = []
    for j in judges:
        successful = [s.score for s in scores if s.judge == j and s.score is not None]
        n_failed = sum(1 for s in scores if s.judge == j and s.score is None)
        if successful:
            mean = float(statistics.mean(successful))
            stdev = float(statistics.pstdev(successful)) if len(successful) > 1 else 0.0
        else:
            mean = float("nan")
            stdev = float("nan")
        out.append(PerJudgeStats(judge=j, mean=mean, stdev=stdev, n_scored=len(successful), n_failed=n_failed))
    return out


def _top_disagreement(
    item_ids: Sequence[str],
    judges: Sequence[str],
    grid: dict[tuple[str, str], JudgeScore],
    top_n: int,
) -> list[DisagreementItem]:
    ranked: list[DisagreementItem] = []
    for it in item_ids:
        row = [grid[(it, j)].score for j in judges]
        if any(v is None for v in row):
            continue
        clean = [int(v) for v in row]  # type: ignore[arg-type]
        if len(clean) < 2:
            continue
        stdev = float(statistics.pstdev(clean))
        ranked.append(
            DisagreementItem(
                item_id=it,
                stdev=stdev,
                scores_by_judge={j: int(v) for j, v in zip(judges, clean, strict=True)},
            )
        )
    ranked.sort(key=lambda d: d.stdev, reverse=True)
    return ranked[:top_n]


def _format_summary(r: CalibrationReport) -> str:
    sep = "=" * 70
    out: list[str] = []
    out.append(sep)
    out.append("calibration report")
    out.append(sep)
    out.append(f"n items   : {r.n_items}")
    if r.n_excluded_items:
        out.append(f"  (excluded {r.n_excluded_items} items where one or more judges failed)")
    out.append(f"n judges  : {r.n_judges}")
    if r.rubric:
        out.append(f"rubric    : {r.rubric}")
    out.append("")
    out.append("inter-judge agreement")
    out.append(f"  cohen's kappa (pairwise mean)   : {_fmt(r.pairwise_kappa)}  ({_label_kappa(r.pairwise_kappa)})")
    out.append(f"  krippendorff's alpha            : {_fmt(r.krippendorff_alpha)}")
    out.append(f"  fleiss' kappa                   : {_fmt(r.fleiss_kappa)}")
    out.append(f"  intraclass correlation (ICC2k)  : {_fmt(r.icc)}")
    out.append(f"  exact-match agreement           : {_fmt(r.exact_match)}")
    out.append("")
    out.append("per-judge bias (mean score)")
    for p in r.per_judge:
        out.append(f"  {p.judge:<32}: {_fmt(p.mean)}")
    out.append("")
    out.append("per-judge variance")
    for p in r.per_judge:
        out.append(f"  {p.judge:<32}: {_fmt(p.stdev)}")
    out.append("")
    if r.top_disagreement:
        out.append("top disagreement items")
        for d in r.top_disagreement:
            score_str = "  ".join(f"{j}={v}" for j, v in d.scores_by_judge.items())
            out.append(f"  #{d.item_id:<5} stdev={_fmt(d.stdev)}   {score_str}")
        out.append("")
    out.append(sep)
    return "\n".join(out)


def _fmt(x: float) -> str:
    if x != x:  # NaN
        return "  nan"
    return f"{x:>5.2f}"


def _label_kappa(k: float) -> str:
    if k != k:
        return "n/a"
    if k < 0.0:
        return "worse than chance"
    if k < 0.2:
        return "poor"
    if k < 0.4:
        return "fair"
    if k < 0.6:
        return "moderate"
    if k < 0.8:
        return "substantial"
    return "almost perfect"
