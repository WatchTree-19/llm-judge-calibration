from __future__ import annotations

import math

from llm_judge_calibration.metrics import (
    cohens_kappa,
    exact_match_agreement,
    fleiss_kappa,
    intraclass_correlation,
    krippendorffs_alpha,
    pairwise_kappa_mean,
)


def test_kappa_perfect_agreement():
    a = [1, 2, 3, 4, 5]
    assert cohens_kappa(a, a) == 1.0


def test_kappa_complete_disagreement_below_chance():
    a = [1, 1, 1, 5, 5, 5]
    b = [5, 5, 5, 1, 1, 1]
    k = cohens_kappa(a, b)
    assert k < 0


def test_kappa_handles_single_category():
    # All raters always returned the same single value -> conventionally perfect.
    a = [3, 3, 3]
    b = [3, 3, 3]
    assert cohens_kappa(a, b) == 1.0


def test_pairwise_kappa_mean_three_judges():
    scores = {
        "j1": [1, 2, 3, 4],
        "j2": [1, 2, 3, 4],
        "j3": [1, 2, 3, 4],
    }
    assert pairwise_kappa_mean(scores) == 1.0


def test_exact_match_agreement_fraction():
    scores = {
        "j1": [1, 2, 3, 4],
        "j2": [1, 2, 9, 4],
        "j3": [1, 9, 3, 4],
    }
    # Items 0 and 3 fully match; items 1 and 2 do not.
    assert exact_match_agreement(scores) == 0.5


def test_krippendorff_perfect_agreement_ordinal():
    scores = {
        "j1": [1, 2, 3, 4, 5],
        "j2": [1, 2, 3, 4, 5],
    }
    alpha = krippendorffs_alpha(scores, level="ordinal")
    # When everyone agrees, observed disagreement is zero -> alpha == 1.
    assert alpha == 1.0


def test_krippendorff_partial_agreement_in_range():
    scores = {
        "j1": [1, 2, 3, 4, 5],
        "j2": [1, 2, 4, 4, 5],
    }
    alpha = krippendorffs_alpha(scores, level="ordinal")
    # Between 0 (chance) and 1 (perfect). Single small disagreement -> high alpha.
    assert 0.5 < alpha < 1.0


def test_krippendorff_nominal_level():
    # Two judges disagree on one of five items, treated as nominal.
    scores = {
        "j1": [1, 2, 3, 4, 5],
        "j2": [1, 2, 4, 4, 5],
    }
    alpha = krippendorffs_alpha(scores, level="nominal")
    assert 0.5 < alpha < 1.0


def test_icc_perfect_when_items_separable_and_judges_consistent():
    # Each item gets a distinct true score; both judges agree exactly.
    scores = {
        "j1": [1, 3, 5, 7, 9],
        "j2": [1, 3, 5, 7, 9],
    }
    icc = intraclass_correlation(scores)
    # Perfect agreement on well-separated items -> ICC very close to 1.
    assert icc > 0.99


def test_icc_drops_when_judges_disagree():
    scores = {
        "j1": [1, 2, 3, 4, 5],   # mean 3.0, full-range judge
        "j2": [2, 1, 3, 2, 1],   # mean 1.8, harsh judge with scrambled ranking
    }
    icc = intraclass_correlation(scores)
    # Disagreeing judges with different overall means -> ICC drops below
    # "good" reliability (and lands in the negative range here).
    assert icc < 0.3


def test_icc_nan_on_perfectly_degenerate_anti_correlation():
    """Perfectly anti-correlated 2-judge input produces zero variance in both
    row and column means; the ICC formula degenerates. We guard with NaN."""
    scores = {
        "j1": [1, 2, 3, 4, 5],
        "j2": [5, 4, 3, 2, 1],
    }
    icc = intraclass_correlation(scores)
    assert math.isnan(icc)


def test_metrics_handle_empty_input():
    assert math.isnan(cohens_kappa([], []))
    assert math.isnan(pairwise_kappa_mean({"only": [1, 2, 3]}))
    assert math.isnan(exact_match_agreement({"only": [1, 2, 3]}))


def test_fleiss_perfect_agreement():
    # All three raters score identically on every item -> kappa == 1.
    scores = {
        "j1": [1, 2, 3, 4, 5],
        "j2": [1, 2, 3, 4, 5],
        "j3": [1, 2, 3, 4, 5],
    }
    assert fleiss_kappa(scores) == 1.0


def test_fleiss_chance_level_is_near_zero():
    # Two raters, two categories, agreement equal to the chance baseline.
    # Both raters use each category exactly half the time and overlap by chance.
    scores = {
        "j1": [1, 1, 2, 2, 1, 1, 2, 2],
        "j2": [1, 2, 1, 2, 1, 2, 1, 2],
    }
    k = fleiss_kappa(scores)
    # Observed and expected agreement are both 0.5 here -> kappa == 0.
    assert abs(k) < 1e-9


def test_fleiss_partial_agreement_in_unit_range():
    # Three raters with one disagreement on a single item -> kappa in (0, 1).
    scores = {
        "j1": [1, 2, 3, 4, 5],
        "j2": [1, 2, 3, 4, 5],
        "j3": [1, 2, 4, 4, 5],
    }
    k = fleiss_kappa(scores)
    assert 0.5 < k < 1.0


def test_fleiss_single_category_returns_one():
    # All ratings collapse into a single category -> by convention perfect.
    scores = {"j1": [3, 3, 3], "j2": [3, 3, 3]}
    assert fleiss_kappa(scores) == 1.0


def test_fleiss_handles_too_few_judges():
    assert math.isnan(fleiss_kappa({"only": [1, 2, 3]}))
