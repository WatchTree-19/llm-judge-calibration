"""Inter-rater agreement metrics: Cohen's kappa, Krippendorff's alpha,
Fleiss' kappa, intraclass correlation, exact-match agreement."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np


def cohens_kappa(rater_a: Sequence[int], rater_b: Sequence[int]) -> float:
    """Cohen's kappa for two raters scoring the same items.

    Returns the chance-corrected agreement. -1.0 to 1.0; 1.0 is perfect
    agreement, 0.0 is chance.
    """
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must score the same number of items")
    if not rater_a:
        return float("nan")

    a = np.asarray(rater_a, dtype=int)
    b = np.asarray(rater_b, dtype=int)
    categories = sorted(set(a.tolist()) | set(b.tolist()))
    n = len(a)

    # observed agreement
    p_o = float((a == b).mean())

    # expected agreement under independence
    p_e = 0.0
    for c in categories:
        p_a = float((a == c).mean())
        p_b = float((b == c).mean())
        p_e += p_a * p_b

    if p_e >= 1.0:
        # All raters always returned the same single category; convention is
        # to call this perfect agreement.
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)


def pairwise_kappa_mean(scores_by_judge: dict[str, Sequence[int]]) -> float:
    """Mean of Cohen's kappa across all judge pairs."""
    judges = list(scores_by_judge.keys())
    if len(judges) < 2:
        return float("nan")
    kappas: list[float] = []
    for j1, j2 in combinations(judges, 2):
        kappas.append(cohens_kappa(scores_by_judge[j1], scores_by_judge[j2]))
    return float(np.mean(kappas))


def exact_match_agreement(scores_by_judge: dict[str, Sequence[int]]) -> float:
    """Fraction of items where all judges gave the same score."""
    judges = list(scores_by_judge.keys())
    if len(judges) < 2:
        return float("nan")
    columns = np.array([scores_by_judge[j] for j in judges]).T  # shape (n_items, n_judges)
    if columns.size == 0:
        return float("nan")
    matched = np.array([len(set(row.tolist())) == 1 for row in columns])
    return float(matched.mean())


def krippendorffs_alpha(
    scores_by_judge: dict[str, Sequence[int]],
    level: str = "ordinal",
) -> float:
    """Krippendorff's alpha for `n_judges` rating `n_items`.

    Supports `nominal` and `ordinal` (default) measurement levels.
    Items where any judge produced a None should be filtered before calling.
    """
    if level not in {"nominal", "ordinal"}:
        raise ValueError(f"unsupported level: {level!r}")

    judges = list(scores_by_judge.keys())
    if len(judges) < 2:
        return float("nan")

    matrix = np.array([scores_by_judge[j] for j in judges], dtype=int)
    n_judges, n_items = matrix.shape
    if n_items == 0:
        return float("nan")

    # Build the coincidence matrix.
    categories = sorted(set(matrix.flatten().tolist()))
    cat_index = {c: i for i, c in enumerate(categories)}
    n_cats = len(categories)
    if n_cats == 0:
        return float("nan")

    coincidence = np.zeros((n_cats, n_cats), dtype=float)
    for col in matrix.T:
        m = len(col)  # judges per item; constant here
        if m < 2:
            continue
        # For each ordered pair (rater_i, rater_j) with i != j, accumulate 1/(m-1).
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                coincidence[cat_index[int(col[i])], cat_index[int(col[j])]] += 1.0 / (m - 1)

    n_per_cat = coincidence.sum(axis=1)  # marginal totals
    n_total = n_per_cat.sum()
    if n_total == 0:
        return float("nan")

    delta = _delta_matrix(categories, level)
    observed = float((coincidence * delta).sum())
    expected = 0.0
    for c in range(n_cats):
        for k in range(n_cats):
            if c == k:
                continue
            expected += n_per_cat[c] * n_per_cat[k] * delta[c, k]
    if n_total > 1:
        expected /= n_total - 1
    if expected == 0:
        return 1.0 if observed == 0 else float("nan")
    return 1.0 - observed / expected


def _delta_matrix(categories: list[int], level: str) -> np.ndarray:
    n = len(categories)
    delta = np.zeros((n, n), dtype=float)
    if level == "nominal":
        for i in range(n):
            for j in range(n):
                if i != j:
                    delta[i, j] = 1.0
    elif level == "ordinal":
        # difference squared between category ranks
        for i in range(n):
            for j in range(n):
                delta[i, j] = (categories[i] - categories[j]) ** 2
    return delta


def fleiss_kappa(scores_by_judge: dict[str, Sequence[int]]) -> float:
    """Fleiss' kappa for `n_judges` rating `n_items` into K nominal categories.

    Treats categories as nominal (Fleiss' original definition). For ordinal-level
    agreement on the same data, use `krippendorffs_alpha(..., level="ordinal")`.

    P_o = (1 / (N * n * (n - 1))) * sum_i [(sum_j n_ij^2) - n]
    P_e = sum_j p_j^2,  where p_j is the global proportion of ratings in category j
    kappa = (P_o - P_e) / (1 - P_e)

    Where N = number of items, n = raters per item (constant here), n_ij = number of
    raters assigning item i to category j.
    """
    judges = list(scores_by_judge.keys())
    if len(judges) < 2:
        return float("nan")
    matrix = np.array([scores_by_judge[j] for j in judges], dtype=int)  # (n_raters, N)
    n_raters, n_items = matrix.shape
    if n_items == 0 or n_raters < 2:
        return float("nan")

    categories = sorted(set(matrix.flatten().tolist()))
    cat_index = {c: i for i, c in enumerate(categories)}
    n_cats = len(categories)
    if n_cats == 0:
        return float("nan")

    # n_ij counts: rows = items, cols = categories.
    counts = np.zeros((n_items, n_cats), dtype=int)
    for r in range(n_raters):
        for i in range(n_items):
            counts[i, cat_index[int(matrix[r, i])]] += 1

    # P_o: mean agreement across items.
    row_sums = counts.sum(axis=1)  # all equal n_raters, but compute defensively
    # per-item agreement = (sum_j n_ij^2 - n) / (n * (n - 1))
    per_item_p = (counts.astype(float) ** 2).sum(axis=1) - row_sums
    denom = row_sums * (row_sums - 1)
    # If any item has n=1 the denom is 0; the metric is undefined.
    if np.any(denom == 0):
        return float("nan")
    p_o = float((per_item_p / denom).mean())

    # P_e: chance agreement from marginal category proportions.
    p_j = counts.sum(axis=0).astype(float) / counts.sum()
    p_e = float((p_j ** 2).sum())

    if p_e >= 1.0:
        # All ratings collapsed into one category -> conventionally perfect.
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)


def intraclass_correlation(scores_by_judge: dict[str, Sequence[int]]) -> float:
    """ICC(2,k) - average score reliability when k judges rate each item.

    Treats judges as a random sample of possible judges and reports the
    reliability of the averaged score across them.
    """
    judges = list(scores_by_judge.keys())
    if len(judges) < 2:
        return float("nan")

    matrix = np.array([scores_by_judge[j] for j in judges], dtype=float)  # (k, n)
    k, n = matrix.shape
    if n < 2:
        return float("nan")

    grand_mean = matrix.mean()
    row_means = matrix.mean(axis=1)  # per-judge means, length k
    col_means = matrix.mean(axis=0)  # per-item means,  length n

    # sums of squares
    ss_between_items = k * float(((col_means - grand_mean) ** 2).sum())
    ss_between_judges = n * float(((row_means - grand_mean) ** 2).sum())
    ss_total = float(((matrix - grand_mean) ** 2).sum())
    ss_error = ss_total - ss_between_items - ss_between_judges

    df_items = n - 1
    df_judges = k - 1
    df_error = df_items * df_judges
    if df_error <= 0:
        return float("nan")

    ms_items = ss_between_items / df_items
    ms_judges = ss_between_judges / df_judges
    ms_error = ss_error / df_error

    # ICC(2,k) - two-way random effects, average measures, absolute agreement
    denom = ms_items + (ms_judges - ms_error) / n
    if denom <= 0:
        return float("nan")
    return (ms_items - ms_error) / denom
