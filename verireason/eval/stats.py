"""The Wilson interval: the one confidence interval for a rate in Step 7 (§7.2, §7.3).

Why Wilson and not "p +/- 1.96 * sqrt(p(1-p)/n)" (the Wald interval): our counts are
small (25 human-labelled natural letters, at most 30 adjudicated failures per writer,
about 50 injections per type), and rates near 0 or 1 are common (a rule that catches
50 of 50). Wald then gives an interval of width zero at 0/n or n/n, or one that leaves
[0, 1]. Wilson stays inside [0, 1] and is not degenerate at the edges.

Why here and not in verifier_eval.py (where BUILD_PLAN Task 7.3 names it): adjudication
(7.1), recall (7.3) and the human evaluation (7.5) all need it, and adjudicate.py runs
first; one small shared module avoids an import cycle between the eval modules.
"""

import math
from statistics import NormalDist


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float | None, float | None]:
    """Wilson score interval for k successes out of n, at the given two-sided level.

    n = 0 has no rate, so the interval is (None, None); it is written as null in JSON
    rather than invented (e.g. a writer with no eval letters).
    """
    if n == 0:
        return None, None
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    # max/min only clip float rounding at the edges (the bound at k = 0 can be +-1e-17).
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def rate(k: int, n: int) -> float | None:
    """k / n, or None when there is nothing to divide by."""
    return k / n if n else None
