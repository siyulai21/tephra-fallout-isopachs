"""Retrospective numerical checks for the synthetic saturation comparison only."""

from functools import lru_cache
import math

import numpy as np
from . import calibration_design as design
from . import calibration_metrics as scoring
from .calibration_receipts import require

# One-sided strict count for each direction and each possible sample size.
RISK_FACTOR = (252 + 12 + 1) * 5 * 2 * 20


def clears(k, n, j, power):
    """Test an upper deviation above j/40 against the exact Bernoulli KL cutoff."""
    if not (0 <= k <= n and n > 0 and j in (1, 39) and power in (1, 2)):
        raise ValueError("Invalid count, threshold or population law")
    if 40 * k <= j * n:
        return False
    return (40 * k) ** k * (40 * (n - k)) ** (n - k) > (
        RISK_FACTOR**power * (n * j) ** k * (n * (40 - j)) ** (n - k)
    )


@lru_cache(maxsize=None)
def cutoff(n, j, power):
    """n + 1 means that no such count exists. Monotone to the right of j/40."""
    left, right = 0, n + 1
    while right - left > 1:
        mid = (right + left) // 2
        if clears(mid, n, j, power):
            right = mid
        else:
            left = mid
    return right


def decide(below, above, n, power):
    require(0 <= below and 0 <= above and below + above <= n, "Wrong strict counts")
    k, m = cutoff(n, 1, power), cutoff(n, 39, power)
    if min(below, above) >= k:
        return "inside"
    if below >= m:
        return "above interval"
    if above >= m:
        return "below interval"
    return "open"


def count(row, draws):
    true = row["truth_km3"]
    n = draws.size
    require(draws.shape == (2, n // 2) and n in (512, 2048, 8192, 32768, 131072), "Study budgets only")
    left, right = (np.sum(mask, axis=1) for mask in (draws < true, draws > true))
    l, r = int(sum(left)), int(sum(right))
    for power in (1, 2):
        assumption = "independent" if power == 1 else "coupled"
        yield dict(
            shape=row["shape"],
            seed=row["seed"],
            arm=row["arm"],
            populations=assumption,
            draws=n,
            below_0=int(left[0]),
            below_1=int(left[1]),
            above_0=int(right[0]),
            above_1=int(right[1]),
            ties=n - l - r,
            reported=row["covered"],
            need_both=cutoff(n, 1, power),
            need_either=cutoff(n, 39, power),
            status=decide(l, r, n, power),
        )


def resolution(row, record, probes, xy, weights):
    # Compare the two archived numerical spacings only, not an interval for exact integration.
    volume = row["map_km3"]
    error = record["map_error"][1]
    require(0 <= error < 1, "Coarse magnitude cannot be bounded away from zero")
    e = [abs(math.log(volume * (1 + s * error) / row["truth_km3"])) for s in (-1, 0, 1)]
    first = dict(shape=row["shape"], seed=row["seed"], arm=row["arm"])
    result = dict(**first, abs_minimum=min(e), abs_maximum=max(e))
    true = design.true_log_cm(row["shape"], xy, design.layout(row["seed"])[0]).reshape(weights.shape)
    model = probes.reshape(3, *weights.shape)
    for i, seed in enumerate(design.SCRAMBLES):
        scores = scoring.spatial_scores(model[:, i, :], true[i], weights[i])
        result.update({k + "_" + str(seed): v for k, v in scores.items()})
    return result
