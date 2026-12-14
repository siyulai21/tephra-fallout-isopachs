"""Quantiles and inclusive graphic sorting with explicit terminal support."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q

from .aniakchak_1931_sieve_mass import EPS, HALF, cumulative, hit, shared

METHODS = ("raw_S", "squared_S", "printed")
TARGETS = (5, 16, 50, 84, 95)
SUPPORT = ("closed", "extend", "clip")


@dataclass(frozen=True)
class Crossing:
    index: int
    extended: Q

    @property
    def side(self):
        if self.index == 0:
            return "coarse"
        if self.index == 19:
            return "fine"
        return "closed"

    def phi(self, mode):
        if mode == "extend" or self.side == "closed":
            return self.extended
        if mode == "clip":
            return Q(-5) if self.index == 0 else Q(4)
        if mode != "closed":
            raise ValueError(mode)
        return None

    def permits(self, observed):
        """Open-end checks are directional, not matches to a point."""
        if self.index == 0:
            return observed-HALF <= -5+EPS
        if self.index == 19:
            return observed+HALF+EPS >= 4
        return hit(self.extended, observed)


def cross(curve, target):
    """First reaching sieve and immediate predecessor, including zero bins."""
    if curve is None:
        return None
    if len(curve) != 20 or not 0 < target <= 100:
        raise ValueError("Check target and 20 boundaries")
    t = Q(target, 100)
    previous = Q()
    for i, c in enumerate(curve):
        if c < previous:
            raise ValueError("Nonmonotone cumulative distribution")
        if c >= t:
            # The endpoint coordinates -5.5 and 4.5 are a sensitivity only.
            return Crossing(i, Q(i-11, 2) + Q(1, 2)*(t-previous)/(c-previous))
        previous = c
    return None


def quantiles(s, method):
    curve = cumulative(s, method)
    return [cross(curve, target) for target in TARGETS]


def phi(pick, mode):
    return pick.phi(mode) if pick is not None else None


def sorting(values, literal=False):
    q5, q16, _, q84, q95 = values
    if None in (q5, q16, q84, q95):
        return None
    sign = 1 if literal else -1
    return (q84+sign*q16)/4 + (q95+sign*q5)*Q(5, 33)


def sorting_row(s):
    """Check signs on the author's reported percentiles alone."""
    radius = HALF*(Q(2, 4) + Q(10, 33))
    out = dict(printed=s.sigma, quantile_radius=radius)
    for name, literal in (("plus", True), ("difference", False)):
        sig = sorting(s.quantiles, literal)
        out.update({
            name: sig, name+"_err_phi": sig-s.sigma,
            name+"_match": hit(sig, s.sigma),
            name+"_interval": hit(sig, s.sigma, HALF+radius),
        })
    return out


def quantile_rows(s, results):
    for method, picks in results.items():
        for i, (target, pick) in enumerate(zip(TARGETS, picks, strict=True)):
            printed = s.quantiles[i]
            out = dict(
                rule=method, target=target, index=pick.index if pick else None,
                support=pick.side if pick else "unknown", printed=printed,
                agrees_with_limit=pick.permits(printed) if pick and pick.side != "closed" else None,
            )
            for mode in SUPPORT:
                x = phi(pick, mode)
                out[mode] = x
                out[mode+"_match"] = hit(x, printed)
                out[mode+"_err_phi"] = None if x is None else x-printed
            out["shares_raw"] = shared(out["closed"], phi(results["raw_S"][i], "closed"))
            out["shares_square"] = shared(out["closed"], phi(results["squared_S"][i], "closed"))
            yield out


def interpolated_sorting_rows(s, results):
    for method, picks in results.items():
        for mode in SUPPORT:
            values = [phi(p, mode) for p in picks]
            row = dict(rule=method, support=mode)
            for name, literal in (("plus", True), ("difference", False)):
                sig = sorting(values, literal)
                row[name] = sig
                row[name+"_match"] = hit(sig, s.sigma)
                row[name+"_err_phi"] = sig-s.sigma if sig is not None else None
            yield row
