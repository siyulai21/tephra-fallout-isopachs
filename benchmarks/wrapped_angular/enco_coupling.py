"""What follows from four survival brackets alone? Exact finite probability checks.

This post hoc calculation takes the numerical bounds as inputs. It does not
verify the underlying volcano models. No packages or Git history are needed.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction as F
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "comparisons/wrapped-angular-covariance/enco-convex-volume/decisions.csv"
DIGEST = "79b63bf3b4f8fb12c6ec4aa47175cc2989fb425abecb2e9af52acb367ef8c131"
TARGETS = (F(100), F(10_000), F(1_000_000), F("1083210579581.27"))
UNIT = F(1, 2**40)


class Pair(NamedTuple):
    weight: F
    x: F
    y: F


def decimal(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


@dataclass(frozen=True)
class Brackets:
    t: tuple[F, ...]
    left: tuple[F, ...]  # floors for Pr(X>t)
    right: tuple[F, ...]  # ceilings for Pr(Y>t)

    def __post_init__(self):
        if not (len(self.t) == len(self.left) == len(self.right) > 0):
            raise ValueError("Need matching nonempty bands")
        if self.t[0] <= 0 or any(a >= b for a, b in pairwise(self.t)):
            raise ValueError("Thresholds must be positive and strictly increasing")
        if any(a < b for col in (self.left, self.right) for a, b in pairwise(col)):
            raise ValueError("Survival limits must be nonincreasing")
        if any(not 0 <= b <= a <= 1 for a, b in zip(self.left, self.right, strict=True)):
            raise ValueError("This construction requires ordered survival bounds")

    def gap(self, r):
        """A mass that every coupling must place on X>rY."""
        if r < 1:
            raise ValueError("Use a factor of at least one")
        return max(
            [F(0)]
            + [
                self.left[i] - self.right[j]
                for i, a in enumerate(self.t)
                for j, b in enumerate(self.t)
                if a >= r * b
            ]
        )

    def integral(self):
        """Log loss in natural units, from disjoint threshold intervals."""
        return sum(
            (
                decimal(max(F(0), self.left[i + 1] - self.right[i])) * decimal(b / a).ln()
                for i, (a, b) in enumerate(pairwise(self.t))
            ),
            Decimal(0),
        )

    def _bins(self, shift):
        # Tail rank u, with the rank for Y shifted earlier by 'shift'.
        # The endpoints have measure zero under a continuous uniform rank.
        cuts = sorted({F(0), F(1), shift, *self.left, *((y + shift) % 1 for y in self.right)})
        for a, b in pairwise(cuts):
            u = (a + b) / 2
            v = (u - shift) % 1
            yield b - a, sum(u < p for p in self.left), sum(v < p for p in self.right)

    def ratio_witness(self, r):
        """A joint law attaining the floor, without assuming shared posterior draws."""
        shift = self.gap(r)
        # Move X slightly above each open left edge. Preserve every strict
        # threshold inequality, including when the choice of r is near a tie.
        epsilon = min(
            [UNIT]
            + [(b - a) / (2 * a) for a, b in pairwise(self.t)]
            + [(r * b - a) / (2 * a) for a in self.t for b in self.t if r * b > a]
        )
        for mass, i, j in self._bins(shift):
            x = (1 + epsilon) * self.t[i - 1] if i else self.t[0]
            y = self.t[j] if j < len(self.t) else 2 * self.t[-1]
            yield Pair(mass, x, y)

    def log_witness(self):
        """Approach the infimum with common ranks and finite positive volumes."""
        epsilon = min([UNIT] + [(b - a) / (2 * a) for a, b in pairwise(self.t)])
        for mass, i, j in self._bins(F(0)):
            y = self.t[j] if j < len(self.t) else 2 * self.t[-1]
            x = y if i == j else (1 + epsilon) * self.t[i - 1]
            yield Pair(mass, x, y)

    def check(self, law):
        if any(p.weight <= 0 or p.x <= 0 or p.y <= 0 for p in law) or sum(p.weight for p in law) != 1:
            raise ValueError("Invalid probability or volume")
        for t, a, b in zip(self.t, self.left, self.right, strict=True):
            if sum(p.weight for p in law if p.x > t) != a or sum(p.weight for p in law if p.y > t) != b:
                raise ValueError("Witness failed to match marginal constraints")


def read(path=SOURCE):
    content = path.read_bytes()
    if sha256(content).hexdigest() != DIGEST:
        raise ValueError("Review any change to the archived numerical bounds")
    rows = [
        row for row in csv.DictReader(content.decode("utf-8").splitlines()) if row["slug"] == "mocho-enco"
    ]
    index = {(F(r["threshold_km3"]), r["adverse"]): r for r in rows}
    expected = {(t, run) for t in TARGETS for run in ("True", "False")}
    if set(index) != expected or len(rows) != len(index):
        raise ValueError("Expected two signed calculations per threshold")
    left, right = [], []
    for t in TARGETS:
        runs = [index[t, k] for k in ("False", "True")]
        for row in runs:
            for name in ("p", "q"):
                if not 0 <= F(row[name + "_floor"]) <= F(row[name + "_upper"]) <= 1:
                    raise ValueError("Invalid input bounds")
        # Use the envelope. The construction respects the weaker bounds at
        # each endpoint, even if the two runs are not independent.
        left.append(min(F(row["p_floor"]) for row in runs))
        right.append(max(F(row["q_upper"]) for row in runs))
    return Brackets(TARGETS, tuple(left), tuple(right))


def main():
    model = read()
    with localcontext() as ctx:
        ctx.prec = 55
        for factor in (1, 100, 1_000_000):
            law = tuple(model.ratio_witness(factor))
            model.check(law)
            mass = sum(row.weight for row in law if row.x > factor * row.y)
            if mass != model.gap(factor):
                raise ArithmeticError("Ratio certificate failed")
            print(f"X > {factor:,} Y   {decimal(mass):.15%}  exact finite witness")
        limit = model.integral()
        law = tuple(model.log_witness())
        model.check(law)
        attained = sum(decimal(w) * decimal(x / y).ln().copy_abs() for w, x, y in law)
        if not -Decimal("1e-45") <= attained - limit <= decimal(UNIT) + Decimal("1e-45"):
            raise ArithmeticError("Inconsistent log losses")
        print(f"Mean absolute log difference   infimum {limit:.15f}   witness {attained:.15f}")
        print("These are limits from the four historical Enco brackets alone.")


if __name__ == "__main__":
    main()
