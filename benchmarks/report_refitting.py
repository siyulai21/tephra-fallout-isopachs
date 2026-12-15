"""Sharp discrepancies after refitting binary forecasts on other reports.

Synthetic finite populations. Bit i represents site i+1. A table is indexed by
the integer with these bits. No model code, files or third-party dependencies.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb


@dataclass(frozen=True)
class ErrorLine:
    """All attainable error laws given the baseline's proper raw marginals."""

    base: tuple[F, ...]
    slope: tuple[int, ...]
    low: F
    high: F

    def at(self, shift):
        """A single shift must be common to all statistics of this survey."""
        shift = exact(shift)
        if not self.low <= shift <= self.high:
            raise ValueError("Infeasible shift")
        return tuple(p + shift * s for p, s in zip(self.base, self.slope, strict=True))

    def event(self, codes):
        """Return (baseline probability, integer slope) for a set of error words."""
        indices = set()
        for x in codes:
            if type(x) is not int or not 0 <= x < len(self.base):
                raise ValueError("Invalid error word")
            indices.add(x)
        return sum((self.base[i] for i in indices), F()), sum(self.slope[i] for i in indices)

    def tail(self, k):
        n = len(self.base).bit_length() - 1
        if type(k) is not int or not 1 <= k <= n:
            raise ValueError("Invalid threshold")
        return self.event(i for i in range(len(self.base)) if i.bit_count() >= k)

    def fixed_projections(self):
        """Are all proper error marginals identical throughout the feasible line?"""
        return self.low == self.high or all(x == self.slope[0] * sign(i) for i, x in enumerate(self.slope))


def exact(v):
    if type(v) not in (F, int):
        raise TypeError("Use fractions or integers")
    return F(v)


def sign(i):
    return (-1) ** i.bit_count()


def profile(raw, forecasts):
    """Push a feasible raw probability table and the alternating direction through forecasts.

    forecasts[x] is the word of binary predictions when the raw reports spell
    x. Provide one deterministic rule shared by the laws under comparison.
    Each site's output must be invariant to toggling its own report.
    """
    if not isinstance(raw, Sequence) or not isinstance(forecasts, Sequence):
        raise TypeError("Use ordered sequences for raw and forecasts")
    p = tuple(map(exact, raw))
    forecasts = tuple(forecasts)
    m = len(p)
    if m < 2 or m & (m - 1) or min(p) < 0 or sum(p) != 1:
        raise ValueError("Expected normalized nonnegative masses for a binary cube")
    if len(forecasts) != m or any(type(f) is not int or not 0 <= f < m for f in forecasts):
        raise ValueError("Expected one binary forecast word per raw word")
    positions = [1 << j for j in range(m.bit_length() - 1)]
    base = [F()] * m
    shift = [0] * m
    low = -min(v for x, v in enumerate(p) if sign(x) == 1)
    high = min(v for x, v in enumerate(p) if sign(x) == -1)
    for x, f in enumerate(forecasts):
        if any((forecasts[x ^ bit] ^ f) & bit for bit in positions):
            raise ValueError("A forecast uses the site's own report")
        base[x ^ f] += p[x]
        shift[x ^ f] += sign(x)
    return ErrorLine(tuple(base), tuple(shift), low, high)


def majority(training):
    """List forecasts for all raw words, with ties and empty training sets below threshold."""
    if not isinstance(training, Sequence):
        raise TypeError("Use an ordered sequence of training masks")
    training = tuple(training)
    n = len(training)
    if n < 1 or any(
        type(mask) is not int or not 0 <= mask < (1 << n) or mask & (1 << i)
        for i, mask in enumerate(training)
    ):
        raise ValueError("Each site's training mask must exclude the site")
    return tuple(
        sum(1 << i for i, mask in enumerate(training) if 2 * (x & mask).bit_count() > mask.bit_count())
        for x in range(1 << n)
    )


def cases():
    """Eight predictions with varying reuse of other sites as training records."""
    pairs = tuple((240 if i < 4 else 15) | (1 << (i ^ 1)) for i in range(8))
    return {
        "fixed": (0,) * 8,
        "eighth": (128,) * 7 + (0,),
        "halves": (240,) * 4 + (15,) * 4,
        "paired": pairs,
        "same counts": (2, 1, 128, 5, 32, 16, 48, 1),
        "leave-one-out": tuple(255 ^ (1 << i) for i in range(8)),
    }


def reference(direction=0):
    """Midpoint (0) or either of two distinct positive mixtures (-1 and 1)."""
    if type(direction) is not int or direction not in (-1, 0, 1):
        raise ValueError("Use direction -1, 0 or 1")
    weights = [F(10 - i, 54) + direction * (-1) ** i * F(comb(8, i), 1024) for i in range(9)]
    # Conditional on the rate, raw reports are independent. Errors need not be.
    mass = [
        sum(w * (i + 1) ** j * (9 - i) ** (8 - j) for i, w in enumerate(weights)) / 10**8 for j in range(9)
    ]
    return tuple(mass[x.bit_count()] for x in range(256))


def main():
    print("Slopes for exact first seven wrong, all eight wrong, any seven or more wrong")
    print("Last column records whether every proper error marginal is fixed.")
    raw = reference()
    for name, masks in cases().items():
        result = profile(raw, majority(masks))
        print(name, result.slope[127], result.slope[255], result.tail(7)[1], result.fixed_projections())
        if name == "same counts":
            slopes = []
            for cost in (2, 3, 4):
                losses = [cost * (e & 15).bit_count() + (e >> 4).bit_count() for e in range(256)]
                _, slope = result.event(e for e, loss in enumerate(losses) if loss >= 11)
                slopes.append(slope)
            print("  regional slopes at loss 11 or higher for costs 2, 3, 4", *slopes)
        if name == "paired":
            a, b = result.event([127])
            p, q = result.tail(7)
            for delta in (result.low, result.high):
                print("  paired joint endpoint", delta, a + b * delta, p + q * delta)
    print(
        "Compare the two positive mixtures by multiplying each slope by", reference(1)[0] - reference(-1)[0]
    )


if __name__ == "__main__":
    main()
