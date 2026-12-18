"""Check the two-slope volume interpretation for the accumulated 1912 fall packages."""
from dataclasses import dataclass
from math import exp, log, sqrt


@dataclass(frozen=True)
class Curve:
    """Intercepts in cm and decay rates per km of square root of area."""
    proximal: float
    k: float
    distal: float
    k1: float

    @property
    def join(self):
        return log(self.proximal / self.distal) / (self.k - self.k1)

    def evaluate(self, split=None):
        """Split at the intersection by default, or audit a rounded break literally."""
        x = self.join if split is None else split
        edge = log(self.distal) / self.k1  # at 1 cm on the distal branch
        if not (self.k > self.k1 > 0 and 0 < x < edge and self.proximal * exp(-self.k * x) > 1):
            raise ValueError("Both branches must exceed 1 cm at a positive break")
        inner = tail(self.proximal, self.k, 0) - tail(self.proximal, self.k, x)
        outer = tail(self.distal, self.k1, x)
        thin = tail(self.distal, self.k1, edge)
        total = inner + outer
        cap = thin + 1.e-5 * edge**2
        return dict(split=x, inner=inner, outer=outer, total=total, thin=thin, fraction=thin / total,
                    area=edge**2, cap=cap, excess=total - cap)


def tail(intercept, rate, x):
    """km³ from x to infinity for thickness intercept * exp(-rate * sqrt(area))."""
    return 2.e-5 * intercept * (1. + rate * x) * exp(-rate * x) / rate**2


# Fierstein & Nathenson (1992), doi:10.1007/BF00278005, p. 165, Table 6, 10–13.
# Curve, printed break (km), half the last place on k1. The k column has 3 decimals.
LAYERS = {
    "A": (Curve(336, .058, 41, .0140), 47, .00005),
    "B": (Curve(137, .053, 25, .016), 46, .0005),
    "CDE": (Curve(820, .100, 34, .021), 41, .0005),
    "FGH": (Curve(820, .130, 37, .0108), 26, .00005),
}


def limit(layer, sign):
    """Continuous lower (−1) or upper (+1) profile from independent rounding intervals."""
    c, _, half = LAYERS[layer]
    return Curve(c.proximal + sign * .5, c.k - sign * .0005,
                 c.distal + sign * .5, c.k1 - sign * half)


def aggregate(sign=0, *, printed=False):
    """Sum over individual footprints. Only total is additive on the entire plane."""
    rows = [limit(name, sign).evaluate(split if printed else None)
            for name, (_, split, _) in LAYERS.items()]
    result = {k: sum(r[k] for r in rows) for k in ("total", "thin", "area", "cap", "excess")}
    result["fraction"] = result["thin"] / result["total"]
    return result


def fixed_area(area):
    """Necessary thin km³ limits if the cumulative 1 cm footprint is given in km².

    Any footprint of that area can hold at most the thickest area from each
    layer. The opposite bound follows by subtracting the base from the cap.
    """
    x = sqrt(area)
    lower = [limit(name, -1) for name in LAYERS]
    if any(x < c.join for c in lower):
        raise ValueError("This check only integrates beyond each lower profile's break")
    least = sum(tail(c.distal, c.k1, x) for c in lower)
    most = aggregate(1)
    return least, min(most["thin"], most["cap"] - area * 1.e-5)


if __name__ == "__main__":
    for name, (curve, split, _) in LAYERS.items():
        print(name, curve.evaluate(split))
    print("Printed breaks", aggregate(printed=True))
    for sign in (-1, 0, 1):
        print("Continuous", sign, aggregate(sign))
    for area in (120000., 218922., 305739.152788):
        print("Necessary range with area", area, fixed_area(area))
