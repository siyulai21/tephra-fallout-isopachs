"""How much can error rankings change when held target depths are uncertain?

Use positive point predictions and targets in a common unit. The sign of
mean absolute log error change is the sign of a rational product minus one.
Every check conditions on the printed predictions and fixed membership.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import prod


def positive(x):
    if type(x) not in (int, F) or x <= 0:
        raise ValueError("Use exact positive depths or factors")
    return F(x)


def fold(x):
    """Exponential of absolute log error, given a prediction-to-target ratio."""
    return max(x, 1 / x)


@dataclass(frozen=True)
class Pair:
    """Earlier and later predictions at one held observation."""

    before: F
    after: F
    target: F

    def __post_init__(self):
        for field in ("before", "after", "target"):
            object.__setattr__(self, field, positive(getattr(self, field)))

    def ratio(self, scale=1):
        y = self.target * positive(scale)
        return fold(self.after / y) / fold(self.before / y)

    def limits(self, lower, upper):
        if lower > upper:
            raise ValueError("Reversed bounds")
        left, right = self.ratio(lower), self.ratio(upper)
        return min(left, right), max(left, right)

    def full(self):
        """Both endpoints occur at finite positive depths."""
        high = fold(self.after / self.before)
        return 1 / high, high


def eligible(rows, indices):
    if not rows:
        raise ValueError("At least one target is required")
    if indices is None:
        return set(range(len(rows)))
    ids = tuple(indices)
    if len(set(ids)) < len(ids) or any(type(i) is not int or not 0 <= i < len(rows) for i in ids):
        raise ValueError("Use distinct target indices in range")
    return set(ids)


def report_extreme(reports, side, indices=None):
    """Reduce compatible depths to one endpoint per report for a *single* comparison.

    Each (before, after, low, high) represents [low, high] intersected with (0, infinity).
    Use 0 and None for open tails. Depths vary independently within the reports.
    The optional indices select reports subject to a further multiplicative calibration.
    Return (pairs, scalable_indices) for factors, switches or separate. A remote tail
    has a constant extremum at every finite scale and must stay out of scalable_indices.
    """
    if side not in ("lower", "upper"):
        raise ValueError("Choose the lower or upper product")
    reports = tuple(reports)
    selected = eligible(reports, indices)
    rows, scalable = [], []
    for i, (before, after, low, high) in enumerate(reports):
        a, b = positive(before), positive(after)
        if type(low) not in (int, F) or low < 0 or (high is not None and positive(high) < low):
            raise ValueError("Invalid depth interval")
        # For b > a the ratio decreases with depth. A common calibration
        # multiplies both endpoints and therefore preserves the choice.
        depth = high if (b > a) == (side == "lower") else low
        if depth is None:
            depth = max(a, b)
        elif not depth:
            depth = min(a, b)
        elif i in selected:
            scalable.append(i)
        rows.append(Pair(a, b, depth))
    return tuple(rows), tuple(scalable)


def separate(rows, factor=None, indices=None):
    """Sharp bounds on the product, allowing each selected target its own scale."""
    ids = eligible(rows, indices)
    if factor is not None:
        factor = positive(factor)
        if factor < 1:
            raise ValueError("Factor must be at least one")
    low = high = F(1)
    for i, row in enumerate(rows):
        if i not in ids:
            a = b = row.ratio()
        elif factor is None:
            a, b = row.full()
        else:
            a, b = row.limits(1 / factor, factor)
        low *= a
        high *= b
    return low, high


def minimum_changes(rows, *, drop=False, indices=None, factor=None):
    """Smallest set permitting product <= 1. Require at least one remaining target."""
    ids = eligible(rows, indices)
    if drop and factor is not None:
        raise ValueError("Drop or rescale")
    if factor is not None:
        factor = positive(factor)
        if factor < 1:
            raise ValueError("Factor must be at least one")
    baseline = prod(r.ratio() for r in rows)
    if baseline <= 1:
        return ()
    gains = []
    for i in sorted(ids):
        row = rows[i]
        best = F(1) if drop else row.full()[0] if factor is None else row.limits(1 / factor, factor)[0]
        gains.append((row.ratio() / best, i))
    changed = []
    for gain, i in sorted(gains, key=lambda v: -v[0]):
        if gain <= 1 or (drop and len(changed) == len(rows) - 1):
            break
        baseline /= gain
        changed.append(i)
        if baseline <= 1:
            return tuple(changed)
    return None


def factors(rows, indices=None, *, mode="common"):
    """Return the product at each positive knot, including scale 1.

    Common scales multiply all selected targets together. For the lower
    envelope at B>=1, use B where the new prediction is larger and 1/B
    elsewhere. For the upper envelope reverse those choices.
    """
    if mode not in ("common", "lower", "upper"):
        raise ValueError("Unknown direction")
    ids = eligible(rows, indices)
    directions = []
    knots = {F(1)}
    for i, row in enumerate(rows):
        if i not in ids or row.after == row.before:
            directions.append(0)
            continue
        direction = 1
        if mode != "common" and (row.after > row.before) != (mode == "lower"):
            direction = -1
        directions.append(direction)
        for p in (row.before, row.after):
            k = (p / row.target) ** direction
            if mode == "common" or k >= 1:
                knots.add(k)
    return tuple(
        (s, prod(r.ratio(s**q) for r, q in zip(rows, directions, strict=True))) for s in sorted(knots)
    )


def switches(rows, indices=None, *, mode="common", steps=40):
    """Isolated ties and intervals of ties, in scale order.

    'bracket' encloses a unique interior root. A 'tie' is exact and
    a 'plateau' is tied throughout, with None for an open end at 0 or
    infinity. For independent factors the domain starts at 1.
    """
    if type(steps) is not int or steps < 0:
        raise ValueError("Use a nonnegative number of bisections")
    points = factors(rows, indices, mode=mode)
    output = []
    for i, (a, fa) in enumerate(points):
        if fa == 1:
            if i and points[i - 1][1] == 1:
                continue
            j = i
            while j + 1 < len(points) and points[j + 1][1] == 1:
                j += 1
            left = None if mode == "common" and i == 0 else a
            right = None if j == len(points) - 1 else points[j][0]
            output.append(("tie" if left == right and left is not None else "plateau", left, right))
        if i == len(points) - 1:
            continue
        b, fb = points[i + 1]
        if (fa - 1) * (fb - 1) >= 0:
            continue
        # On this open segment the product equals fa*(x/a)**power.
        # Its exponent is an even integer in [-2n, 2n].
        direction = 1 if fb > fa else -1
        change = fb / fa
        unit = (b / a) ** (2 * direction)
        exponent = 0
        power = F(1)
        while power != change and exponent < len(rows):
            exponent += 1
            power *= unit
        if power != change:
            raise ArithmeticError("Inconsistent change between knots")
        lo, hi = a, b
        for _ in range(steps):
            mid = (lo + hi) / 2
            value = fa * (mid / a) ** (2 * exponent * direction)
            if value == 1:
                lo = hi = mid
                break
            if (value < 1) == (direction > 0):
                lo = mid
            else:
                hi = mid
        output.append(("tie" if lo == hi else "bracket", lo, hi))
    return tuple(output)


def _frontier(values):
    # Later multiplications preserve the order of gains, including when
    # a deletion hurts a score. Compare only states with the same flags.
    best = F(0)
    for first, second, names in sorted(values, reverse=True):
        if second > best:
            best = second
            yield first, second, names


def shared_change(left, right, budget, *, factor=None, drop=False, limit=100_000):
    """Find a smallest common set of at most budget edits, or return None.

    Inputs map station codes to Pair. Shared depths must agree. For
    replacements the two changes must prefer the same direction whenever
    both depend on the target. Removals must keep both scores defined.
    The exact frontier can grow exponentially. Refuse to truncate it.
    """
    if not left or not right:
        raise ValueError("Two nonempty masks are required")
    labels = sorted(set(left) | set(right))
    if type(budget) is not int or not 0 <= budget <= len(labels):
        raise ValueError("Invalid change budget")
    if type(limit) is not int or limit < 1:
        raise ValueError("Invalid state limit")
    if factor is not None:
        if drop:
            raise ValueError("Drop or rescale")
        factor = positive(factor)
        if factor < 1:
            raise ValueError("Factor must be at least one")
    for name in left.keys() & right.keys():
        row, other = left[name], right[name]
        if row.target != other.target:
            raise ValueError("Inconsistent target at a shared site")
        if not drop and (row.before - row.after) * (other.before - other.after) < 0:
            raise ValueError("Opposing forecast changes at a shared site")

    def gain(row):
        if row is None:
            return F(1)
        if drop:
            return row.ratio()
        best = row.full()[0] if factor is None else row.limits(1 / factor, factor)[0]
        return row.ratio() / best

    threshold = tuple(prod(x.ratio() for x in mask.values()) for mask in (left, right))
    # Bits track whether each sample already has a retained target.
    states = {(0, 0 if drop else 3): [(F(1), F(1), ())]}
    for name in labels:
        a, b = left.get(name), right.get(name)
        present = int(a is not None) + 2 * int(b is not None)
        x, y = gain(a), gain(b)
        options = {}
        for (n, seen), points in states.items():
            options.setdefault((n, seen | present), []).extend(points)
            if n < budget:
                options.setdefault((n + 1, seen), []).extend(
                    (u * x, v * y, chosen + (name,)) for u, v, chosen in points
                )
        states = {key: list(_frontier(values)) for key, values in options.items()}
        if sum(map(len, states.values())) > limit:
            raise OverflowError("Exact comparison exceeds the state limit")
    for n in range(budget + 1):
        for u, v, selected in states.get((n, 3), []):
            if u >= threshold[0] and v >= threshold[1]:
                return selected
    return None


# Digest from the published fixed-mask receipt. A different table needs its own identity.
ARCHIVE_SHA256 = "e879f7ec2d3efeea1fa52bb462612e1fd48565a69d2e7365f83197a3a96517f7"


def _target(row):
    fields = {
        "point": ("measured_cm",),
        "minimum": ("minimum_cm",),
        "maximum": ("upper_cm",),
        "interval": ("lower_cm", "upper_cm"),
    }
    selected = fields.get(row["kind"])
    if not selected:
        raise ValueError("Unknown target kind")
    present = tuple(k for k in ("measured_cm", "minimum_cm", "lower_cm", "upper_cm") if row[k])
    if present != selected:
        raise ValueError("Inconsistent target fields")
    values = tuple(positive(F(row[k])) for k in selected)
    if len(values) == 2 and values[0] >= values[1]:
        raise ValueError("Invalid depth interval")
    return row["kind"], values


def point_masks(path, requested, *, expected_sha256=None):
    """Read a fixed-mask table and require one consistent identity per source row.

    With no expected digest this validates structure only. The command
    line always verifies the complete input against a specified digest.
    """
    import csv
    import hashlib
    import io

    labels = tuple(requested)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Use distinct design and fold pairs")
    result = {key: {} for key in labels}
    seen, by_code, by_id = set(), {}, {}
    body = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(body).hexdigest() != expected_sha256:
        raise ValueError("Paired table SHA-256 mismatch")
    with io.StringIO(body.decode("utf-8"), newline="") as f:
        reader = csv.DictReader(f, strict=True)
        keys = reader.fieldnames or []
        required = {
            "design",
            "fold",
            "row_id",
            "code",
            "kind",
            "measured_cm",
            "minimum_cm",
            "lower_cm",
            "upper_cm",
            "legacy_bed_cm",
            "revised_bed_cm",
            "joint_checks_passed",
        }
        if len(keys) != len(set(keys)) or not required.issubset(keys):
            raise ValueError("Check paired table header")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Check number of columns in paired table")
            name = (row["design"], row["fold"])
            code, key = row["code"], row["row_id"]
            if not key.isascii() or not key.isdecimal() or str(int(key)) != key:
                raise ValueError("Use a canonical numeric source row ID")
            if any(not v or v.strip() != v for v in (*name, code)) or (name, code) in seen:
                raise ValueError("Missing or duplicate station code or test label")
            seen.add((name, code))
            kind, values = _target(row)
            identity = (key, kind, values)
            if by_code.setdefault(code, identity) != identity or by_id.setdefault(key, code) != code:
                raise ValueError("Inconsistent source row, station code or held target")
            if name not in result:
                continue
            if row["joint_checks_passed"] != "True":
                raise ValueError("Unverified held site")
            if kind == "point":
                result[name][code] = Pair(F(row["legacy_bed_cm"]), F(row["revised_bed_cm"]), values[0])
    if not all(result.values()):
        raise ValueError("No measured targets for one or more masks")
    return tuple(result[k] for k in labels)


def describe(rows, factor):
    from decimal import Decimal, localcontext

    def mean(ratio):
        with localcontext() as ctx:
            ctx.prec = 40
            return (Decimal(ratio.numerator).ln() - Decimal(ratio.denominator).ln()) / len(rows)

    initial = separate(rows, 1)[0]
    low, high = separate(rows, factor)
    print("Point targets", len(rows), "   mean absolute log error change", f"{mean(initial):+.8f}")
    print(
        "Target factor",
        factor,
        "   limits",
        f"{mean(low):+.8f}",
        f"{mean(high):+.8f}",
        "   tie or better possible",
        low <= 1,
    )
    for name, kwargs in (
        ("unrestricted replacements", {}),
        ("deletions", {"drop": True}),
        ("bounded replacements", {"factor": factor}),
    ):
        sol = minimum_changes(rows, **kwargs)
        print("Fewest", name, len(sol) if sol is not None else "impossible")
    for mode in ("common", "lower"):
        roots = switches(rows, mode=mode)
        print("Scale ties", mode, roots or "none")


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, help="Existing fixed-mask CSV. Use with two --mask options.")
    parser.add_argument("--sha256", help="Expected SHA-256 of an alternative paired table")
    parser.add_argument("--mask", action="append", nargs=2, metavar=("DESIGN", "FOLD"))
    parser.add_argument("--factor", type=F, default=F(2), help="Maximum multiplier or divisor, default 2")
    parser.add_argument("--budget", type=int, help="Also test a shared budget of bounded replacements")
    args = parser.parse_args()
    if args.factor < 1:
        parser.error("--factor must be at least one")
    if args.pairs:
        if len(args.mask or []) != 2:
            parser.error("Name exactly two masks")
        labels = list(map(tuple, args.mask))
        digest = args.sha256 if args.sha256 is not None else ARCHIVE_SHA256
        left, right = point_masks(args.pairs, labels, expected_sha256=digest)
        shared = sorted(left.keys() & right.keys())
        if not shared:
            parser.error("No shared measured sites")
        if any(left[k].target != right[k].target for k in shared):
            parser.error("Shared codes with different depths")
        print("Two fixed masks. Only measured targets. Positive changes favour the earlier forecast.")
        for label, mask in zip(labels, (left, right), strict=True):
            print(*label, "all")
            describe(list(mask.values()), args.factor)
            print(*label, "shared")
            describe([mask[k] for k in shared], args.factor)
        if args.budget is not None:
            sol = shared_change(left, right, args.budget, factor=args.factor)
            print("Both full masks within budget", sol is not None)
            if sol is not None:
                print("One feasible set", *sol)
        return
    if args.mask or args.budget is not None or args.sha256 is not None:
        parser.error("--mask, --sha256 and --budget require --pairs")
    rows = [Pair(4, 2, 4), Pair(2, 4, 2)]
    print("Artificial example. Only the targets can move.")
    print("Product at the original targets", separate(rows, 1)[0])
    print("Independent product limits", *separate(rows, args.factor))
    print("Smallest product at any common scale", min(v for _, v in factors(rows)))
    describe(rows, args.factor)
    left = {"x": Pair(8, 1, 8), "y": Pair(8, 4, 8)}
    right = {"x": left["y"], "y": left["x"]}
    sol = shared_change(left, right, 2)
    print("Second example. Fewest unrestricted edits for both masks", len(sol))


if __name__ == "__main__":
    main()
