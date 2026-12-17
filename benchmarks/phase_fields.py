"""Bound the volume of the sum in a synthetic phase-resolved survey."""

import argparse
import csv
from itertools import combinations
import io
from math import pi, sin
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parents[1] / "comparisons" / "phase-fields"
R = 6371.007180918  # km
SCALES = np.array([5., 25.])
TRUTH = np.array([[80., 2.], [20., 8.]])  # phase by scale, cm
PARTS = {"A": (1, 0), "B": (0, 1), "AB": (1, 1)}
SEPARATED = (("A", 5), ("B", 10), ("AB", 50))
DESIGNS = {
    "separated": SEPARATED,
    "paired": (("A", 5), ("B", 5), ("AB", 50)),
    "bridge": SEPARATED + (("A", 15),),
    "distal": SEPARATED + (("AB", 80),),
}
# Volume per cm of amplitude on a sphere. Integrate out to the antipode.
WEIGHTS = 2e-5 * pi * SCALES**2 * (1 + np.exp(-pi * R / SCALES)) / (1 + (SCALES / R)**2)
TARGET = WEIGHTS @ TRUTH.sum(axis=0)


def profile(r):
    return np.exp(-r / SCALES)


def system(design, method, tolerance):
    """Return objective (km³ per cm), design, lower and upper reports (cm)."""
    if method not in ("phases", "bounds", "as_total") and (
            design != "bridge" or method not in ("hidden", "mislabel")):
        raise ValueError("Unregistered observation rule")
    reports = [(k, r, PARTS[k] @ TRUTH @ profile(r)) for k, r in DESIGNS[design]]
    combined = method in ("bounds", "as_total")
    if combined and design == "paired":
        # One observation at the section. Addition also sums the interval widths.
        a, b, total = reports
        reports = [("AB", 5, a[2] + b[2]), total]
    rows, lower, upper = [], [], []
    for key, r, y in reports:
        lo, hi = y * (1 - tolerance), y * (1 + tolerance)
        if method == "bounds" and key != "AB":
            hi = np.inf
        if method == "mislabel" and r == 15:
            key = "B"
        row = profile(r) if combined else np.kron(PARTS[key], profile(r))
        rows.append(row)
        lower.append(lo)
        upper.append(hi)
    matrix = np.stack(rows)
    objective = np.tile(WEIGHTS, 1 if combined else 2)
    if method == "hidden":
        # All radii >= 5. A compact contribution inside 4 km has zero response.
        # Scale the extra unknown in km³, so it enters the total with weight 1.
        matrix = np.column_stack((matrix, np.zeros(len(rows))))
        objective = np.append(objective, 1.)
    return objective, matrix, np.array(lower), np.array(upper)


def intersections(a, b):
    """Enumerate vertices of Ax <= b independently of the linear optimizer."""
    n = a.shape[1]
    for idx in combinations(range(len(b)), n):
        rows = list(idx)
        if np.linalg.matrix_rank(a[rows]) != n:
            continue
        x = np.linalg.solve(a[rows], b[rows])
        if np.max(a @ x - b) <= 1e-8:
            yield x


def limits(objective, matrix, lo, hi):
    finite = np.isfinite(hi)
    a = np.vstack((-matrix, matrix[finite], -np.eye(len(objective))))
    b = np.concatenate((-lo, hi[finite], np.zeros(len(objective))))
    vertices = list(intersections(a, b))
    # Nonnegative matrix, positive weights. An upward ray exists precisely
    # when some unknown enters no finite upper report.
    free = np.any(~np.any(matrix[finite] > 0, axis=0))
    solutions = []
    for sign in (1, -1):
        result = linprog(objective * sign, A_ub=a, b_ub=b, method="highs-ds")
        expected = 2 if not vertices else 3 if sign == -1 and free else 0
        if result.status != expected:
            raise ValueError(f"Optimizer disagrees with vertex or ray check: {result.message}")
        if result.status == 2:
            return None, None
        if result.status == 3:
            return solutions[0], None
        if (np.max(a @ result.x - b) > 1e-7
                or abs(result.fun - min(sign * (objective @ x) for x in vertices)) > 1e-8):
            raise ValueError("Check constraints and volume extrema")
        solutions.append(result.x)
    return tuple(solutions)


def verify_area():
    for scale, weight in zip(SCALES, WEIGHTS):
        def integrand(r):
            return 2e-5 * pi * R * sin(r / R) * np.exp(-r / scale)

        value, error = quad(integrand, 0, pi * R, points=[scale, 10 * scale, 50 * scale],
                            epsabs=1e-13, epsrel=1e-12)
        if abs(value - weight) + error > 1e-12:
            raise ValueError("Spherical area mismatch")


def width_percent(vmin, vmax):
    """Report the span without a signed zero for coincident LP extrema."""
    width = vmax - vmin
    # Independent solves can reverse a tie by a few ulps. Reject a larger
    # reversal well inside the separate 1e-8 km³ vertex check.
    if not np.isfinite(width) or width < -1e-12:
        raise ValueError("Invalid finite volume interval")
    return f"{100 * max(0., width) / TARGET:.4f}"


def results():
    verify_area()
    for design in DESIGNS:
        methods = ["phases", "bounds", "as_total"]
        if design == "bridge":
            methods += ["mislabel", "hidden"]
        for method in methods:
            for tol in (0., .1):
                args = system(design, method, tol)
                weights = args[0]
                low, high = limits(*args)
                vmin = weights @ low if low is not None else np.nan
                vmax = weights @ high if high is not None else np.inf
                feasible = low is not None
                covers = feasible and vmin - 1e-8 <= TARGET <= vmax + 1e-8
                unique = feasible and vmax - vmin <= 1e-7 * TARGET
                status = ("infeasible" if not feasible else "unbounded" if high is None
                          else "unique" if unique else "range")
                yield dict(design=design, method=method, tolerance_pct=int(100 * tol),
                           status=status, covers=int(covers),
                           low_km3=f"{vmin:.9f}" if feasible else "",
                           high_km3=f"{vmax:.9f}" if high is not None else "",
                           width_pct=width_percent(vmin, vmax) if high is not None else "")


def table():
    rows = list(results())
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def draw(path):
    """Same three readings, both extreme solutions and an extra phase reading."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    ink, blue, orange = "#15354c", "#106a78", "#ad4d17"
    radii = np.linspace(0, 52, 401)
    weights, matrix, reports, upper = system("separated", "phases", 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=.083, bottom=.20, top=.72, right=.975, wspace=.20)
    fig.text(.045, .91, "Two deposits fit exactly the same three readings",
             fontsize=19, weight="bold", color=ink)
    fig.text(.045, .84, "Synthetic phases A and B  •  The solid dots are measurements. "
             "The open square tests an additional bed.", fontsize=11, color=ink)
    for ax, coef, title in zip(axes, limits(weights, matrix, reports, upper),
                               ("Smallest volume", "Largest volume")):
        phases = coef.reshape(2, 2) @ profile(radii[:, None]).T
        values = [*phases, phases.sum(axis=0)]
        for curve, name, color, radius, depth, style in zip(
                values, ("A", "B", "A + B"), (blue, orange, ink),
                (5, 10, 50), reports, ("--", "-.", "-")):
            ax.plot(radii, curve, color=color, ls=style, lw=2)
            ax.plot(radius, depth, "o", color=color, mec="white", ms=9)
            offset = {"A": (-17, -7 if ax is axes[0] else -17),
                      "B": (-16, -12), "A + B": (-30, 9)}[name]
            ax.annotate(name, (radius, depth), xytext=offset, textcoords="offset points",
                        color=color, weight="bold")
        test = TRUTH[0] @ profile(15)
        ax.plot(15, test, "s", mec=blue, mfc="white", mew=1.7, ms=7, zorder=6)
        ax.set(yscale="log", ylim=(.02, 210), xlim=(0, 53), xlabel="Distance from vent (km)")
        ax.set_yticks([.03, .1, .3, 1, 3, 10, 30, 100])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.grid(axis="y", color="#dbe4eb", lw=.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{title}   {weights @ coef:.3f} km³", color=ink, weight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Thickness (cm, log scale)")
    fig.text(.5, .052, "At 15 km these solutions predict different A thicknesses. "
             "Measuring A there at 5.08 cm rules out both extremes.", ha="center", fontsize=10, color=ink)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write to a new directory instead of verifying")
    args = parser.parse_args()
    data = table()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "ranges.csv").write_bytes(data)
        draw(args.output / "extremes.png")
    elif (HERE / "ranges.csv").read_bytes() != data:
        raise ValueError("Reconcile the synthetic phase comparison")
    print(f"Generator volume {TARGET:.9f} km³, {len(data.splitlines()) - 1} cases checked.")


if __name__ == "__main__":
    main()
