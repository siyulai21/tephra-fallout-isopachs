"""Measure An-ei's northern and southern turning angles through the vent meridian."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from benchmarks.wrapped_angular.crosswind import STUDY
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.visualization.deposit_field import PolarField

LEVELS = (2, 4, 8, 16, 32, 128)
OFFSETS = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])


def median(deposit, xy):
    return deposit.quantiles(np.asarray(xy), (0.5,))[0]


def crossing(deposit, level, origin, direction, bracket):
    origin, direction = np.asarray(origin), np.asarray(direction)

    def residual(t):
        return median(deposit, [origin + t * direction])[0] - np.log(level)

    return brentq(residual, *bracket, xtol=1.0e-5)


def measurements(deposit, mode):
    rows, sides = [], []
    # Use the connected component containing the source and its nearest outer
    # boundary on each ray. Bracket every root before sub-kilometre refinement.
    radial = np.r_[0.0, np.geomspace(0.1, 1250.0, 135)]

    def first(level, origin, direction):
        xy = np.array(origin) + radial[:, None] * np.array(direction)
        z = median(deposit, xy) - np.log(level)
        hits = np.flatnonzero((z[:-1] >= 0) & (z[1:] < 0))
        if not len(hits) or z[0] < 0:
            raise ValueError(f"No source-connected crossing at {origin} toward {direction} at {level} cm")
        k = hits[0]
        return crossing(deposit, level, origin, direction, radial[k : k + 2])

    for level in LEVELS:
        west = first(level, (0.0, 0.0), (-1.0, 0.0))
        east = first(level, (0.0, 0.0), (1.0, 0.0))
        x = west * OFFSETS
        for side, sign in (("north", 1.0), ("south", -1.0)):
            y = np.array([sign * first(level, (east_km, 0.0), (0.0, sign)) for east_km in x])
            angles = np.rad2deg(np.arctan2(np.diff(y), np.diff(x)))
            # A convex shoulder turns clockwise (north) or anticlockwise (south)
            # going east. Record turn in the other sense, irrespective of size.
            reversal = np.maximum(sign * np.diff(angles), 0.0).sum()
            rows.append(
                dict(
                    mode=mode,
                    level_cm=level,
                    side=side,
                    west_km=west,
                    east_km=east,
                    reverse_turn_deg=reversal,
                    **{f"angle_{i + 1}_deg": v for i, v in enumerate(angles)},
                )
            )
            sides.extend(
                dict(mode=mode, level_cm=level, side=side, fraction=f, east_km=a, north_km=b)
                for f, a, b in zip(OFFSETS, x, y, strict=True)
            )
    return rows, sides


def omit_western_section(path):
    """Refit both continuations with the only station west of the vent meridian withheld."""
    data, meta = audited_data(path)
    stations = pd.read_csv(path).iloc[data.row_ids - 2]
    omitted = stations.EvidenceID.to_numpy() == "P2-L26"
    if omitted.sum() != 1 or not np.array_equal(omitted, data.xy[:, 0] < 0):
        raise ValueError("The signed An-ei survey's western station set has changed")
    train, test = data.subset(~omitted), data.subset(omitted)
    source = source_for(meta, data)
    results = []
    for mode in ("upwind-continuation", "crosswind-polar"):
        field, _, forecast, diagnostics = fit(
            train, meta["vent_lonlat"][1], source, target=test, continuation=mode
        )
        records, _ = measurements(field, mode)
        results.append(pd.DataFrame(records).assign(
            input_sha256=meta["input_sha256"], heldout_id="P2-L26", row_id=int(test.row_ids[0]),
            training_sites=len(train.xy), heldout_cm=float(np.exp(test.log_value[0])),
            primary_median_cm=forecast["primary_median_cm"][0], bed_median_cm=forecast["bed_median_cm"][0],
            cdf=forecast["cdf"][0], log_score=forecast["log_score"][0],
            fit_passed=numerical_checks(diagnostics)["passed"],
        ))
    return pd.concat(results, ignore_index=True)


def plate(deposits, data, levels, output):
    fig, axes = plt.subplots(2, len(deposits), figsize=(4.1 * len(deposits), 7.6), layout="constrained")
    for column, (label, dep) in enumerate(deposits.items()):
        angles = np.arange(180) * np.pi / 90.0
        radii = np.unique(np.r_[np.linspace(0.0, 7.0, 65), np.linspace(7.0, 54.0, 130)])
        xy = (radii[:, None, None] * np.column_stack((np.sin(angles), np.cos(angles)))).reshape(-1, 2)
        z = median(dep, xy).reshape(len(radii), len(angles)) / np.log(10.0)
        field = PolarField(radii, z, 1.0)
        for row, (width, values) in enumerate(zip((5.0, 35.0), levels, strict=True)):
            ax = axes[row, column]
            ticks = np.linspace(-width, width, 301)
            xx, yy = np.meshgrid(ticks, ticks)
            ax.axvline(0.0, color="#bebdbc", lw=0.65, ls=":")
            cc = ax.contour(
                xx,
                yy,
                field.at_xy(xx, yy),
                levels=np.log10(values),
                colors="#075c68",
                linewidths=1.25,
                linestyles="solid",
            )
            ax.clabel(cc, fmt=lambda v: f"{10**v:g}", fontsize=7)
            ax.scatter(*data.xy.T, s=7, color="#252a2b")
            ax.scatter(0.0, 0.0, s=68, marker="*", color="#e7ae3c", edgecolors="#272a29", zorder=4)
            ax.set(xlim=(-width, width), ylim=(-width, width), aspect="equal", xlabel="East (km)")
            if column == 0:
                ax.set_ylabel("North (km)")
            if row == 0:
                ax.set_title(label)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--released", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, default=STUDY)
    p.add_argument("--omit-western-section", action="store_true",
                   help="Also refit each compared continuation without the P2-L26 section.")
    args = p.parse_args()
    data, meta = audited_data(resolve_dataset("sakurajima-anei"))
    deposits = {
        label: read(path, meta)
        for label, path in (
            ("Previous release", args.released),
            ("Earlier mixedgap fit", args.reference),
            ("All-bearing continuation", args.candidate),
        )
    }
    args.output.mkdir(exist_ok=True, parents=True)
    rows, sides = [], []
    for label, dep in deposits.items():
        observations, segments = measurements(dep, label)
        rows.extend(observations)
        sides.extend(segments)
    pd.DataFrame(rows).to_csv(args.output / "anei-turns.csv", index=False)
    pd.DataFrame(sides).to_csv(args.output / "anei-crossings.csv", index=False)
    if args.omit_western_section:
        check = omit_western_section(resolve_dataset("sakurajima-anei"))
        check.to_csv(args.output / "anei-western-omission.csv", index=False)
    plate(
        deposits,
        data,
        ([32, 64, 96, 128, 160, 256], [0.5, 1, 2, 4, 8, 16, 32, 64, 128]),
        args.output / "anei-contours.png",
    )


if __name__ == "__main__":
    main()
