"""Compare matching observations, spatial folds and level sets in native wrapped packets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, SHAPES, SOURCE_FRACTIONS
from src.empirical_isopach.models.wrapped_angular.report import digest, verified_release
from src.empirical_isopach.visualization.deposit_field import read_grid
from .flank import CASE, HERE, RELEASED


def radial_intervals(field, level):
    """Squared radial coordinates of every above-threshold piece of each grid cell."""
    u, v = field.log10_cm[:-1], field.log10_cm[1:]
    t = np.log10(level)
    lo, hi = field.radii[:-1, None], field.radii[1:, None]
    cross = (u >= t) != (v >= t)
    q = np.divide(t - u, v - u, where=cross, out=np.zeros_like(u))
    cut = lo + q * (hi - lo)
    # Empty intervals have identical endpoints, including both-below cells.
    left = np.where(u >= t, lo, np.where(v >= t, cut, hi))
    right = np.where(v >= t, hi, np.where(u >= t, cut, hi))
    return left**2, right**2


def level_sets(first, second, levels, latitude):
    f, g = [read_grid(p / "median-grid.npz") for p in (first, second)]
    np.testing.assert_allclose(f.radii, g.radii, rtol=1.0e-12)
    if f.axis != g.axis or f.log10_cm.shape != g.log10_cm.shape:
        raise ValueError("Median grids require the same equal-area Earth and bearing grid")
    bearings = np.arange(0, 360, 45)
    indices = np.rint(bearings * len(f.angles) / 360).astype(int)
    np.testing.assert_allclose(np.rad2deg(f.angles[indices]), bearings)
    earth = EarthDomain.wgs84(latitude)
    for level in levels:
        a, b = radial_intervals(f, level)
        c, d = radial_intervals(g, level)
        factor = np.pi / f.log10_cm.shape[1]
        area1 = factor * (b - a).sum()
        area2 = factor * (d - c).sum()
        both = factor * np.maximum(0.0, np.minimum(b, d) - np.maximum(a, c)).sum()
        if area1 + area2 == 0:
            continue
        np.testing.assert_allclose([area1, area2], [f.area(level), g.area(level)], rtol=1e-12)
        reaches = {}
        for field, name in ((f, "released"), (g, "two_reach")):
            distances = earth.arc_km(field.outer_crossings(level)[indices])
            for bearing, km in zip(bearings, distances, strict=True):
                reaches[f"{name}_{bearing:03d}_km"] = km
        yield dict(
            level_cm=level,
            released_area_km2=area1,
            two_reach_area_km2=area2,
            intersection_km2=both,
            area_iou=both / (area1 + area2 - both),
            **reaches,
        )


def campanian_components(folder, transport):
    """Marginalize the regional posterior over archive, core and dilution states."""
    fractions = (0.0,) if transport == RELEASED else SOURCE_FRACTIONS
    mass = np.zeros((len(fractions), len(SHAPES)))
    with np.load(folder / "posterior.npz", allow_pickle=False) as packet:
        parent = Continuation(RELEASED, float(packet["inner_radius_km"]), tuple(packet["upwind_variance"]))
        block = len(parent.log_shape_prior)
        weights = packet["weights"]
        for i in range(len(packet["designs"])):
            shapes = packet[f"shape_{i}"]
            np.add.at(mass, (shapes // block, shapes % len(SHAPES)), weights[packet[f"index_{i}"]])
    np.testing.assert_allclose(mass.sum(), 1.0)
    for i, j in zip(*np.nonzero(mass), strict=True):
        reach, eccentricity, bearing = SHAPES[j]
        yield dict(
            transport=transport,
            compact_source_fraction=fractions[i],
            reach_km=reach,
            eccentricity=eccentricity,
            bearing_deg=np.rad2deg(bearing) if eccentricity else np.nan,
            posterior_probability=mass[i, j],
        )


def compare(packets, output):
    summaries, events, contours, volumes, identities, components = [], [], [], [], {}, []
    for record in sorted(datasets(), key=lambda r: r["slug"]):
        slug = record["slug"]
        folders = [
            Path("eruptions", slug, "results/wrapped-angular-covariance"),
            packets / f"two-reach-{slug}",
        ]
        fits, maps, folds, tests, receipts = [], [], [], [], []
        for label, folder in zip((RELEASED, "two-reach"), folders, strict=True):
            ident = json.loads((folder / "artifacts.json").read_text())["identity"]
            if ident["continuation"] != label or not verified_release(folder, ident):
                raise ValueError(f"Invalid native packet for {slug} {label}")
            if ident["input_sha256"] != digest(record["path"]):
                raise ValueError(f"Audit checksum differs for {slug}")
            fits.append(json.loads((folder / "report.json").read_text()))
            maps.append(json.loads((folder / "deposit.json").read_text()))
            parts = json.loads((folder / "partitions.json").read_text())
            folds.append({k: (p["train"], p["test"]) for k, p in parts.items()})
            tests.append(pd.read_csv(folder / "heldout.csv.gz"))
            receipts.append(
                dict(
                    input_sha256=ident["input_sha256"],
                    engine_sha256=ident["engine_sha256"],
                    manifest_sha256=digest(folder / "artifacts.json"),
                    posterior_sha256=digest(folder / "posterior.npz"),
                    holdout_sha256=digest(folder / "heldout.csv.gz"),
                )
            )
            rank = pd.read_csv(folder / "volume-methods/volume-methods.csv").query("principal")
            volumes.append(rank.assign(eruption=slug, transport=label))
            if slug == CASE:
                components.extend(campanian_components(folder, label))
        if folds[0] != folds[1]:
            raise ValueError(f"Regional folds differ in {slug}")
        identities[slug] = dict(zip((RELEASED, "two-reach"), receipts, strict=True))
        keys = ["design", "fold", "row_id", "kind", "source_neighborhood"]
        left, right = (d.set_index(keys).sort_index() for d in tests)
        pd.testing.assert_index_equal(left.index, right.index)
        columns = ["log_score", "cdf", "primary_median_cm", "bed_median_cm"]
        pair = pd.concat(
            [
                left[columns].add_suffix("_released"),
                right[columns].add_suffix("_two_reach"),
            ],
            axis=1,
        ).reset_index()
        events.append(pair.assign(eruption=slug))
        for design in ("geographic", "quadrants", "distal"):
            stats = [f["validation"][design] for f in fits]
            summary = dict(
                eruption=slug,
                design=design,
                sites=int((pair.design == design).sum()),
                input_sha256=receipts[0]["input_sha256"],
            )
            for parent, key in (
                ("nll", "negative_log_score"),
                ("coverage95", "coverage95_exact"),
                ("coverage50", "coverage50_exact"),
                ("all_folds_passed", "all_folds_passed"),
            ):
                for transport, item in zip(("released", "two_reach"), stats, strict=True):
                    summary[f"{parent}_{transport}"] = item[key]
            for transport, fit, mp in zip(("released", "two_reach"), fits, maps, strict=True):
                summary[f"draw_checks_{transport}"] = fit["draw_checks_passed"]
                summary[f"map_checks_{transport}"] = (
                    mp["integration_passed"] and mp["thickness_band"]["passed"]
                )
            summaries.append(summary)
        levels = np.intersect1d(maps[0]["levels_cm"], maps[1]["levels_cm"])
        levels = levels[levels <= min(mp["inner_contour"]["level_cm"] for mp in maps)]
        contours.extend(
            dict(eruption=slug, **r) for r in level_sets(*folders, levels, fits[0]["vent_lonlat"][1])
        )
    output.mkdir(exist_ok=True, parents=True)
    pd.concat(events, ignore_index=True).to_csv(
        output / "paired-heldout.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    scores = pd.DataFrame(summaries)
    scores.to_csv(output / "survey-validation.csv", index=False)
    pd.DataFrame(contours).to_csv(output / "survey-contours.csv", index=False)
    pd.DataFrame(components).to_csv(output / "campanian-transport-components.csv", index=False)
    pd.concat(volumes, ignore_index=True).to_csv(output / "survey-volumes.csv", index=False)
    (output / "survey-receipts.json").write_text(json.dumps(identities, indent=2) + "\n")
    # Descriptive resampling across eruptions retains all four dependent folds
    # in each case. The twelve other deposits serve as the transfer check.
    rng = np.random.default_rng(39850)
    for design, rows in scores[scores.eruption != CASE].groupby("design"):
        delta = (rows.nll_two_reach - rows.nll_released).to_numpy()
        draws = rng.choice(delta, size=(20000, len(delta))).mean(axis=1)
        print(
            design,
            "mean score change",
            delta.mean(),
            "eruption bootstrap",
            np.quantile(draws, [0.025, 0.975]),
        )


def compare_evidence(folders, output):
    """Score conditional selection and model averaging using only outer-training evidence."""
    ledgers = []
    for record in datasets():
        slug = record["slug"]
        ledger = pd.read_csv(folders / f"regional-evidence-{slug}" / "evidence.csv")
        if set(ledger.eruption) != {slug} or set(ledger.input_sha256) != {digest(record["path"])}:
            raise ValueError(f"Evidence and registered observations differ for {slug}")
        ledgers.append(ledger)
    evidence = pd.concat(ledgers, ignore_index=True).sort_values(["eruption", "design", "fold"])
    evidence.to_csv(output / "transport-evidence.csv", index=False)
    keys = ["eruption", "design", "fold"]
    events = pd.read_csv(output / "paired-heldout.csv.gz")
    joined = events.merge(
        evidence[keys + ["two_reach_probability"]],
        on=keys,
        how="left",
        validate="many_to_one",
    )
    p = joined.two_reach_probability.to_numpy()
    if not np.all(np.isfinite(p) & (0 < p) & (p < 1)):
        raise ValueError("Missing or degenerate training evidence")
    joined["mixture_log_score"] = np.logaddexp(
        np.log1p(-p) + joined.log_score_released, np.log(p) + joined.log_score_two_reach
    )
    joined["mixture_cdf"] = (1 - p) * joined.cdf_released + p * joined.cdf_two_reach
    joined["selected_log_score"] = np.where(p > 0.5, joined.log_score_two_reach, joined.log_score_released)
    joined["selected_cdf"] = np.where(p > 0.5, joined.cdf_two_reach, joined.cdf_released)
    summaries = []
    for (slug, design, fold), rows in joined.groupby(keys):
        points = rows.kind.eq("point")
        for method in ("selected", "mixture"):
            cdf = rows.loc[points, f"{method}_cdf"]
            summaries.append(
                dict(
                    eruption=slug,
                    design=design,
                    fold=fold,
                    method=method,
                    sites=len(rows),
                    two_reach_probability=rows.two_reach_probability.iloc[0],
                    negative_log_score=-rows[f"{method}_log_score"].mean(),
                    coverage95=cdf.between(0.025, 0.975).mean(),
                    coverage50=cdf.between(0.25, 0.75).mean(),
                )
            )
    pd.DataFrame(summaries).to_csv(output / "structural-validation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument(
        "--evidence",
        type=Path,
        help="Directory containing regional-evidence-<slug> results",
    )
    args = parser.parse_args()
    compare(args.packets, args.output)
    if args.evidence:
        compare_evidence(args.evidence, args.output)
