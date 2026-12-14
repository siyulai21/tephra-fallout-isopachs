"""Check the internal length scale of Alfano (2011), Tables A3.1 and A3.2.

This diagnostic estimates the relation between two descriptions of the same
stations. It neither estimates the vent for fitting nor moves a station.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/chaiten-2008/Alfano-thesis-sites.csv"
DIGEST = "b52ba01752f23631f3432de836e2771c1f078b8e57c1e495eb7494cc818dcd52"
AUDIT = ROOT / "data/audits/chaiten-2008"
OUT = AUDIT / "polar"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def locations(sites):
    """Express east + i north in metres. Azimuth is clockwise from grid north."""
    position = np.array([complex(float(r["easting"]), float(r["northing"])) for r in sites])
    direction = np.radians([float(r["azimuth_deg"]) for r in sites])
    length = np.array([float(r["distance_km"]) for r in sites]) * 1000.0
    if (
        not np.isfinite(position).all()
        or not np.isfinite(direction).all()
        or not np.isfinite(length).all()
        or (length <= 0).any()
    ):
        raise ValueError("Expected complete station coordinates and positive distances")
    return position, length * (np.sin(direction) + 1j * np.cos(direction))


def median(z):
    return complex(np.median(z.real), np.median(z.imag))


def transform(position, polar):
    """Take medians of pairwise similarity coefficients, then of residual offsets."""
    i, j = np.triu_indices(len(polar), 1)
    keep = polar[i] != polar[j]
    if not keep.any():
        raise ValueError("At least two distinct position vectors are required")
    scale = median((position[i] - position[j])[keep] / (polar[i] - polar[j])[keep])
    return median(position - scale * polar), scale


def rounding_ranges(position, polar):
    """Necessary bounds on a common scale invariant to translation and rotation.

    Allow independent rounding by half of the last place for azimuth and range
    and up to 0.5 m on each UTM axis, even where a decimal metre is printed.
    This does not cover unknown map errors, input errors or changing vents.
    """
    i, j = np.triu_indices(len(polar), 1)
    d = np.abs(position[i] - position[j])
    r = np.abs(polar[i] - polar[j])
    # Each vector can change length by 50 m, plus the chord from rotation
    # through 0.05 degrees at its printed length (triangle inequality).
    radius = 50.0 + 2.0 * abs(polar) * np.sin(np.deg2rad(0.05) / 2.0)
    error = radius[i] + radius[j]
    lower = np.maximum(d - np.sqrt(2.0), 0.0) / (r + error)
    upper = np.divide(d + np.sqrt(2.0), r - error, out=np.full(len(i), np.inf), where=r > error)
    return i, j, lower, upper


def describe(names, p, q, train):
    origin, scale = transform(p[train], q[train])
    resid = abs(p - origin - scale * q)
    literal = abs(p - median((p - q)[train]) - q)
    return dict(
        rows=int(train.sum()),
        grid_origin_m=[round(origin.real, 3), round(origin.imag, 3)],
        scale=round(abs(scale), 7),
        rotation_ccw_deg=round(float(np.degrees(np.angle(scale))), 5),
        literal_median_m=round(float(np.median(literal[train])), 2),
        adjusted_median_m=round(float(np.median(resid[train])), 2),
        other_table_median_m=(round(float(np.median(resid[~train])), 2) if (~train).any() else None),
        worst=names[int(np.argmax(resid * train))],
    )


def diagnostic(sites, maps):
    names = [r["station"] for r in sites]
    if len(set(names)) != len(sites) or set(names) != maps.keys():
        raise ValueError("Station crosswalk is incomplete or ambiguous")
    p, q = locations(sites)
    index = np.arange(len(p))
    leave = [transform(p[index != k], q[index != k]) for k in index]
    origin, scale = np.array(leave).T
    predicted = origin + scale * q
    error = p - predicted
    map_error = np.abs(p - np.array([maps[s] for s in names]))
    i, j, lo, hi = rounding_ranges(p, q)
    # Deliberately coarse exploratory screen, selected after inspecting
    # the offsets. There is no claim of a statistical size or of uniqueness.
    flagged = np.abs(error) > 150.0
    subset = ~(flagged[i] | flagged[j])
    rows = []
    for k, site in enumerate(names):
        rows.append(
            dict(
                station=site,
                source_table=sites[k]["table"],
                predicted_east_m=f"{predicted[k].real:.2f}",
                predicted_north_m=f"{predicted[k].imag:.2f}",
                delta_east_m=f"{error[k].real:.2f}",
                delta_north_m=f"{error[k].imag:.2f}",
                withheld_error_m=f"{abs(error[k]):.2f}",
                map_to_utm_m=f"{map_error[k]:.2f}",
                scale_without_station=f"{abs(scale[k]):.7f}",
                flag_150m=int(flagged[k]),
            )
        )

    def summary(mask):
        # Unit-scale conflicts and most restrictive pairs. All pairs sharing
        # a station are dependent. Counts are diagnostic, never sample sizes.
        def witness(a):
            return [names[i[a]], names[j[a]]]

        return dict(
            pairs=int(mask.sum()),
            incompatible_unit_scale=int((mask & ((lo > 1.0) | (hi < 1.0))).sum()),
            max_lower=round(float(np.max(lo[mask])), 7),
            max_lower_pair=witness(np.argmax(np.where(mask, lo, -np.inf))),
            min_upper=round(float(np.min(hi[mask])), 7),
            min_upper_pair=witness(np.argmin(np.where(mask, hi, np.inf))),
        )

    tables = np.array([r["table"] for r in sites])
    report = dict(
        source_sha256=DIGEST,
        fits={
            label: describe(names, p, q, train)
            for label, train in (
                ("all", np.ones(len(p), bool)),
                ("southeast", tables == "A3.1"),
                ("north", tables == "A3.2"),
            )
        },
        median_withheld_error_m=round(float(np.median(abs(error))), 2),
        max_unflagged_withheld_m=round(float(np.max(abs(error[~flagged]))), 2),
        max_map_distance_m=round(float(np.max(map_error)), 2),
        flagged=[r["station"] for r in rows if r["flag_150m"]],
        rounding_only=dict(all=summary(np.ones(len(lo), bool)), excluding_flagged=summary(subset)),
    )
    return rows, report


def outputs():
    if sha256(SOURCE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Alfano site edition changed")
    maps = [r for r in read(AUDIT / "figure-sites.csv") if r["id"].startswith("A1-")]
    keyed = {r["link"]: complex(float(r["east_m"]), float(r["north_m"])) for r in maps}
    if len(maps) != 69 or len(keyed) != len(maps):
        raise ValueError("Expected the 69 registered figure marks")
    rows, report = diagnostic(read(SOURCE), keyed)
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return {
        "station-check.csv": stream.getvalue(),
        "diagnostic.json": json.dumps(report, indent=2, allow_nan=False) + "\n",
    }


def run(verify=False):
    for name, text in outputs().items():
        path = OUT / name
        if verify:
            if path.read_bytes() != text.encode():
                raise ValueError(f"Polar diagnostic differs at {path}")
        else:
            OUT.mkdir(exist_ok=True, parents=True)
            path.write_bytes(text.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
