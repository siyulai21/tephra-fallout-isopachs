"""Audit repeated survey positions and the influence of related eruption records."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.spatial import cKDTree

from .calibration_blocks import load
from .calibration_runs import STUDY

GEOD = Geod(ellps="WGS84")


def series(slug):
    """Make the two repeatedly sampled named series explicit, keeping other entries separate."""
    if slug.startswith(("mocho-", "sakurajima-")):
        return slug.split("-")[0]
    return slug


def components(slugs, lists):
    """Return each connected component's first label in sort order."""
    links = {slug: {slug} for slug in slugs}
    for group in lists:
        for slug in group:
            links[slug].update(group)
    labels = {}
    for slug in sorted(slugs):
        if slug in labels:
            continue
        pending = [slug]
        while pending:
            current = pending.pop()
            if current in labels:
                continue
            labels[current] = slug
            pending.extend(links[current])
    return labels


def group_scores(table):
    """Average per-case differences within a group, then across groups. Omit groups one at a time."""
    directions = ("nll", "coverage50", "coverage95", "nearest_km")
    for column in ("eruption", "named_series", "coordinate_group"):
        for weights, prefix in (("blocks", ""), ("sites", "site_")):
            for metric in directions:
                key = f"{prefix}delta_{metric}"
                if not np.isfinite(table[key]).all():
                    raise ValueError(f"Incomplete paired score {key}")
                average = table.groupby(column)[key].mean()
                drop = (average.sum() - average) / (len(average) - 1)
                yield dict(
                    grouping=column, weights=weights, metric=metric, groups=len(average), cases=len(table),
                    delta=average.mean(), min_without_one=drop.min(), max_without_one=drop.max(),
                    omitted_at_min=drop.idxmin(), omitted_at_max=drop.idxmax(),
                )


def collect(root, pairs):
    occurrences = defaultdict(list)
    records = json.loads((root / "data/datasets.json").read_text(encoding="utf-8"))["datasets"]
    for record in sorted(records, key=lambda r: r["slug"]):
        slug = record["slug"]
        path, data, meta, _, events, _, _ = load(root, record)
        if pairs.loc[slug].input_sha256 != meta["input_sha256"]:
            raise ValueError(f"Different paired inputs at {slug}")
        folds = events.loc[events.design == "geographic"].set_index("row_id").fold
        with path.open(encoding="utf-8-sig", newline="") as stream:
            source = dict(enumerate(csv.DictReader(stream), 2))
        for row_id in data.row_ids:
            row = source[row_id]
            coordinate = Decimal(row["Lon"]), Decimal(row["Lat"])
            occurrences[coordinate].append(dict(
                eruption=slug, row_id=row_id, evidence_id=row.get("EvidenceID", ""),
                site=row.get("Site", ""), geographic_fold=folds.loc[row_id],
                longitude=row["Lon"], latitude=row["Lat"],
            ))
    return occurrences


def position_groups(raw):
    """Separate decimal equality, binary64 parsing and one-metre WGS84 coincidence."""
    parsed = defaultdict(list)
    for point, rows in raw.items():
        parsed[tuple(map(float, point))].extend(rows)
    points = sorted(parsed)
    lon, lat = np.deg2rad(points).T
    sphere = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    # 6,300 km bounds the local WGS84 curvature radii from below. Keep
    # candidates by spherical chord, then use ellipsoidal geodesics.
    close = []
    for i, j in cKDTree(sphere).query_pairs(1 / 6300000.):
        if GEOD.inv(*points[i], *points[j])[2] <= 1.:
            close.append((points[i], points[j]))
    labels = components(points, close)
    metre = defaultdict(list)
    for point, rows in parsed.items():
        metre[labels[point]].extend(rows)
    return {"decimal": raw, "binary64": parsed, "metre": metre}


def span(rows):
    coords = {(float(row["longitude"]), float(row["latitude"])) for row in rows}
    return max((GEOD.inv(*a, *b)[2] for a, b in combinations(coords, 2)), default=0.)


def precision_summary(grouped):
    for rule, locations in grouped.items():
        sets = [{row["eruption"] for row in same} for same in locations.values()]
        yield dict(
            rule=rule, locations=len(locations), records=sum(map(len, locations.values())),
            repeated_across_cases=sum(len(g) > 1 for g in sets),
            eruption_locations=sum(len(g) for g in sets if len(g) > 1),
            max_span_m=max(span(same) for same in locations.values()),
            connected_groups=len(set(components(set().union(*sets), sets).values())),
        )


def repeated_sites(grouped):
    counts = {}
    for rule, locations in grouped.items():
        for same in locations.values():
            cases = len({row["eruption"] for row in same})
            for row in same:
                counts[rule, row["eruption"], row["row_id"]] = cases
    position = 0
    for _, same in sorted(grouped["metre"].items()):
        if len(same) < 2:
            continue
        position += 1
        by_case = defaultdict(set)
        for row in same:
            by_case[row["eruption"]].add(row["geographic_fold"])
        if any(len(folds) != 1 for folds in by_case.values()):
            raise ValueError("A repeated location crosses geographic folds within the same eruption")
        for row in same:
            yield dict(
                position=position, span_m=span(same), **row,
                **{f"cases_{rule}": counts[rule, row["eruption"], row["row_id"]] for rule in grouped},
            )


def groups(pairs, occurrences):
    by_site = {xy: {r["eruption"] for r in rows} for xy, rows in occurrences.items()}
    labels = components(pairs.index, by_site.values())
    for slug in sorted(pairs.index):
        shared = [slugs for slugs in by_site.values() if slug in slugs and len(slugs) > 1]
        yield dict(
            eruption=slug, named_series=series(slug), coordinate_group=labels[slug],
            distinct_positions=sum(slug in slugs for slugs in by_site.values()),
            shared_positions=len(shared), directly_linked="|".join(sorted(set().union(*shared) - {slug})),
            input_sha256=pairs.loc[slug].input_sha256,
        )


def audit(root, paired, output):
    pairs = pd.read_csv(paired).set_index("eruption")
    if not pairs.index.is_unique:
        raise ValueError("Expected one paired comparison per case")
    locations = position_groups(collect(root, pairs))
    shared = pd.DataFrame(repeated_sites(locations))
    grouped = pd.DataFrame(groups(pairs, locations["binary64"]))
    for rule in ("decimal", "metre"):
        alternate = pd.DataFrame(groups(pairs, locations[rule]))
        if not alternate.coordinate_group.equals(grouped.coordinate_group):
            raise ValueError("The coordinate components depend on precision. Revisit the grouping analysis.")
    scores = grouped.merge(pairs, on=["eruption", "input_sha256"], validate="one_to_one")
    if len(scores) != len(pairs):
        raise ValueError("Unmatched cases")
    output.mkdir(parents=True, exist_ok=True)
    tables = dict(positions=shared, groups=grouped, precision=pd.DataFrame(precision_summary(locations)),
                  sensitivity=pd.DataFrame(group_scores(scores)))
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--paired", type=Path, default=STUDY / "field/outer-pairs.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.paired, args.output)
