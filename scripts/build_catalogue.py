"""Rebuild the public observation table and the static atlas from a checkout.

Run python -m scripts.build_catalogue [--verify] at the repository root.
Published grids suffice. No posteriors, source downloads or refits are needed.
"""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from urllib.parse import unquote

import contourpy
import numpy as np
from shapely.geometry import MultiLineString
from shapely.ops import linemerge

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.visualization.deposit_field import read_grid
from src.empirical_isopach.visualization.deposit_maps import colours, observation_bands

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MASTER = DATA / "all-observations.csv"
SUMMARY = ROOT / "docs/catalogue.geojson"
COLUMNS = ("eruption_slug", "site_id", "lat", "lon", "thickness_cm", "qualifier",
           "source_doi", "lower_cm", "upper_cm", "site_name", "source_row")
KINDS = ("measurement", "lower_limit", "upper_limit", "interval")


def source_doi(row, overrides):
    """Use a reviewed match where available, else the first DOI in the citation."""
    key = row.get("EvidenceID")
    if key in overrides:
        return overrides[key]
    ref = row.get("Reference") or row.get("Refs") or ""
    matches = re.findall(r"10\.\d{4,9}/\S+", unquote(ref))
    if not matches:
        return ""
    doi = matches[0].rstrip(".,;")
    if doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1]
    return doi


def observations(record, accepted, sources):
    """Preserve reported censoring even where a minimum was fitted as a point."""
    slug = record["slug"]
    overrides = {}
    for doi, path, ids in sources.get(slug, []):
        if not (ROOT / path).is_file() or overrides.keys() & set(ids):
            raise ValueError(f"Missing or conflicting source for {slug}: {path}")
        overrides.update(dict.fromkeys(ids, doi))
    result = []
    reported = record.get("reported_file") or record["file"]
    with (DATA / reported).open(encoding="utf-8-sig", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream), 2):
            if number not in accepted:
                continue
            site = row.get("EvidenceID") or f"row-{number}"
            kind = row.get("Kind") or "measurement"
            if kind not in KINDS:
                raise ValueError(f"Unknown qualifier at {slug} {site}")
            result.append(dict(
                eruption_slug=slug, site_id=site, lat=row["Lat"], lon=row["Lon"],
                thickness_cm=row["Thickness"] or row.get("Limit_cm", ""),
                qualifier=kind, source_doi=source_doi(row, overrides),
                lower_cm=row.get("Lower_cm", ""), upper_cm=row.get("Upper_cm", ""),
                site_name=row.get("Site", ""), source_row=number,
            ))
    ids = {row["site_id"] for row in result}
    if len(ids) != len(result) or len(result) != len(accepted) or overrides.keys() - ids:
        raise ValueError(f"Unmatched references, missing or repeated sites in {slug}")
    return result


def split_date_line(points):
    """Cut a WGS84 line at ±180°, interpolating the common latitude."""
    parts = [[points[0]]]
    for lon, lat in points[1:]:
        x, y = parts[-1][-1]
        if abs(lon - x) > 180:
            edge = 180 if x > 0 else -180
            shift = lon + 2 * edge - x
            cross = round(y + (lat - y) * (edge - x) / shift, 5) if shift else y
            parts[-1].append([edge, cross])
            parts.append([[-edge, cross]])
        parts[-1].append([lon, lat])
    return parts


def contours(field, levels, inverse):
    """March the periodic native grid, keeping detached rings and inner loops."""
    angles = np.append(field.angles, 2 * np.pi)
    values = np.column_stack((field.log10_cm, field.log10_cm[:, 0]))
    # Interpolate between native rays before tracing steep lateral gradients.
    fine = np.linspace(0, 2 * np.pi, 4 * len(field.angles) + 1)
    z = np.array([np.interp(fine, angles, row) for row in values])
    tracer = contourpy.contour_generator(x=fine, y=field.radii, z=z)
    for level in levels:
        lines = []
        for polar in tracer.lines(np.log10(level)):
            theta, r = polar.T
            theta = np.where(np.abs(theta - 2 * np.pi) < 1e-12, 0, theta)
            # Make identical north endpoints bitwise equal across the cut.
            r = np.where(theta == 0, r.round(8), r)
            lines.append(np.column_stack((r * np.sin(theta) * field.axis,
                                          r * np.cos(theta) / field.axis)))
        paths = []
        merged = linemerge(MultiLineString(lines))
        for line in getattr(merged, "geoms", [merged]):
            if not line.is_ring:
                raise ValueError(f"Open median contour at {level} cm")
            span = max(np.ptp(line.coords, axis=0))
            # Thin lobes close to the vent need finer spacing than broad arcs.
            for tolerance in (0.0005, 0.00015, 0.00004, 0):
                simplified = line.simplify(tolerance * span)
                xy = np.asarray(simplified.coords)
                mid = (xy[:-1] + xy[1:]) / 2
                if np.max(abs(field.at_xy(*mid.T) - np.log10(level))) < 0.018:
                    break
            lon, lat = inverse.transform(*simplified.xy, errcheck=True)
            paths.extend(split_date_line(np.column_stack((lon, lat)).round(5).tolist()))
        if not paths:
            raise ValueError(f"Missing median contour at {level} cm")
        yield level, paths


def feature(slug, kind, coordinates, **properties):
    return {"type": "Feature", "properties": {"slug": slug, **properties},
            "geometry": {"type": kind, "coordinates": coordinates}}


def map_features(record, meta, rows, coverage):
    slug = record["slug"]
    base = ROOT / "eruptions" / slug / "results/wrapped-angular-covariance"
    deposit = json.loads((base / "deposit.json").read_bytes())
    grid = base / "median-grid.npz"
    if (deposit["input_sha256"] != meta["input_sha256"]
            or coverage["input_sha256"] != meta["input_sha256"]
            or int(coverage["observations"]) != len(rows)
            or sha256(grid.read_bytes()).hexdigest() != deposit["median_grid_sha256"]):
        raise ValueError(f"Stale catalogue or median grid for {slug}")
    case = (ROOT / "eruptions" / slug / "README.md").read_text(encoding="utf-8")
    review = re.search(r"^\*\*Geological review\.([^*]*)\*\* (.+)$", case, re.M)
    warning = re.search(r"^\*\*(Provisional\. The map fails geological review\.)\*\*", case, re.M)
    assessment = review[1].strip() if review else ""
    if warning:
        assessment = warning[1]
    if not assessment:
        assessment = "Check geological support in the case report."
    presentation = record["presentation"]
    views = {}
    for name, view in deposit["map_views"].items():
        left, bottom, right, top = view["bounds_km"]
        corners = meta["transform_inv"].transform(
            [left, left, right, right], [bottom, top, bottom, top], errcheck=True)
        views[name] = np.column_stack(corners).round(5).tolist()
    exponential = coverage["multi_segment_exponential_km3"]
    levels = deposit["map_views"]["full"]["visible_levels_cm"]
    all_levels = deposit["levels_cm"]
    palette = dict(zip(all_levels, colours(len(all_levels)), strict=True))
    bands = observation_bands(levels, [palette[level] for level in levels])
    yield feature(slug, "Point", meta["vent_lonlat"], title=presentation["title"],
                  age=presentation["age"], unit=coverage["mapped_fallout"],
                  assessment=assessment, review=review[2] if review else "See the linked field review.",
                  provisional=coverage["source_audit_pending"] == "True",
                  median_map_km3=float(coverage["median_map_km3"]),
                  multi_segment_exponential_km3=float(exponential) if exponential else None,
                  contour_screen=coverage["contour_screen"],
                  gap_deg=round(float(coverage["gap_width_deg"]), 1),
                  gap_fraction=round(float(coverage["gap_volume_fraction"]), 4),
                  views=views, observation_bands=bands, sites=len(rows),
                  reported=record.get("reported_file") or record["file"])

    # Align compact attributes with the MultiPoint geometry, in source order.
    # A local download must still work when Pages serves only docs/.
    coords, sites = [], []
    dois = sorted({r["source_doi"] for r in rows})
    for row in rows:
        coords.append([float(row["lon"]), float(row["lat"])])
        value = row["thickness_cm"] or [row["lower_cm"], row["upper_cm"]]
        sites.append([row["site_id"], row["site_name"], KINDS.index(row["qualifier"]),
                      value, dois.index(row["source_doi"]), row["source_row"]])
    yield feature(slug, "MultiPoint", coords, sites=sites, dois=dois)
    for level, paths in contours(read_grid(grid), levels, meta["transform_inv"]):
        yield feature(slug, "MultiLineString", paths, cm=level)


def compile_catalogue():
    if data_directory() != DATA:
        raise RuntimeError("Run from the source checkout")
    with (ROOT / "comparisons/principal-volumes.csv").open(encoding="utf-8") as stream:
        coverage = {r["eruption"]: r for r in csv.DictReader(stream)}
    sources = json.loads((DATA / "observation-dois.json").read_bytes())
    cases = sorted(datasets(), key=lambda r: r["slug"])
    if sources.keys() - {case["slug"] for case in cases}:
        raise ValueError("Unknown eruption in DOI table")
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    features = []
    for record in cases:
        data, meta = audited_data(record["path"])
        rows = observations(record, set(data.row_ids), sources)
        writer.writerows(rows)
        features.extend(map_features(record, meta, rows, coverage[record["slug"]]))
    geo = dict(type="FeatureCollection", columns=COLUMNS, qualifiers=KINDS, features=features)
    return output.getvalue().encode(), json.dumps(
        geo, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check both tracked files without writing")
    args = parser.parse_args()
    table, geo = compile_catalogue()
    if len(table) >= 2_000_000 or len(geo) >= 1_000_000:
        raise ValueError(f"Catalogue exceeds size limit ({len(table)} and {len(geo)} bytes)")
    for path, content in [(MASTER, table), (SUMMARY, geo)]:
        if args.verify:
            if path.read_bytes() != content:
                raise SystemExit(f"Stale export: {path}")
        else:
            path.write_bytes(content)
        print(f"{path.relative_to(ROOT)}  {len(content):,} bytes")


if __name__ == "__main__":
    main()
