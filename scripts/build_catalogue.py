"""Rebuild the public observation table and the interactive atlas from a checkout.

Run python -m scripts.build_catalogue [--verify] at the repository root.
Write mode refreshes missing or superseded fit overlays from published inputs.
Verification is read-only and does not refit any field.
"""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from os.path import commonprefix
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

from benchmarks.principal_input_sources import phase_provenance, provenance_reader
from scripts import phase_catalogue as joint

import contourpy
import numpy as np
from shapely.geometry import LinearRing, MultiLineString, Polygon
from shapely.ops import linemerge

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.publication import MODEL, PROTOCOL
from src.empirical_isopach.publication.pages import caution
from src.empirical_isopach.publication.segmented import displayed
from src.empirical_isopach.visualization.deposit_field import read_grid
from src.empirical_isopach.visualization.deposit_maps import colours, observation_bands

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MASTER = DATA / "all-observations.csv"
DOCS = ROOT / "docs"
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


def site_sources(record, rows, data):
    """Join citations and actual fit events by source row, independent of fit order."""
    if any(e.get("phase_baseline") for e in record.get("previous_inputs", [])):
        _, lookup = phase_provenance(DATA / record["phases_file"])
    else:
        _, lookup = provenance_reader(record["slug"])
    with record["path"].open(newline="", encoding="utf-8-sig") as stream:
        fitting = dict(enumerate(csv.DictReader(stream), 2))
    result = []
    for row, i in zip(rows, np.argsort(data.row_ids), strict=True):
        number = int(data.row_ids[i])
        raw = fitting[number]
        key, citation, _ = lookup(raw, number)
        if (not citation or key != row["site_id"] or number != row["source_row"]
                or (raw["Lat"], raw["Lon"]) != (row["lat"], row["lon"])):
            raise ValueError(f"Unmatched site or source at {record['slug']} row {number}")
        event = "Point"
        if data.interval[i]:
            event = "Range"
        elif data.censored[i]:
            event = "Lower limit" if data.lower_censored[i] else "Upper limit"
        result.append([key, row["lat"], row["lon"], event, citation])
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


def preserve_ring_area(field, level, raw, line):
    """Use the grid's own radial crossings if angular interpolation loses a narrow lobe."""
    high = raw >= np.log10(field.native_cm(level))
    if not high[0].all() or high[-1].any() or np.any(~high[:-1] & high[1:]):
        return line
    # With exactly one crossing per bearing, this is the grid's area quadrature.
    r = field.outer_crossings(level)
    area = np.pi * np.mean(r**2)
    if np.isclose(Polygon(line).area, area, rtol=.01, atol=0):
        return line
    xy = np.column_stack((r * np.sin(field.angles) * field.axis,
                          r * np.cos(field.angles) / field.axis))
    ring = LinearRing(xy)
    mid = (xy + np.roll(xy, 1, axis=0)) / 2
    if (ring.is_ring and np.isclose(Polygon(ring).area, area, rtol=.01, atol=0)
            and np.all(abs(field.at_xy(*mid.T) - np.log10(level)) < .018)):
        return ring
    return line


def contours(field, levels, inverse, *, fine_lines=False):
    """March the periodic native grid, keeping detached rings and inner loops."""
    angles = np.append(field.angles, 2 * np.pi)
    raw = getattr(field, "native", field).log10_cm
    values = np.column_stack((raw, raw[:, 0]))
    # Interpolate between native rays before tracing steep lateral gradients.
    fine = np.linspace(0, 2 * np.pi, 4 * len(field.angles) + 1)
    z = np.array([np.interp(fine, angles, row) for row in values])
    tracer = contourpy.contour_generator(x=fine, y=field.radii, z=z)
    for level in levels:
        lines = []
        for polar in tracer.lines(np.log10(field.native_cm(level))):
            theta, r = polar.T
            theta = np.where(np.abs(theta - 2 * np.pi) < 1e-12, 0, theta)
            # Make identical north endpoints bitwise equal across the cut.
            r = np.where(theta == 0, r.round(8), r)
            lines.append(np.column_stack((r * np.sin(theta) * field.axis,
                                          r * np.cos(theta) / field.axis)))
        paths = []
        merged = linemerge(MultiLineString(lines))
        rings = getattr(merged, "geoms", [merged])
        for line in rings:
            if not line.is_ring:
                raise ValueError(f"Open median contour at {level} cm")
            span = max(np.ptp(line.coords, axis=0))
            # Thin lobes close to the vent need finer spacing than broad arcs.
            tolerances = (0.00015, 0.00004, 0)
            for tolerance in (tolerances if fine_lines else (0.0005, *tolerances)):
                simplified = line.simplify(tolerance * span)
                xy = np.asarray(simplified.coords)
                mid = (xy[:-1] + xy[1:]) / 2
                if np.max(abs(field.at_xy(*mid.T) - np.log10(level))) < 0.018:
                    break
            if len(rings) == 1:
                simplified = preserve_ring_area(field, level, raw, simplified)
            lon, lat = inverse.transform(*simplified.xy, errcheck=True)
            paths.extend(split_date_line(np.column_stack((lon, lat)).round(5).tolist()))
        if not paths:
            raise ValueError(f"Missing median contour at {level} cm")
        yield level, paths


def feature(slug, kind, coordinates, **properties):
    return {"type": "Feature", "properties": {"slug": slug, **properties},
            "geometry": {"type": kind, "coordinates": coordinates}}


def map_features(record, meta, rows, coverage, *, survey_contours=False):
    slug = record["slug"]
    base = ROOT / "eruptions" / slug / "results" / MODEL
    deposit = json.loads((base / "deposit.json").read_bytes())
    grid = base / "median-grid.npz"
    presentation = record["presentation"]
    if (deposit.get("model") != MODEL or coverage.get("model") != MODEL
            or deposit["input_sha256"] != meta["input_sha256"]
            or coverage["input_sha256"] != meta["input_sha256"]
            or coverage["median_grid_sha256"] != deposit["median_grid_sha256"]
            or deposit["presentation"] != presentation
            or coverage["mapped_fallout"] != presentation["target"]
            or int(coverage["observations"]) != len(rows)
            or not np.isclose(float(coverage["median_map_km3"]), deposit["median_map_volume_km3"],
                              rtol=1e-12, atol=0)
            or sha256(grid.read_bytes()).hexdigest() != deposit["median_grid_sha256"]):
        raise ValueError(f"Stale catalogue or median grid for {slug}")
    if not coverage["review"].strip():
        raise ValueError(f"Missing geological review for {slug}")
    report = json.loads((base / "report.json").read_bytes())
    support = json.loads((base / "support.json").read_bytes())
    shape = report["fit"]["steered"]
    shape_flags = dict(phase_steering=shape["transport"], narrow_crest=shape["narrow_crest"],
                 steered_minimum_support=shape["minimum_support"])
    if (any(r["model"] != MODEL or r["input_sha256"] != meta["input_sha256"]
            for r in (report["identity"], support))
            or any(coverage[key] != str(value) for key, value in shape_flags.items())
            or support["median_grid_sha256"] != deposit["median_grid_sha256"]):
        raise ValueError(f"Stale review or validation for {slug}")
    with np.load(grid, allow_pickle=False) as arrays:
        if (str(arrays["input_sha256"]) != meta["input_sha256"]
                or json.loads(str(arrays["sources_json"])) != dict(model=MODEL, protocol=PROTOCOL)):
            raise ValueError(f"Wrong model or input in the grid for {slug}")
    bends = {}
    for key in ("geometry", "thin_geometry"):
        g = support[key]
        flags = g["by_scale"]["2pct"]
        bends[key] = dict(levels=g["levels"], resolved=g["resolved_levels"], loops=g["loops"],
                          inward=flags["inward_45"]["bends"], outward=flags["outward_90"]["bends"])
    views = {}
    for name, view in deposit["map_views"].items():
        left, bottom, right, top = view["bounds_km"]
        corners = meta["transform_inv"].transform(
            [left, left, right, right], [bottom, top, bottom, top], errcheck=True)
        views[name] = np.column_stack(corners).round(5).tolist()
    terminal = deposit["terminal"]
    if terminal and terminal["method"] != joint.SEGMENTED:
        raise ValueError(f"Stale segmented estimate for {slug}")
    for key, field in (("survey_volume_km3", "volume_km3"), ("terminal_cm", "outer_cm"),
                       ("tail_km3", "distal_km3")):
        value = coverage[key]
        if (bool(value) != bool(terminal) or (value and not np.isclose(
                float(value), terminal[field], rtol=1e-10, atol=0))):
            raise ValueError(f"Stale terminal volume for {slug}")
    metrics = {}
    for key in ("principal_volume_km3", "terminal_cm", "tail_km3", "multi_segment_exponential_km3", "power_law_km3", "weibull_km3"):
        column = "survey_volume_km3" if key == "principal_volume_km3" else key
        metrics[key] = float(coverage[column]) if coverage[column] else None
    for design in ("geographic", "distal"):
        validation = report["validation"].get(design, {})
        metrics[f"{design}_measured_negative_log_score"] = validation.get("measured_nll")
        metrics[f"{design}_measured_coverage95"] = validation.get("coverage95")
        metrics[f"{design}_measured_absolute_log_error"] = validation.get("measured_absolute_log_error")
        if validation.get("minimum") and not validation.get("measured"):
            metrics[f"{design}_minimum_nll"] = validation["minimum_nll"]
    if phases := record.get("phases_file"):
        single = joint.load_single(record)
        if (coverage["section_digest"] != single["digest"] or
                not np.isclose(float(coverage["principal_volume_km3"]), single["km3"], rtol=1.e-10)):
            raise ValueError(f"Stale whole-section field for {slug}")
        metrics.update(phases_file=phases, section_digest=single["digest"],
                       section_count=len(single["rows"]), section_sha256=single["sha256"])
    if payload := joint.load(record):
        metrics["joint"] = joint.metadata(payload)
    levels = deposit["map_views"]["full"]["visible_levels_cm"]
    all_levels = deposit["levels_cm"]
    palette = dict(zip(all_levels, colours(len(all_levels)), strict=True))
    bands = observation_bands(levels, [palette[level] for level in levels])
    yield feature(slug, "Point", meta["vent_lonlat"], title=presentation["title"], model=MODEL,
                  input_sha256=meta["input_sha256"], median_grid_sha256=deposit["median_grid_sha256"],
                  age=presentation["age"], unit=coverage["mapped_fallout"],
                  review=coverage["review"], caution=caution(deposit, report), bends=bends,
                  provisional=coverage["source_audit_pending"] == "True",
                  median_map_km3=deposit["median_map_volume_km3"], **metrics,
                  contour_screen=coverage["contour_screen"],
                  **shape_flags,
                  gap_deg=round(float(coverage["gap_width_deg"]), 1),
                  gap_fraction=round(float(coverage["gap_volume_fraction"]), 4),
                  views=views, observation_bands=bands, sites=len(rows),
                  reported=record.get("reported_file") or record["file"])

    # Align compact attributes with the MultiPoint geometry, in source order.
    # A local download must still work when Pages serves only docs/.
    coords, sites = [], []
    # Put the common citation first so a trailing index of zero can be implicit.
    dois = [doi for doi, _ in Counter(r["source_doi"] for r in rows).most_common()]
    for row in rows:
        coords.append([float(row["lon"]), float(row["lat"])])
        value = row["thickness_cm"] or [row["lower_cm"], row["upper_cm"]]
        entry = [row["site_id"], row["site_name"], KINDS.index(row["qualifier"]), value]
        doi = dois.index(row["source_doi"])
        # The CSV header is row 1. Keep explicit numbers wherever skipped
        # records break the correspondence between map and source order.
        if row["source_row"] != len(sites) + 2:
            entry.extend([doi, row["source_row"]])
        elif doi:
            entry.append(doi)
        sites.append(entry)
    # If the name is prefix + ID, the numeric qualifier can follow the ID
    # directly. Preserve every literal string, including the empty name.
    prefixes = Counter(name[:-len(site)] for site, name, *_ in sites if site and name.endswith(site))
    metadata = {}
    if prefixes:
        prefix, count = prefixes.most_common(1)[0]
        if count >= 10:
            metadata["name_prefix"] = prefix
            for entry in sites:
                if entry[1] == prefix + entry[0]:
                    del entry[1]
    # Strip the common ID prefix last. Derived names use the complete ID.
    if len(sites) >= 10 and (prefix := commonprefix([s[0] for s in sites])):
        metadata["id_prefix"] = prefix
        for entry in sites:
            entry[0] = entry[0][len(prefix):]
    yield feature(slug, "MultiPoint", coords, sites=sites, dois=dois, **metadata)
    if deposit["terminal"] and "segmented_map" not in deposit:
        raise ValueError(f"Redraw {slug} before exporting the segmented map")
    # Only the geometry regression suite uses signed survey lines.
    if not survey_contours:
        return
    field = displayed(read_grid(grid), deposit["terminal"])
    for level, paths in contours(field, levels, meta["transform_inv"]):
        yield feature(slug, "MultiLineString", paths, cm=level)


def compile_catalogue(*, survey_contours=False):
    if data_directory() != DATA:
        raise RuntimeError("Run from the source checkout")
    with (ROOT / "comparisons/principal-volumes.csv").open(encoding="utf-8") as stream:
        volumes = list(csv.DictReader(stream))
        coverage = {r["eruption"]: r for r in volumes}
    sources = json.loads((DATA / "observation-dois.json").read_bytes())
    cases = sorted(datasets(), key=lambda r: r["slug"])
    if len(coverage) != len(volumes) or coverage.keys() != {r["slug"] for r in cases}:
        raise ValueError("Expected one primary volume row per registered eruption")
    if sources.keys() - {case["slug"] for case in cases}:
        raise ValueError("Unknown eruption in DOI table")
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    sites, lines = [], []
    references, phase_tables = {}, {}
    for record in cases:
        data, meta = audited_data(record["path"])
        rows = observations(record, set(data.row_ids), sources)
        writer.writerows(rows)
        vent, stations, *paths = map_features(
            record, meta, rows, coverage[record["slug"]], survey_contours=survey_contours)
        slug = record["slug"]
        references[slug] = site_sources(record, rows, data)
        # Joint layers already carry all original phase rows, including citations.
        if "joint" not in vent["properties"] and record.get("phases_file"):
            phase_tables[slug] = (DATA / record["phases_file"]).read_text(encoding="utf-8-sig")
        sites.extend([vent, stations])
        lines.extend(paths)

    return output.getvalue().encode(), sites, lines, references, phase_tables


def same_atlas(published, rebuilt):
    """Allow one rounding unit only on coordinates derived by inverse projection."""
    def matches(a, b):
        xy = np.asarray(a)
        return (xy.shape == np.shape(b) and xy.dtype.kind in "fiu"
                and np.array_equal(xy, xy.round(5))
                and np.allclose(xy, b, atol=1.1e-5, rtol=0))

    # PROJ builds can place a coordinate on opposite sides of a rounding tie.
    # Leave the original vents, station positions, metadata and results exact.
    left, right = json.loads(published), json.loads(rebuilt)
    try:
        for a, b in zip(left["features"], right["features"], strict=True):
            if b["geometry"]["type"] == "MultiLineString":
                paths = a["geometry"].pop("coordinates")
                expected = b["geometry"].pop("coordinates")
                if not all(matches(u, v) for u, v in zip(paths, expected, strict=True)):
                    return False
            if "views" in b["properties"]:
                views = a["properties"].pop("views")
                frames = b["properties"].pop("views")
                if views.keys() != frames.keys() or not all(matches(views[k], frames[k]) for k in frames):
                    return False
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return left == right


def approximate_year(age):
    """Comparable calendar year for sorting only. Preserve the published age text."""
    numbers = re.findall(r"\d+(?:\.\d+)?", age.replace(",", "").split("±")[0])
    if not numbers:
        return None
    value = float(numbers[0])
    if "ka" in age:
        return 1950 - value * 1000
    if "BP" in age or "years ago" in age:
        return 1950 - value
    if "century" in age:
        value *= 100
    elif value <= 31 and len(numbers) > 1:
        value = float(numbers[-1])
    return -value if "BCE" in age else value


def phase_menu(payload, audit=""):
    """Keep source identifiers intact, distinguishing pooled and inferred maps."""
    components = payload["components"]
    labels = {"Subtotal": "Mapped phases subtotal", "Unassigned": "Unassigned excess ash",
              "Joint": "Total" if "Unassigned" in components else "Total (mapped phases only)"}
    if payload.get("update", {}).get("sparse"):
        labels.update(joint.layer_labels(payload))
    layers = payload["layers"]
    owners = {c["owner"] for c in components.values()} - labels.keys()
    # Model component order indexes fitted arrays, not the order of deposition.
    # Only use a documented stack covering all mapped packages.
    sequence = []
    names = {}
    for codes in re.findall(r"bottom to top[^.\n`]*`([\w. +_-]+)`", audit, re.I):
        if owners.issubset(codes.split()):
            sequence = codes.split()
            break
    for description in re.findall(r"describes (?:a |an )?([a-zA-Z, ()-]+)\.", audit):
        pairs = re.findall(r"(?:^|, | and )(?:and )?([a-z -]+?) \(([A-Z0-9]+)\)", description)
        if len(pairs) > 1 and {code for _, code in pairs} == owners:
            names = {code: name.capitalize() for name, code in pairs}
            if not sequence and pairs[0][0].startswith("basal "):
                sequence = list(names)
            break

    def owner(key):
        return components.get(key, {}).get("owner", key)

    def position(key):
        code = owner(key)
        return layers.get(code, {}).get("stratigraphic_order",
                                         sequence.index(code) + 1 if code in sequence else None)

    def order(key):
        code = owner(key)
        natural = re.sub(r"\d+", lambda m: m[0].zfill(8), code)
        return (position(key) or float("inf"), natural, key != code, key)

    menu = {}
    for key in [*sorted(layers.keys() - labels.keys(), key=order),
                "Pooled known", "Subtotal", "Unassigned", "Joint"]:
        if key not in layers:
            continue
        field = layers[key]
        name = field.get("label") or names.get(key) or "Phase " + key.replace("_", " ").replace("+", " + ")
        if key in names:
            name += f" ({key})"
        if owner(key) != key:
            name += f" (inferred from {owner(key)})"
        elif len(field["members"]) > 1:
            name += " (combined)"
        if position(key):
            name = f"{position(key)}. {name}"
        menu[key] = labels.get(key, name)
    return menu


def catalogue_dates():
    """First registry entry and latest phase edit in the published input history."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True)

    # Release archives and shallow CI checkouts lack full Git history.
    if not (ROOT / ".git").exists() or git("rev-parse", "--is-shallow-repository").strip() == "true":
        events = json.loads((DOCS / "atlas-index.json").read_bytes())["events"]
        return ({e["slug"]: e["added"] for e in events},
                {e["slug"]: e["edited"] for e in events})
    # Follow a publication merge to the parent supplying its entire input tree.
    # A merge timestamp must not change an otherwise byte-identical export.
    phases = "data/inputs/*-phases.csv"
    revision = git("log", "-1", "--format=%H", "--", "data/datasets.json", phases).strip()
    added, edited = {}, {}
    for line in git("log", "--first-parent", "--format=@%ct", "-U0", revision, "--", "data/datasets.json").splitlines():
        if re.fullmatch(r"@\d+", line):
            stamp = int(line[1:])
        elif match := re.match(r'^\+\s+"slug": "([^"]+)"', line):
            added[match[1]] = stamp
    for line in git("log", "--first-parent", "--format=@%ct", "--name-only",
                    revision, "--", phases).splitlines():
        if line.startswith("@"):
            stamp = int(line[1:])
        elif line:
            edited.setdefault(Path(line).stem.removesuffix("-phases"), stamp)
    return added, edited


def refresh_atlas_fits(sites):
    """Refresh only new or changed publications. Never repair corrupt bytes silently."""
    from scripts import build_atlas_fits

    folder = DOCS / "fits"
    folder.mkdir(exist_ok=True)
    for feature in sites:
        if feature["geometry"]["type"] != "Point":
            continue
        p = feature["properties"]
        slug = p["slug"]
        overlay = folder / f"{slug}.json"
        grid = folder / f"{slug}.bin"
        if overlay.exists() and grid.exists():
            packet = json.loads(overlay.read_bytes())
            if sha256(grid.read_bytes()).hexdigest() != packet["prediction_digest"]:
                raise ValueError(f"Stale prediction grid for {slug}")
            if (packet["sections"] == p["section_digest"]
                    and packet.get("phases") == p.get("joint", {}).get("digest")):
                continue
        build_atlas_fits.build(dict(slug=slug, phases_file=p["phases_file"]))


def check_atlas_readings(slug, readings, single, phases):
    """Fail publication if any source log or constraint route would disappear."""
    ids = {row["SectionID"].strip() for row in readings}
    fitted = {row["site_id"] for row in single["rows"]}
    excluded = set(single["unbounded"])
    if fitted & excluded or fitted | excluded != ids:
        raise ValueError(f"Section coverage mismatch for {slug}")
    if phases is None:
        return
    routes = {"total measured", "total floor", "total range", "total upper",
              "subtotal ceiling", "named sum and overall ceiling", "reference only",
              "covered by package", "unbounded partial section"}
    for source, values in zip(readings, phases["readings"], strict=True):
        row = dict(zip(phases["columns"], values, strict=True))
        if (any(row[k] != v for k, v in source.items()) or row["section_use"] not in routes
                or row["operator"] not in {"package", "mixture", "floor", "cap", "section"}):
            raise ValueError(f"Unrecognised or stale Atlas constraint for {slug} {source['EvidenceID']}")


def atlas_opening(single_km3, joint_km3, joint_kind):
    """Only local-only phases are known omissions from the phase volume."""
    if joint_km3 is None or (joint_kind == "local_only" and joint_km3 < single_km3):
        return "Single", single_km3
    return "Joint", joint_km3


def web_assets(sites, sources, tables):
    """Build verified per-eruption downloads directly from the registered surveys."""
    atlas = dict(type="FeatureCollection", contour_policy="segmented-sps-v1",
                 columns=COLUMNS, qualifiers=KINDS)
    terrain = json.loads((DOCS / "terrain/index.json").read_bytes())
    with (ROOT / "comparisons/principal-volumes.csv").open(encoding="utf-8") as stream:
        volumes = {r["eruption"]: r for r in csv.DictReader(stream)}

    def encode(data):
        return (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()

    groups = {}
    for feature in sites:
        groups.setdefault(feature["properties"]["slug"], []).append(feature)
    records = {r["slug"]: r for r in json.loads((DATA / "datasets.json").read_bytes())["datasets"]}
    added, edited = catalogue_dates()
    index = []
    for slug, features in groups.items():
        vent = features[0]
        p = vent["properties"]
        # Keep the original measurement export and edition identifiers. Never
        # copy a survey description, volume or field review into a deposit map.
        keys = ("slug", "model", "median_grid_sha256", "section_sha256", "section_digest",
                "phases_file", "reported", "joint")
        public_vent = dict(vent, properties={k: p[k] for k in keys if k in p})
        detail = dict(features=[public_vent, features[1]], sources=sources[slug], table=tables.get(slug), terrain=terrain[slug])
        with (DATA / p["phases_file"]).open(encoding="utf-8-sig", newline="") as stream:
            readings = list(csv.DictReader(stream))
        detail["beds"] = [[r["Phases"], r["Reference"]] for r in readings]
        # Keep partial upper limits visible without changing the fitted rows.
        single = json.loads((DOCS / "sections" / f"{slug}.json").read_bytes())
        missing = set(single["unbounded"])
        limits = {}
        for number, r in enumerate(readings, 2):
            sid = r["SectionID"].strip()
            if sid not in missing:
                continue
            if r["Kind"] != "upper_limit" or r["SectionCompleteness"] != "partial":
                raise ValueError(f"Unexpected unbounded reading for {slug} {sid}")
            site = limits.setdefault(sid, dict(site_id=sid, site_name=r["Site"],
                                               lat=float(r["Lat"]), lon=float(r["Lon"]),
                                               qualifier="bed_only", limits=[]))
            site["limits"].append([number, r["EvidenceID"], r["Limit_cm"]])
        if limits.keys() != missing:
            raise ValueError(f"Missing partial section for {slug}")
        if limits:
            detail["bed_only"] = list(limits.values())
        phases = None
        if "joint" in p:
            audit = (DATA / records[slug]["audit"]).with_name("PHASES.md")
            text = audit.read_text(encoding="utf-8") if audit.exists() else ""
            phases = json.loads((joint.FILES / f"{slug}.json").read_bytes())
            detail["menu"] = phase_menu(phases, text)
        check_atlas_readings(slug, readings, single, phases)
        raw = encode(detail)
        yield DOCS / "events" / f"{slug}.json", raw
        row = volumes[slug]
        packet = (DOCS / "fits" / f"{slug}.json").read_bytes()
        fits = json.loads(packet)
        grid_path = DOCS / "fits" / f"{slug}.bin"
        if sha256(grid_path.read_bytes()).hexdigest() != fits["prediction_digest"]:
            raise ValueError(f"Stale prediction grid for {slug}")
        if fits["sections"] != p["section_digest"] or (("phases" in fits) != ("joint" in p)) or ("joint" in p and
                fits.get("phases") != sha256((joint.FILES / f"{slug}.json").read_bytes()).hexdigest()):
            raise ValueError(f"Rebuild fit overlays with python -m scripts.build_atlas_fits {slug}")
        single_km3 = float(row["principal_volume_km3"])
        joint_km3 = phases["layers"]["Joint"]["km3"] if phases else None
        joint_kind = p.get("joint", {}).get("scope")
        opening, opening_km3 = atlas_opening(single_km3, joint_km3, joint_kind)
        index.append(dict(slug=slug, added=added[slug], edited=edited[slug],
                          fit_digest=sha256(packet).hexdigest(), title=p["title"], age=p["age"], year=approximate_year(p["age"]),
                          vent=vent["geometry"]["coordinates"], sites=p["sites"],
                          section_count=p["section_count"], packages=p.get("joint", {}).get("packages"),
                          km3=single_km3, opening=opening, opening_km3=opening_km3,
                          joint_km3=joint_km3, joint_kind=joint_kind,
                          grid=p["median_grid_sha256"], digest=sha256(raw).hexdigest()))
    yield DOCS / "atlas-index.json", encode(dict(edition=2, events=index, world=terrain["world"], **atlas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check all tracked exports without writing")
    args = parser.parse_args()
    table, sites, _, sources, tables = compile_catalogue()
    if len(table) >= 2_000_000:
        raise ValueError("Observation table exceeds size limit")
    if args.verify:
        if MASTER.read_bytes() != table:
            raise SystemExit(f"Stale export: {MASTER}")
    else:
        refresh_atlas_fits(sites)
        MASTER.write_bytes(table)
    print(f"{MASTER.relative_to(ROOT)}  {len(table):,} bytes")
    for path, content in web_assets(sites, sources, tables):
        if len(content) >= 2_000_000:
            raise ValueError(f"Atlas asset exceeds size limit: {path}")
        if args.verify:
            if path.read_bytes() != content:
                raise SystemExit(f"Stale atlas asset: {path}")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
    print(f"Atlas index  {len(content):,} bytes")


if __name__ == "__main__":
    main()
