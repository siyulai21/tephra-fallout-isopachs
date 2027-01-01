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
from scripts.atlas_volcanoes import volcano_assignments
from scripts.phase_catalogue import atlas_opening

import contourpy
import numpy as np
from shapely.geometry import LinearRing, MultiLineString, Polygon
from shapely.ops import linemerge

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.phases import read_phases
from src.empirical_isopach.publication import MODEL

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


def map_features(record, meta, rows, coverage, *, include_contours=False):
    slug = record["slug"]
    presentation = record["presentation"]
    single = joint.load_single(record)
    phases = joint.load(record)
    vent = read_phases(DATA / record["phases_file"]).vent
    if (not np.allclose(vent, meta["vent_lonlat"], atol=1e-8, rtol=0)
            or coverage["model"] != MODEL or coverage["input_sha256"] != meta["input_sha256"]
            or int(coverage["observations"]) != len(rows)
            or coverage["section_digest"] != single["digest"]
            or coverage["section_sha256"] != single["sha256"]
            or coverage["phase_digest"] != (phases["digest"] if phases else "")
            or float(coverage["principal_volume_km3"]) != single["km3"]
            or (float(coverage["joint_km3"]) if coverage["joint_km3"] else None)
            != (phases["layers"]["Joint"]["km3"] if phases else None)):
        raise ValueError(f"Stale catalogue for {slug}")
    metrics = dict(phases_file=record["phases_file"], section_digest=single["digest"],
                   section_count=len(single["rows"]), section_sha256=single["sha256"])
    if phases:
        metrics["joint"] = joint.metadata(phases)
    yield feature(slug, "Point", list(vent), title=presentation["title"], model=MODEL,
                  input_sha256=meta["input_sha256"], age=presentation["age"], sites=len(rows),
                  reported=record.get("reported_file") or record["file"], **metrics)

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
    if include_contours:
        for line in single["lines"]:
            yield feature(slug, "MultiLineString", line["paths"], cm=line["cm"])


def compile_catalogue(*, include_contours=False):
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
            record, meta, rows, coverage[record["slug"]], include_contours=include_contours)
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


DATE_INPUTS = ("data/datasets.json", "data/inputs/*-phases.csv")


def has_date_history():
    return (ROOT / ".git").exists() and subprocess.check_output(
        ["git", "rev-parse", "--is-shallow-repository"], cwd=ROOT, text=True
    ).strip() == "false"


def check_publication_dates():
    """Never write an index using its own previous dates as the source."""
    if not has_date_history():
        raise SystemExit("Publishing Atlas dates requires full Git history. "
                         "Use a full checkout or run git fetch --unshallow.")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", *DATE_INPUTS], cwd=ROOT):
        raise SystemExit("Commit registry and phase-table changes before building the Atlas "
                         "so the added and edited dates include them.")


def catalogue_dates():
    """First registry entry and latest phase edit in the published input history."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True)

    # Release archives and shallow CI checkouts lack full Git history.
    if not has_date_history():
        events = json.loads((DOCS / "atlas-index.json").read_bytes())["events"]
        return ({e["slug"]: e["added"] for e in events},
                {e["slug"]: e["edited"] for e in events})
    # Follow a publication merge to the parent supplying its entire input tree.
    # A merge timestamp must not change an otherwise byte-identical export.
    registry, phases = DATE_INPUTS
    revision = git("log", "-1", "--format=%H", "--", registry, phases).strip()
    added, edited = {}, {}
    for line in git("log", "--first-parent", "--format=@%ct", "-U0", revision, "--", registry).splitlines():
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


def archive_reports(record):
    """Keep source reports distinct from measurements and model inputs."""
    if not record.get("archive_evidence"):
        return []
    archive = json.loads((DATA / record["archive_evidence"]).read_bytes())
    if archive["schema"] != "tephra-archive-evidence-v1":
        raise ValueError(f"Unknown archive format for {record['slug']}")
    reports = []
    for site in archive["sites"]:
        if site["reading"] in ("unsurveyed", "inspected_no_bed"):
            continue
        if site.get("latitude") is None or site.get("longitude") is None:
            continue
        reports.append(dict(site_id=site["id"], site_name=site["name"],
                            lat=site["latitude"], lon=site["longitude"],
                            status=site["reading"], source=site["reference"],
                            confidence=site["confidence"], notes=site["inspection"],
                            reported_fallout_limit_cm=site.get("reported_fallout_limit_cm")))
    return reports


def web_assets(sites, sources, tables):
    """Build verified per-eruption downloads directly from the registered surveys."""
    atlas = dict(type="FeatureCollection", contour_policy="segmented-sps-v1",
                 methods=dict(single=joint.POLICY, joint=joint.JOINT_POLICY, thinning=joint.SEGMENTED),
                 columns=COLUMNS, qualifiers=KINDS)
    terrain = json.loads((DOCS / "terrain/index.json").read_bytes())

    def encode(data):
        return (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()

    groups = {}
    for feature in sites:
        groups.setdefault(feature["properties"]["slug"], []).append(feature)
    records = {r["slug"]: r for r in json.loads((DATA / "datasets.json").read_bytes())["datasets"]}
    volcanoes = volcano_assignments({slug: features[0]["geometry"]["coordinates"]
                                    for slug, features in groups.items()})
    added, edited = catalogue_dates()
    index = []
    for slug, features in groups.items():
        vent = features[0]
        p = vent["properties"]
        # Keep the original measurement export and edition identifiers. Never
        # copy a survey description, volume or field review into a deposit map.
        keys = ("slug", "model", "input_sha256", "section_sha256", "section_digest",
                "phases_file", "reported", "joint")
        public_vent = dict(vent, properties={k: p[k] for k in keys if k in p})
        detail = dict(features=[public_vent, features[1]], sources=sources[slug], table=tables.get(slug), terrain=terrain[slug])
        with (DATA / p["phases_file"]).open(encoding="utf-8-sig", newline="") as stream:
            readings = list(csv.DictReader(stream))
        if reports := archive_reports(records[slug]):
            detail["reports"] = reports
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
        for layer in [single, *(phases["layers"].values() if phases else ())]:
            if (layer["lines"] and layer["lines"][0]["cm"] > .5
                    and 20 * layer["enclosed"] < 19 * layer["stations"]):
                raise ValueError(f"Rebuild {slug} with the 95% Atlas contour rule")
        raw = encode(detail)
        yield DOCS / "events" / f"{slug}.json", raw
        packet = (DOCS / "fits" / f"{slug}.json").read_bytes()
        fits = json.loads(packet)
        grid_path = DOCS / "fits" / f"{slug}.bin"
        if sha256(grid_path.read_bytes()).hexdigest() != fits["prediction_digest"]:
            raise ValueError(f"Stale prediction grid for {slug}")
        if fits["sections"] != p["section_digest"] or (("phases" in fits) != ("joint" in p)) or ("joint" in p and
                fits.get("phases") != sha256((joint.FILES / f"{slug}.json").read_bytes()).hexdigest()):
            raise ValueError(f"Rebuild fit overlays with python -m scripts.build_atlas_fits {slug}")
        single_km3 = single["km3"]
        joint_km3 = phases["layers"]["Joint"]["km3"] if phases else None
        joint_kind = p.get("joint", {}).get("scope")
        opening, opening_km3 = atlas_opening(single_km3, joint_km3, joint_kind)
        index.append(dict(slug=slug, added=added[slug], edited=edited[slug],
                          fit_digest=sha256(packet).hexdigest(), title=p["title"], age=p["age"], year=approximate_year(p["age"]),
                          vent=vent["geometry"]["coordinates"], sites=p["sites"],
                          section_count=p["section_count"], packages=p.get("joint", {}).get("packages"),
                          km3=single_km3, opening=opening, opening_km3=opening_km3,
                          joint_km3=joint_km3, joint_kind=joint_kind,
                          grid=fits["prediction_digest"], digest=sha256(raw).hexdigest()))
        if volcanoes[slug]:
            index[-1]["volcano"] = volcanoes[slug]
    yield DOCS / "atlas-index.json", encode(dict(edition=2, events=index, world=terrain["world"], **atlas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check all tracked exports without writing")
    args = parser.parse_args()
    if not args.verify:
        check_publication_dates()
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
