"""Frozen, signed-partition comparison against untuned local controls.

Read comparisons/wrapped-angular-covariance/idw-control/PROTOCOL.md first.
The original 29 cases are authenticated independently of later releases.
Additional releases use the identical program and a separate output directory.
No wrapped posterior, tuning pass or inferred construction of train sets.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
from statistics import fmean, median
import subprocess

import numpy as np
from pyproj import Geod
import shapely

from benchmarks.wrapped_angular.field_validation import input_kinds
from src.Laea import make_laea_transform

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "comparisons/wrapped-angular-covariance/idw-control"
COMMIT = "61df518fd05b28c0ea04cea0beaa04af0586c3d4"
FREEZE = "ccf1e27d171cd5e1400c26be02f734cd8d785d2a"
PROTOCOL = "51c7d717c37f697e882395b907e17479f2b828c9689a7aa72b68ef291e965114"
PIN = "332d667f0f1356664d341924b6566d089052cd38a5354d1486dfe90087238ff4"
FILES = ("report.json", "partitions.json", "heldout.csv.gz")
SIGNALS = ("measured", "minimum", "upper", "interval")
SLOTS = dict(geographic=4, quadrants=4, distal=1)
POLICIES = ("fitted", "measured")
METHODS = ("bed", "arithmetic", "geometric", "constant", "primary")
SCALES = ("log_abs", "log_bias", "cm_abs", "over_twice", "below_half")
EPS_M = 1e-6
GEOD = Geod(ellps="WGS84")


def digest(data):
    return sha256(data).hexdigest()


def serialize(obj):
    return (json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+"\n").encode()


def csv_bytes(records):
    if not records:
        raise ValueError("No rows to write")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for row in records:
        if row.keys() != records[0].keys():
            raise ValueError("Changed output columns")
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue().encode()


def compressed(raw):
    stream = io.BytesIO()
    with gzip.GzipFile(mode="wb", fileobj=stream, mtime=0, filename="") as z:
        z.write(raw)
    return stream.getvalue()


def read_source(root, relative, expected=None):
    """Try the matching working file, historical copy, then original Git object."""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Source must be inside the repository")
    if expected:
        historical = BASE / "baseline" / path
        # The 26-site packet also supplies the fold-independence example.
        if (path.parent == Path("eruptions/tambora/results/wrapped-angular-covariance")
                and path.name in FILES):
            historical = ROOT / "data/audits/tambora-1815/legacy" / path.name
        for local in (root / path, historical):
            if local.is_file():
                current = local.read_bytes()
                if digest(current) == expected:
                    return current
    archived = subprocess.check_output(["git", "cat-file", "blob", f"{COMMIT}:{path.as_posix()}"], cwd=root)
    if expected and digest(archived) != expected:
        raise ValueError(f"Different source bytes at {relative}")
    return archived


def case_paths(entry):
    slug = entry["slug"]
    folder = Path("eruptions") / slug / "results/wrapped-angular-covariance"
    return {"input": str(Path("data") / entry["file"]), **{k: str(folder / k) for k in FILES}}


def pin(root=ROOT):
    registry = read_source(root, "data/datasets.json")
    cases = {}
    for entry in sorted(json.loads(registry)["datasets"], key=lambda r: r["slug"]):
        cases[entry["slug"]] = {
            k: dict(path=p, sha256=digest(read_source(root, p))) for k, p in case_paths(entry).items()}
    if len(cases) != 29:
        raise ValueError("Unexpected original catalogue")
    return serialize(dict(commit=COMMIT, protocol_commit=FREEZE, protocol_sha256=PROTOCOL,
                          registry_sha256=digest(registry), cases=cases))


def pinned_cases(root=ROOT):
    raw = (BASE / "manifest.json").read_bytes()
    if digest(raw) != PIN or digest((BASE / "PROTOCOL.md").read_bytes()) != PROTOCOL:
        raise ValueError("Unexpected frozen catalogue or protocol")
    frozen = json.loads(raw)
    registry = json.loads(read_source(root, "data/datasets.json", frozen["registry_sha256"]))
    paths = {r["slug"]: case_paths(r) for r in registry["datasets"]}
    if len(paths) != 29 or paths.keys() != frozen["cases"].keys():
        raise ValueError("Incomplete case list")
    for slug, sources in frozen["cases"].items():
        if paths[slug] != {key: r["path"] for key, r in sources.items()}:
            raise ValueError(f"Unexpected paths for {slug}")
        yield slug, {key: read_source(root, r["path"], r["sha256"]) for key, r in sources.items()}


def published(slug, root=ROOT):
    """Locate a later signed case by current registry slug, including changed releases."""
    registry = json.loads((root / "data/datasets.json").read_text())
    entries = [r for r in registry["datasets"] if r["slug"] == slug]
    if len(entries) != 1:
        raise ValueError(f"Require one registered dataset for {slug}")
    paths = case_paths(entries[0])
    return release(slug, root / paths["input"], (root / paths["report.json"]).parent)


def release(slug, input_path, folder):
    if not re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", slug):
        raise ValueError("Unexpected slug")
    raw = {"input": input_path.read_bytes(), **{k: (folder / k).read_bytes() for k in FILES}}
    return slug, raw


@dataclass(frozen=True)
class Site:
    row_id: int
    code: str
    kind: str
    lon: float
    lat: float
    depth: float | None


def canonical(lon, lat):
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("Invalid geographic position")
    if abs(lat) == 90:
        lon = 0.
    elif lon == 180:
        lon = -180.
    return lon, lat


def parse_sites(raw):
    labels = input_kinds(raw)
    rows = {}
    n = 0
    for n, r in enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))), 1):
        if n+1 not in labels:
            continue
        tag, floor = labels[n+1]
        kind = ("minimum" if floor else "measured") if tag == "point" else tag
        depth = float(r["Thickness"]) if tag == "point" else None
        if depth is not None and not (0 < depth < math.inf):
            raise ValueError("Invalid training depth")
        rows[n+1] = Site(n+1, (r.get("EvidenceID") or "").strip(), kind,
                         *canonical(float(r["Lon"]), float(r["Lat"])), depth)
    return rows, n-len(rows)


def verify_source(slug, raw):
    report = json.loads(raw["report.json"])
    if digest(raw["input"]) != report["input_sha256"]:
        raise ValueError(f"{slug} input mismatch")
    for name in FILES[1:]:
        if digest(raw[name]) != report["artifacts_sha256"][name]:
            raise ValueError(f"{slug} {name} mismatch")
    rows, pseudo = parse_sites(raw["input"])
    kinds = Counter(r.kind for r in rows.values())
    expected = dict(sites=len(rows), measured=kinds["measured"], at_reported_minimum=kinds["minimum"],
                    upper=kinds["upper"], interval=kinds["interval"])
    if any(report["observations"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"{slug} observation policy mismatch")
    splits = json.loads(raw["partitions.json"])
    allowed = {f"{design}-{fold}" for design, num in SLOTS.items() for fold in range(num)}
    if not set(splits) <= allowed:
        raise ValueError(f"{slug} unknown partitions")
    wanted, seen, forecasts = {}, set(), {}
    for key, block in splits.items():
        train, test = block["train"], block["test"]
        if (len(set(train)) != len(train) or len(set(test)) != len(test) or set(train) & set(test)
                or not (set(train) | set(test)) <= set(rows)
                or train != block["fit"]["training_rows"]):
            raise ValueError(f"{slug} inconsistent train and test IDs at {key}")
        design = key.split("-")[0]
        for idx in test:
            if (design, idx) in seen:
                raise ValueError(f"{slug} duplicate test ID in {design}")
            seen.add((design, idx))
            wanted[key, idx] = "point" if rows[idx].kind in ("measured", "minimum") else rows[idx].kind
    archive = gzip.decompress(raw["heldout.csv.gz"]).decode("utf-8-sig")
    for r in csv.DictReader(io.StringIO(archive)):
        key = (f"{r['design']}-{int(r['fold'])}", int(r["row_id"]))
        if key in forecasts or r["kind"] != wanted.get(key):
            raise ValueError(f"{slug} unrecognised or duplicate forecast at {key}")
        forecasts[key] = r
    return rows, pseudo, report, splits, forecasts


def numerical_status(detail, archived):
    """Disclose a failed check even when a finite prediction is available."""
    try:
        receipts = detail["corrections"]
        evidence = [float(x["log_evidence_correction"]) for x in receipts]
        values = dict(screen_retained=float(detail["screen_mass_retained"]),
                      max_ep_residual=float(detail["max_ep_residual"]),
                      min_relative_ess=min(float(x["relative_ess"]) for x in receipts),
                      log_evidence_scramble_range=max(evidence)-min(evidence))
        if any(not math.isfinite(x) for x in [*values.values(), *evidence]):
            raise ValueError
        mismatch = any(not math.isclose(v, archived[k], abs_tol=1e-12, rel_tol=1e-10)
                       for k, v in values.items())
        if mismatch or type(archived["passed"]) is not bool:
            return "unverified", "check_disagreement", values
    except (KeyError, TypeError, OverflowError, ValueError):
        return "unverified", "missing_or_invalid_check", {}
    reasons = []
    if values["screen_retained"] < .99998:
        reasons.append("screen_retained")
    if values["max_ep_residual"] >= 3e-6:
        reasons.append("ep_residual")
    if values["min_relative_ess"] < .1:
        reasons.append("relative_ess")
    if values["log_evidence_scramble_range"] >= .1:
        reasons.append("evidence_range")
    if bool(reasons) == archived["passed"]:
        reasons.append("pass_flag_disagreement")
        return "unverified", "+".join(reasons), values
    return ("failed" if reasons else "passed"), "+".join(reasons), values


def hull_test(transform, locations, targets):
    """The convex hull of one or two distinct points is a point or a segment."""
    a = np.column_stack(transform.transform(*locations.T))
    b = np.column_stack(transform.transform(*targets.T))
    if not np.isfinite(a).all():
        return ["undefined"] * len(b)
    hull = shapely.convex_hull(shapely.MultiPoint(a))
    inside = np.isfinite(b).all(axis=1)
    flags = np.full(len(b), "undefined", dtype="<U9")
    if inside.any():
        distances_km = shapely.distance(hull, shapely.points(b[inside]))
        flags[inside] = np.where(distances_km <= EPS_M / 1000., "inside", "outside")
    return flags.tolist()


def distances(point, targets):
    return GEOD.inv(np.full(len(targets), point[0]), np.full(len(targets), point[1]), *targets.T)[2]


def support_rows(training, targets, vent, transform):
    """Two distinct-location means with identical geographic support."""
    groups = defaultdict(list)
    for site in training:
        if site.depth is None or not (0. < site.depth < math.inf):
            raise ValueError("A control cannot use a censored or invalid depth")
        groups[canonical(site.lon, site.lat)].append(site.depth)
    xy = np.array([canonical(r.lon, r.lat) for r in targets]).reshape(-1, 2)
    radii = distances(vent, xy)
    default = dict(locations=len(groups), neighbours=0, extra_ties=0, zero_distance=False,
                   nearest_m=None, last_m=None, effective_k=None, radial="undefined", hull="undefined",
                   arithmetic_cm=None, geometric_cm=None, constant_cm=None)
    result = [dict(radius_m=float(radius), **default) for radius in radii]
    if not groups or not len(targets):
        return result
    coordinates = sorted(groups)
    points = np.array(coordinates)
    # Scaling avoids overflow in the arithmetic means. The log calculation
    # averages among coordinate means, without multiplying influence by repeats.
    values = [groups[k] for k in coordinates]
    arith = np.array([max(g)*fmean(v/max(g) for v in g) for g in values])
    logs = np.array([fmean(math.log(v) for v in g) for g in values])
    constant = math.exp(float(np.median(logs)))
    train_radius = distances(vent, points)
    low, high = train_radius.min(), train_radius.max()
    hull = hull_test(transform, points, xy)
    k = min(15, len(points))
    for index, target in enumerate(xy):
        d = distances(target, points)
        if not np.isfinite(d).all() or (d < 0.).any():
            raise ValueError("Failed geodesic distance")
        coincident = d == 0.
        if coincident.any():
            selected = coincident
            raw = np.ones(int(selected.sum()))
        else:
            boundary = np.partition(d, k-1)[k-1]
            selected = d <= boundary + EPS_M
            raw = (d.min()/d[selected])**2
        weights = raw / raw.sum()
        radius = radii[index]
        radial = "below" if radius < low-EPS_M else ("beyond" if radius > high+EPS_M else "inside")
        a, g = arith[selected], logs[selected]
        a_mean = a.max() * np.sum(weights * (a/a.max()))
        g_mean = np.dot(weights, g)
        # Guard the ends of the floating-point range against 1-ulp weight sums.
        arithmetic = float(np.clip(a_mean, a.min(), a.max()))
        geometric = math.exp(float(np.clip(g_mean, g.min(), g.max())))
        result[index].update(neighbours=int(selected.sum()), extra_ties=max(0, int(selected.sum())-k),
                             zero_distance=bool(coincident.any()), nearest_m=float(d.min()),
                             last_m=float(d[selected].max()), effective_k=float(1 / np.dot(weights, weights)),
                             radial=radial, hull=hull[index], arithmetic_cm=arithmetic,
                             geometric_cm=geometric, constant_cm=constant)
    return result


def forecast(row):
    if row is None:
        return None, None, "forecast_missing"
    try:
        pri, bed = float(row["primary_median_cm"]), float(row["bed_median_cm"])
    except (KeyError, ValueError, TypeError):
        return None, None, "forecast_unreadable"
    bad = [name for name, val in (("primary", pri), ("bed", bed)) if not 0. < val < math.inf]
    return pri, bed, ("invalid_" + "_".join(bad)) if bad else ""


def checks_by_slot(report, design, k, block):
    group = report["validation"].get(design, {})
    evidence = [r for r in group.get("folds", []) if r["fold"] == k]
    if len(evidence) > 1 or (evidence and (not block or evidence[0]["sites"] != len(block["test"]))):
        raise ValueError(f"Receipt/split disagreement at {design}-{k}")
    all_site = report["regional_numerics"].get("passed")
    overall = group.get("all_folds_passed")
    if block is None:
        status, reason, values = "absent", "slot_not_archived", {}
    elif not block["train"] or not block["test"]:
        status, reason, values = "empty", "empty_train_or_test", {}
    else:
        saved = evidence[0].get("checks", {}) if evidence else {}
        status, reason, values = numerical_status(block["fit"], saved)
    keys = ("screen_retained", "max_ep_residual", "min_relative_ess", "log_evidence_scramble_range")
    return dict(status=status, reason=reason, design_passed=overall, all_site_passed=all_site,
                **{k: values.get(k) for k in keys})


def score_case(slug, raw):
    rows, pseudo, report, splits, archive = verify_source(slug, raw)
    vent = canonical(*report["vent_lonlat"])
    forward = make_laea_transform(*vent)[0]
    slots, pairs = [], []
    for design, maximum in SLOTS.items():
        for k in range(maximum):
            key = f"{design}-{k}"
            block = splits.get(key)
            flags = checks_by_slot(report, design, k, block)
            training = [rows[i] for i in block["train"]] if block else []
            test = [rows[i] for i in block["test"]] if block else []
            actual = [s for s in test if s.kind == "measured"]
            sizes = {}
            for source, items in (("train", training), ("test", test)):
                grouped = Counter(s.kind for s in items)
                sizes[source] = len(items)
                sizes.update({source+"_"+tag: grouped[tag] for tag in SIGNALS})
            scores = {r.row_id: forecast(archive.get((key, r.row_id))) for r in test}
            issues = Counter(x[2] for x in scores.values() if x[2])
            kind = dict(slug=slug, design=design, fold=k)
            row = dict(**kind, **flags, input_rows=len(rows), pseudo_skipped=pseudo, **sizes,
                       masked=len(rows)-len(training)-len(test) if block else None,
                       bad_forecasts=sum(issues.values()), problems="|".join(f"{q}={v}" for q,v in sorted(issues.items())))
            for policy in POLICIES:
                candidates = [s for s in training if s.kind == "measured" or
                              (s.kind == "minimum" and policy == "fitted")]
                locations = len({(s.lon, s.lat) for s in candidates})
                row[policy+"_locations"] = locations
                row[policy+"_repeats"] = len(candidates)-locations
                row[policy+"_train_omitted"] = len(training)-len(candidates)
                row[policy+"_usable"] = 0
                for station, support in zip(actual, support_rows(candidates, actual, vent, forward), strict=True):
                    pri, bed, failure = scores[station.row_id]
                    if not locations:
                        failure = "+".join(filter(None, [failure, "no_training_points"]))
                    elif not all(0 < support[v+"_cm"] < math.inf for v in ("arithmetic", "geometric", "constant")):
                        failure = "+".join(filter(None, [failure, "invalid_control"]))
                    row[policy+"_usable"] += int(not failure)
                    pairs.append(dict(**kind, row_id=station.row_id, code=station.code,
                                      measured_cm=station.depth, policy=policy, status=flags["status"],
                                      invalid=failure, bed_cm=bed, primary_cm=pri, **support))
            slots.append(row)
    return slots, pairs


def metrics(row):
    """Signed positive differences in absolute log loss favour the control."""
    z = row["measured_cm"]
    values = {}
    for label in METHODS:
        p = row[label+"_cm"]
        delta = math.log(p)-math.log(z)
        components = (abs(delta), delta, abs(p-z), int(p > 2*z), int(p < .5*z))
        values.update({f"{label}_{key}": v for key, v in zip(SCALES, components, strict=True)})
    for label in METHODS[1:]:
        values["bed_minus_"+label] = values["bed_log_abs"]-values[label+"_log_abs"]
    return values


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def average(rows):
    return {k: fmean(r[k] for r in rows) for k in rows[0]}


def summarise(selected, *, clean):
    """Nested means over eligible observations within a fold, folds and then cases."""
    by_case = grouped(selected, "slug")
    cases = []
    counted = 0
    used = 0
    for records in by_case.values():
        blocks = []
        for stations in grouped(records, "fold").values():
            good = [r for r in stations if not r["invalid"] and (not clean or r["status"] == "passed")]
            if good:
                blocks.append(average([r["_metrics"] for r in good]))
                counted += len(good)
        if blocks:
            cases.append(average(blocks))
            used += len(blocks)
    out = dict(targets=len(selected), paired=counted, folds=used, represented=len(by_case), cases=len(cases))
    for name in METHODS[1:]:
        delta = [r["bed_minus_"+name] for r in cases]
        out["positive_"+name] = sum(v > 0 for v in delta)
        out["negative_"+name] = sum(v < 0 for v in delta)
        out["tie_"+name] = sum(v == 0 for v in delta)
        out["median_delta_"+name] = median(delta) if delta else None
    estimates = average(cases) if cases else {k: None for k in metrics(
        {"measured_cm": 1., **{m+"_cm": 1. for m in METHODS}})}
    return dict(**out, **estimates)


def strata(samples, slug):
    yield "all", samples
    for side in ("inside", "outside", "undefined"):
        yield "hull_"+side, [r for r in samples if r["hull"] == side]
    for side in ("beyond", "inside", "below", "undefined"):
        yield "radial_"+side, [r for r in samples if r["radial"] == side]
    yield "less_than_15", [r for r in samples if r["locations"] < 15]
    yield "at_least_15", [r for r in samples if r["locations"] >= 15]
    if slug == "tajogaite-2021":
        for lower, upper, group in ((0, 1, "0_1"), (1, 3, "1_3"), (3, 10, "3_10"), (10, math.inf, "10_plus")):
            yield "km_"+group, [r for r in samples if lower*1000 <= r["radius_m"] < upper*1000]
        for label, prefix in (("Shatto", "S"), ("Bonadonna", "LP")):
            yield label, [r for r in samples if r["code"].startswith(prefix)]


def summarise_all(slots, pairs):
    """Emit both the clean and all-finite views, even if their numerical values agree."""
    for row in pairs:
        if not row["invalid"]:
            row["_metrics"] = metrics(row)
    summary = []
    details = []
    support = []
    slugs = sorted({r["slug"] for r in slots})
    pool = defaultdict(list)
    for r in pairs:
        pool[r["design"], r["policy"]].append(r)
    for design in SLOTS:
        for policy in POLICIES:
            rows = pool[design, policy]
            by_case = grouped(rows, "slug")
            for slug in [*slugs, "all"]:
                eligible = rows if slug == "all" else by_case[slug]
                scope = dict(slug=slug, design=design, policy=policy)
                for clean in (True, False):
                    label = "clean" if clean else "all_finite"
                    summary.append(dict(**scope, scope=label, **summarise(eligible, clean=clean)))
                    if slug in ("all", "tajogaite-2021"):
                        for name, subset in strata(eligible, slug):
                            support.append(dict(**scope, scope=label, subset=name, **summarise(subset, clean=clean)))
                if slug != "all":
                    for fold, observations in grouped(eligible, "fold").items():
                        details.append(dict(**scope, fold=fold, status=observations[0]["status"],
                                            **summarise(observations, clean=False)))
    for row in pairs:
        row.pop("_metrics", None)
    return summary, details, support


def render(cases, original):
    """Keep provenance and failures distinct from successful paired estimates."""
    slots, pairs, sources = [], [], {}
    for slug, raw in cases:
        if slug in sources or slug == "all":
            raise ValueError(f"Duplicate or reserved case {slug}")
        sources[slug] = {k: digest(raw[k]) for k in ("input", *FILES)}
        try:
            blocks, records = score_case(slug, raw)
        except Exception as exc:
            raise ValueError(f"{slug} could not be scored. {exc}") from exc
        slots.extend(blocks)
        pairs.extend(records)
    if not slots or not pairs:
        raise ValueError("No folds or observations in comparison")
    totals = dict(cases=len(sources), archived_folds=sum(r["status"] != "absent" for r in slots),
                  heldout=sum(r["test"] for r in slots), measured=sum(r["test_measured"] for r in slots))
    if original and list(totals.values()) != [29, 245, 8252, 5818]:
        raise ValueError(f"Original population changed: {totals}")
    if len(pairs) != totals["measured"] * len(POLICIES):
        raise ValueError("Incorrect pair accounting")
    summary, detail, support = summarise_all(slots, pairs)
    outputs = {"folds.csv": csv_bytes(slots), "pairs.csv.gz": compressed(csv_bytes(pairs)),
               "scores.csv": csv_bytes(summary), "fold-scores.csv": csv_bytes(detail),
               "support.csv": csv_bytes(support)}
    decompressed = {k: digest(gzip.decompress(v) if k.endswith(".gz") else v) for k, v in outputs.items()}
    receipt = dict(protocol_sha256=PROTOCOL, original_edition=original, population=totals,
                   status_counts=dict(Counter(r["status"] for r in slots)),
                   invalid_pairs_by_policy={k: sum(bool(r["invalid"]) for r in pairs if r["policy"] == k)
                                            for k in POLICIES},
                   uncompressed_sha256=decompressed, source_manifest_sha256=PIN if original else None)
    if not original:
        receipt["additional_cases"] = sources
    outputs["receipt.json"] = serialize(receipt)
    return outputs


def store(folder, files, verify):
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        path = folder / name
        if verify:
            old = path.read_bytes()
            if name.endswith(".gz"):
                old, source = gzip.decompress(old), gzip.decompress(source)
            if old != source:
                raise ValueError(f"Changed report: {name}")
        else:
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(source)
            temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify retained sources and output")
    parser.add_argument("--write", action="store_true", help="Write the complete comparison")
    later = parser.add_mutually_exclusive_group()
    later.add_argument("--published", metavar="SLUG", help="Separately score a later signed release by registry slug")
    later.add_argument("--additional", nargs=3, metavar=("SLUG", "INPUT", "FOLDER"),
                        help="One separately labelled case or revision. Never pooled with the original 29.")
    parser.add_argument("--check-pin", action="store_true", help="Also verify against the original Git blobs")
    parser.add_argument("--failure-log", type=Path, default=ROOT / "results/idw-control/failure.json")
    args = parser.parse_args()
    if args.verify == args.write:
        parser.error("Choose --verify or --write")
    folder = BASE
    try:
        if digest((BASE / "PROTOCOL.md").read_bytes()) != PROTOCOL:
            raise ValueError("Review the signed protocol")
        if args.check_pin and digest(pin()) != PIN:
            raise ValueError("Pinned source list differs from Git")
        if args.additional or args.published:
            if args.published:
                one = published(args.published)
                slug = args.published
            else:
                slug, path, location = args.additional
                one = release(slug, Path(path), Path(location))
            # Separate revisions of the same eruption may use identical field rows.
            edition = digest(serialize({k: digest(v) for k, v in one[1].items()}))[:12]
            folder = BASE / "additional" / (slug + "-" + edition)
            files = render([one], False)
        else:
            files = render(pinned_cases(), True)
        store(folder, files, args.verify)
    except Exception as exc:
        args.failure_log.parent.mkdir(parents=True, exist_ok=True)
        args.failure_log.write_bytes(serialize(dict(protocol=PROTOCOL, original=not (args.additional or args.published),
                                                 error=str(exc))))
        raise
    print(folder)
    print(json.loads(files["receipt.json"])["population"])


if __name__ == "__main__":
    main()
