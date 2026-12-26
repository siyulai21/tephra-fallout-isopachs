"""Aniakchak 1931, opening magmatic fall (T1). Retain the separate T2 case on hold."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks import aniakchak_1931_crosswalk as check
from benchmarks import aniakchak_1931_geodesy as geo
from benchmarks.aniakchak_1931_published import published
from benchmarks.european_airfall import ROOT, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files

SOURCE, AUDIT = geo.SOURCE, geo.AUDIT
SLUG = "aniakchak-1931-t1"
STEM = SLUG+"-nicholson-2003"
REPORTED = ROOT/"data"/"replay"/(STEM+"-reported.csv")
FITTING = ROOT/"data"/"replay"/(STEM+"-fitting.csv")
THESIS = "https://scholarworks.alaska.edu/uaf_grad_geosci/91"
DEFINITION = (
    "Aniakchak 1931, opening magmatic tephra fall T1, first observed eruption activity 1 May local. "
    "Complete local sections as identified in Nicholson (2003) Fig. 10 and Appendix A, preserving "
    "finite field ranges and treating the six mapped incomplete readings as minima. "
    "Exclude T2, later units, unassigned historical ash and reworked deposits."
)
MINIMA = {"46", "47", "52", "53", "62", "66"}
INTERVALS = {"10", "16", "30", "31", "39", "61", "AC-05"}
ASH_ONLY = {"66", "AC-02", "AC-03", "AC-04", "AC-05"}
EXCEPTIONS = {
    "3": ("unresolved_horizon", "Pre-1931 ground not found. No constraint on a buried T1."),
    "15": ("attribution_uncertain", "The 64.3 mm lithic statistic in the T1 isopleth study conflicts with the T2 log and blank T1 map marker."),
    "23": ("unresolved_horizon", "Fig. 10 blank. T2 over Doublet lava emplaced after T1 (§§4.1.3, 5.1)."),
    "24": ("unresolved_horizon", "Fig. 10 blank. Rim of a pit excavated during T2. The clay-rich soil base may be disturbed."),
    "25": ("unresolved_horizon", "Fig. 10 blank. T2 over Slag Heap lava emplaced after T1 (§§4.1.3, 5.1)."),
    "27": ("unresolved_horizon", "Fig. 10 blank. The small explosion rim and clayey base may postdate T1."),
    "41-BB": ("attribution_uncertain", "Undivided dacitic fall in the appendix. Fig. 11 assigns 29 cm to T2."),
    "79": ("attribution_uncertain", "Author questions this T1 assignment. Outwash and possible older pumice. Fig. 10 blank."),
}
T2_WARNINGS = {
    "1": "Map uses the excluded upper endpoint of a <1 cm component.",
    "2": "Map uses the excluded upper endpoint of a <1 mm component.",
    "3": "No basal soil. A 5 cm feature inside D adds no separate thickness.",
    "8": "67 is compatible with 82 total less ~15 T1. No separate depth for each T2 bed.",
    "15": "Map and T2 arithmetic include A. Contradictory use of a lithic in T1.",
    "22": "Pooled sample from several sites. No thickness.",
    "23": "Compare 17 cm on Doublet lava (§4.1.3). This surface cannot integrate early T2.",
    "24": "Compare 34 cm on Doublet rim (§4.1.3), outside the 28–30 sum.",
    "25": "Compare 29 cm on Slag Heap lava (§4.1.3), outside the 21.5–26 sum.",
    "27": "Compare 10 cm on Slag Heap explosion rim (§4.1.3).",
    "38": "The 4000 is approximate. Includes repeated bomb beds and possible agglutinate.",
    "44": "Use D as printed. Parts differ from total.",
    "47": "One cm of T2 in log. No T2 label.",
    "53": "The 6.8 matches this log but the Fig. 12 marker lies near 52.",
    "59": "Map value 10 exceeds printed component sum.",
    "66": "Map value 28 exceeds printed component sum.",
    "AC-01": "Map value 165 falls below printed component sum.",
    "NA02-7": "Appendix does not name the phase. Discontinuous black sand lenses.",
    "NA02-8": "Appendix does not name the phase. Gray ash.",
    "41-BB": "Undivided dacitic fall attributed to T2 by Fig. 11.",
}
# Only the T2 maps give these logs an explicit unit. Keep that distinction.
MAP_ONLY_T2 = {"NA02-7": "lenses=0.5-1", "NA02-8": "ash=1", "41-BB": "fall=29"}


def registry():
    title = "Aniakchak, 1931 T1"
    return dict(name=title, slug=SLUG,
                presentation=dict(title=title, age="May 1931",
                                  target="Opening magmatic fall, unit T1", age_source=THESIS),
                file=f"replay/{FITTING.name}", reported_file=f"replay/{REPORTED.name}",
                audit="audits/aniakchak-1931/provenance.json", audit_case="principal",
                archive_evidence="audits/aniakchak-1931/archive-sites.json")


def fmt(x):
    return "" if x is None else format(Decimal(x).normalize(), "f")


def summed(tokens):
    """Sum complete disjoint field components. Do not replace missing layers by zero."""
    lower = upper = Decimal(0)
    names = set()
    tags = []
    for token in tokens.split():
        name, value = token.split("=")
        if not name or name in names:
            raise ValueError(f"Duplicated component in {tokens}")
        names.add(name)
        if value == "?":
            if len(tokens.split()) != 1:
                raise ValueError("Reassess unresolved thickness")
            return None, None, "unknown"
        match = re.fullmatch(r"([<~]?)(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?(mm)?", value)
        if not match or (match[1] and match[3]):
            raise ValueError(f"Unknown component syntax {token}")
        factor = Decimal(".1" if match[4] else "1")
        a, b = Decimal(match[2])*factor, Decimal(match[3] or match[2])*factor
        if a > b or b <= 0:
            raise ValueError(token)
        if match[1] == "<":
            a = Decimal(0)
            tags.append("open upper")
        if match[1] == "~":
            tags.append("approximate")
        lower += a
        upper += b
    if not names:
        return None, None, ""
    return lower, upper, " ".join(tags)


def t2_ledger(survey, marks, plates, points):
    for k, s in survey.items():
        panel = "11" if k in marks["11"] else "12" if k in marks["12"] else ""
        m = marks[panel][k] if panel else {}
        source = s["T2_cm"] or MAP_ONLY_T2.get(k, "")
        if not source and not m:
            continue
        a, b, tag = summed(source)
        label = m.get("label", "")
        relation = "no label" if not label else "unknown component sum"
        if label and a is not None:
            h = Decimal(label)
            if h == b and tag == "open upper":
                relation = "open endpoint"
            elif a <= h <= b:
                relation = "within printed endpoints"
            else:
                relation = "outside printed endpoints"
        if relation != "within printed endpoints" and k not in T2_WARNINGS:
            raise ValueError(f"Unreviewed T2 discrepancy at {k}")
        nearest = delta = ""
        if m:
            xy = plates[panel].point(m)
            d, nearest = min((geo.distance(xy, q), site) for site, q in points.items())
            delta = f"{d:.1f}"
        yield dict(site=k, page=s["page"], assignment="map only" if k in MAP_ONLY_T2 else "Appendix A",
                   components=source, lower_cm=fmt(a), upper_cm=fmt(b), qualifier=tag,
                   panel=panel, label_cm=label, symbol=m.get("symbol", ""), arithmetic=relation,
                   nearest_to_marker=nearest, nearest_distance_m=delta, issue=T2_WARNINGS.get(k, ""))


def nonquantitative(r, k, mark, s):
    if k in ("54", "55"):
        hold(r, "", "Number explicitly skipped. No field site.")
    elif k in EXCEPTIONS:
        reading, comment = EXCEPTIONS[k]
        hold(r, reading, comment)
    elif k == "50":
        hold(r, "inspected_no_bed", "Explicit no tephra found, p. 140. Detection threshold unknown.")
    elif mark:
        if mark["symbol"] != "nonfind":
            raise ValueError(k)
        hold(r, "inspected_no_bed", "T1 not found according to Fig. 10. No calibrated depth threshold. "+s["section"])
    elif k in ("NA02-10C", "NA02-10D", "NA02-10E"):
        hold(r, "attribution_uncertain", "No separable T1 thickness. "+s["section"])
    elif k.startswith("NA02-") and k not in ("NA02-10A", "NA02-10B"):
        hold(r, "unresolved_horizon", "No documented T1 correlation or search threshold. "+s["section"])
    elif s["T2_cm"]:
        hold(r, "unresolved_horizon", "Other unit only. No explicit T1 finding. "+s["section"])
    else:
        hold(r, "unsurveyed", "No documented T1 bed search at this sample. "+s["section"])


def site_record(k, s, mark, point):
    a, b, qualifier = summed(s["T1_cm"])
    x, y = [f"{n:.8f}" for n in point] if point else ("", "")
    label = mark.get("label", "")
    pages = "pp. " if "-" in s["page"] else "p. "
    ref = f"Nicholson (2003), Appendix A {pages}{s['page']}, site {k}"
    if mark:
        ref += ", Fig. 10 p. 26"
    if k in geo.CORRECTIONS and geo.coord_source(k) != "field register":
        ref += ". "+geo.coord_source(k)
    raw = fmt(a) if a == b else f"{fmt(a)}-{fmt(b)}"
    if qualifier == "approximate":
        raw = "~"+raw
    r = record("N03-"+k, "Site "+k, x, y, raw, "secure" if label or k == "50" else "reviewed", ref, s["section"])
    if not label:
        if a is not None and k != "79":
            raise ValueError("T1 log lacks mapped value")
        nonquantitative(r, k, mark, s)
    else:
        if a is None or not a <= Decimal(label) <= b or qualifier not in ("", "approximate"):
            raise ValueError(f"Fig. 10 and section disagree at {k}")
        if (k in MINIMA) != (mark["symbol"] == "minimum") or mark["symbol"] not in ("minimum", "complete"):
            raise ValueError(f"Reassess symbol {k}")
        if k in MINIMA:
            if k == "62":
                reason = ("Local A spans 0–2 cm. Use the author's mapped statistic of 1 cm, "
                          "underlined as an incomplete unit and therefore a minimum (§3.7). "
                          "A required alternative omits this site.")
            else:
                reason = "Fig. 10 underlined. Incomplete unit retained as a minimum under §3.7."
            accept(r, "lower_limit", label, reason)
        elif a == b:
            reason = "Fig. 10 complete. Appendix A disjoint component sum."
            if qualifier == "approximate":
                reason += " Approximately 15 cm in the log."
            if k == "45":
                reason += " Bed over ice. Preservation-sensitive."
            accept(r, "measurement", fmt(a), reason)
        else:
            if k not in INTERVALS or a <= 0:
                raise ValueError(f"Reassess bracket at {k}")
            accept(r, "interval", fmt(a), "Fig. 10 complete. Preserve Appendix A endpoints instead of the single map label.", fmt(b))
        if k in ("39", "44"):
            r["decision"] += " Basal contact not described."
        if k in ASH_ONLY:
            r["decision"] += " Retain reported T1 correlation of an ash-only bed."
    ledger = dict(site=k, page=s["page"], components=s["T1_cm"], lower_cm=fmt(a), upper_cm=fmt(b),
                  qualifier=qualifier, map_statistic_cm=label, map_symbol=mark.get("symbol", ""),
                  fitted_kind=r["kind"], fitted_value_cm=r["value_cm"], fitted_upper_cm=r["upper_cm"],
                  reading=r["reading"], reason=r["decision"])
    return r, ledger


def other_reports():
    for item in read_csv(SOURCE/"outside.csv"):
        src, k = item["source"], item["site"]
        if src == "PR126A":
            row, = [r for r in read_csv(check.CHECKS/"pr126-survey.csv")
                    if r["appendix"] == "A" and r["stationid"] == k and item["row"] in r["row_numbers"].split()]
            citation = "Browne et al. (2022) PR126"
        elif src == "PP1810B":
            row, = [r for r in read_csv(check.CHECKS/"pp1810-b1.csv")
                    if r["sampleid"] == k and r["worksheet_row"] == item["row"]]
            citation = "Bacon et al. (2014) PP1810"
        else:
            raise ValueError(src)
        record_id = src+"-"+item["row"]
        r = record(record_id, k, row["long_nad83"], row["lat_nad83"], item["reported_cm"],
                   "unresolved", f"{citation} row {item['row']}, {item['evidence']}", item["note"])
        hold(r, item["reading"], "No isolated T1 reading. "+item["note"])
        yield r


def positions(survey, points):
    for k, s in survey.items():
        if k not in points:
            continue
        x, y = points[k]
        yield dict(site=k, page=s["page"], recorder=geo.surveyor(k), source=geo.coord_source(k),
                   raw_lon=s["longitude"], raw_lat=s["latitude"], adopted_lon=f"{x:.8f}", adopted_lat=f"{y:.8f}",
                   displacement_m=f"{geo.distance(geo.raw(s), (x, y)):.2f}", field_elevation_m=s["elevation_m"],
                   decision=geo.CORRECTIONS.get(k, ""))


def reader_check(marks):
    picks = read_csv(SOURCE/"first-passes.csv")
    for reader in ("first", "independent"):
        group = [r for r in picks if r["reader"] == reader]
        numbered = {r["resolved_site"]: r for r in group if r["cm"]}
        if set(numbered) != {k for k, m in marks.items() if m["label"]} or len(numbered) != 37:
            raise ValueError("Unreconciled Fig. 10 values")
        for item in group:
            m = marks[item["resolved_site"]]
            if item["cm"] != m["label"] or (item["status"] == "minimum") != (m["symbol"] == "minimum"):
                raise ValueError(f"Check first-pass reading {reader} {item['pick']}")


def review():
    survey, marks, plates = geo.sections(), geo.marks(), geo.plates()
    reader_check(marks["10"])
    points = geo.positions(survey, marks, plates)
    vent = geo.vent_audit(points, plates)
    primary = tuple(vent["accepted_lonlat"])
    rows, t1 = zip(*(site_record(k, s, marks["10"].get(k, {}), points.get(k)) for k, s in survey.items()))
    accepted = {row["site"] for row in t1 if row["fitted_kind"]}
    if Counter(r["kind"] for r in rows if r["kind"]) != {"measurement": 24, "interval": 7, "lower_limit": 6}:
        raise ValueError("Consequence of register change needs scientific review")
    rows = list(rows) + list(other_reports())
    files = publication_files("aniakchak-1931", primary, DEFINITION, rows, REPORTED, FITTING, source_dir=SOURCE)
    files.update({AUDIT/"positions.csv": geo.table(positions(survey, points)), AUDIT/"T1.csv": geo.table(t1),
                  AUDIT/"T2.csv": geo.table(t2_ledger(survey, marks, plates, points))})
    files.update(check.build(survey, marks, plates, points, accepted, vent))
    files.update(published())
    receipt = json.loads(files[AUDIT/"provenance.json"])
    receipt["source_sha256"] = source_hashes()
    receipt["T2_status"] = "held separately, no phase-pure thickness series"
    receipt["historical_reports"] = "unassigned, excluded"
    files[AUDIT/"provenance.json"] = json_bytes(receipt)
    return files, rows, marks, points, vent


def source_hashes():
    return {p.relative_to(SOURCE).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(SOURCE.rglob("*")) if p.is_file() and p.name != "files.csv" and p.suffix != ".md"}


def verify_sources():
    inventory = read_csv(SOURCE/"files.csv")
    if len(inventory) != len(source_hashes()) or {r["file"]: r["sha256"] for r in inventory} != source_hashes():
        raise ValueError("Source files changed. Review upstream receipts and local data.")


def build(output=None):
    from benchmarks.aniakchak_1931_design import compile_plan
    verify_sources()
    files, rows, marks, points, vent = review()
    return compile_plan(files, rows, marks, points, vent, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare registered table and audit bytes")
    parser.add_argument("--registry-out", type=Path, help="Optional separate proposed catalog entry")
    parser.add_argument("--sensitivity-dir", type=Path, help="Also materialize prespecified scenarios")
    args = parser.parse_args()
    files = build(args.sensitivity_dir)
    for path, data in files.items():
        if args.verify:
            if path.read_bytes() != data:
                raise SystemExit(f"Review changed bytes at {path.relative_to(ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if args.registry_out:
        args.registry_out.parent.mkdir(parents=True, exist_ok=True)
        args.registry_out.write_bytes(json_bytes(registry()))
    print(SLUG, sha256(files[FITTING]).hexdigest())


if __name__ == "__main__":
    main()
