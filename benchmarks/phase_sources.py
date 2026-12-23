"""Index fitting targets, serialize field sections and check archived phase evidence."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "comparisons/phase-fields/sources"
MAZAMA = DATA / "audits/Mazama"
PIN = DATA / "audits/Pinatubo-1991"
SOURCE = DATA / "sources/pinatubo-1991"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(table, key):
    items = {r[key]: r for r in table}
    if len(items) != len(table) or not all(items):
        raise ValueError(f"Duplicate or empty {key}")
    return items


def phase_row(evidence, section, site, lon, lat, vent, phases, cm, reference, *,
              kind="measurement", upper=None, scope="single_phase", attribution="certain"):
    """Preserve the qualifier for the named bed or package, independently of event coverage."""
    completeness = {"measurement": "complete", "interval": "range",
                    "upper_limit": "upper_limit", "lower_limit": "minimum"}[kind]
    high = float(upper) if upper is not None else float("inf")
    if (kind == "interval") != (upper is not None) or not 0 < float(cm) < high:
        raise ValueError(f"Check phase thickness or endpoints for {evidence}")
    return dict(EvidenceID=evidence, SectionID=section, Site=site, Lon=lon, Lat=lat,
                Thickness=cm if kind == "measurement" else "",
                **{"Vent Lon": vent[0], "Vent Lat": vent[1]}, Kind=kind,
                Limit_cm=cm if kind.endswith("_limit") else "",
                Lower_cm=cm if kind == "interval" else "", Upper_cm=upper or "",
                Phases=phases, SequenceScope=scope, PhaseAttribution=attribution,
                ThicknessCompleteness=completeness, Reference=reference)


def reported_bed(row, vent, reference, phases="undifferentiated", *, attribution=None, scope=None):
    """Carry a source constraint once. A named partial bed cannot default to a total."""
    if scope is None:
        scope = {"ALL": "cumulative_all", "undifferentiated": "undifferentiated_distal"}.get(
            phases, "phase_subset" if "+" in phases or attribution == "unknown" else "single_phase")
    kind = row["Kind"]
    value = {"measurement": "Thickness", "interval": "Lower_cm"}.get(kind, "Limit_cm")
    key = row["EvidenceID"]
    return phase_row(key, key, row["Site"], row["Lon"], row["Lat"], vent, phases,
                     row[value], reference, kind=kind, upper=row["Upper_cm"] or None, scope=scope,
                     attribution=attribution or ("unknown" if phases == "undifferentiated" else "certain"))


def phase_bytes(records):
    """Check identities before writing the shared field template. A proxy can serve multiple sections."""
    index(records, "EvidenceID")
    locations = {}
    for row in records:
        section = row["SectionID"]
        location = row["Site"], row["Lon"], row["Lat"]
        if not section or locations.setdefault(section, location) != location:
            raise ValueError(f"Inconsistent section {section}")
    stream = io.StringIO(newline="")
    columns = (ROOT / "templates/phases.csv").read_text(encoding="utf-8").strip().split(",")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode()


def catalogue():
    registry = json.loads((DATA / "datasets.json").read_text())["datasets"]
    reported = {}
    summary = []
    for slug, meta in index(registry, "slug").items():
        fit = DATA / meta["file"]
        source = DATA / meta.get("reported_file", meta["file"])
        obs, model = ([r for r in rows(p) if r.get("Pseudo") != "Yes"] for p in (source, fit))
        counts = Counter()
        for v, x in zip(obs, model, strict=True):
            if any(v.get(k) != x.get(k) for k in ("EvidenceID", "Lon", "Lat")):
                raise ValueError(f"Different sites in {slug}")
            kind = v.get("Kind", "unqualified")
            counts[kind] += 1
            if kind == "lower_limit":
                if (x["Kind"] != "measurement" or
                        float(v["Limit_cm"]) != float(x["Thickness"]) or
                        float(v["Limit_cm"]) != float(x["Reported_lower_limit_cm"])):
                    raise ValueError(f"Check minimum in {slug}")
            elif v.get("Kind") != x.get("Kind"):
                raise ValueError(f"Different observation type in {slug}")
        if set(counts) - {"measurement", "lower_limit", "interval", "upper_limit", "unqualified"}:
            raise ValueError(f"Unknown observation type in {slug}")
        reported[slug] = obs
        summary.append(dict(slug=slug, target=meta["presentation"]["target"], sites=len(obs),
                            points=counts["measurement"], minima=counts["lower_limit"],
                            intervals=counts["interval"], upper=counts["upper_limit"],
                            unqualified=counts["unqualified"],
                            input_sha256=sha256(fit.read_bytes()).hexdigest(),
                            reported_sha256=sha256(source.read_bytes()).hexdigest()))
    return summary, reported


def cell(token):
    """Describe Young's field symbols without manufacturing a full thickness."""
    if token in ("", "0", "T"):
        return {"": "blank", "0": "zero", "T": "trace"}[token]
    m = re.fullmatch(r"(J |< )?(\d+(?:\.\d+)?)( \+)?", token)
    if not m or float(m[2]) <= 0 or (m[1] == "< " and m[3]):
        raise ValueError(f"Unknown Appendix thickness {token}")
    if m[1] == "J ":
        return "joined_min" if m[3] else "joined"
    if m[1] == "< ":
        return "below"
    return "minimum" if m[3] else "positive"


def young(reported):
    cols = ("basal_ash", "lower_pumice", "divider_ash", "upper_pumice")
    logs = defaultdict(dict)
    for row in rows(MAZAMA / "young1990-appendix1.csv"):
        site = logs[row["site"]]
        for k in cols:
            token = row[k + "_th_cm"]
            if token:
                if k in site or row["appendix_table"] != ("C" if k == "upper_pumice" else "B"):
                    raise ValueError("Check duplicated bed or wrong Appendix column")
                site[k] = token
    markers = index(rows(MAZAMA / "young-marker-review/section-register.csv"), "site")
    if markers.keys() != logs.keys():
        raise ValueError("Young section sets differ")
    accepted = index([r for r in reported if r["EvidenceID"].startswith("Y1990-A")], "EvidenceID")
    for site, marker in markers.items():
        key = marker["evidence_id"]
        values = logs[site]
        upper = values.get("upper_pumice", "")
        if (key != f"Y1990-A{int(site):03d}" or upper != marker["upper_pumice_thickness_cm"]
                or bool(marker["principal_kind"]) != (key in accepted)):
            raise ValueError(f"Check section identity at {key}")
        if key in accepted:
            row = accepted.pop(key)
            if (row["Kind"] != "lower_limit" or marker["principal_kind"] != row["Kind"]
                    or cell(upper) not in ("positive", "minimum")
                    or float(row["Lon"]) != float(marker["longitude"])
                    or float(row["Lat"]) != float(marker["latitude"])
                    or float(upper.rstrip(" +")) != float(row["Limit_cm"])
                    or float(row["Limit_cm"]) != float(marker["principal_limit_cm"])):
                raise ValueError(f"Check upper pumice at {key}")
        yield dict(section=key, direct=marker["principal_kind"] or "omitted",
                   related=marker["current_related_record"],
                   **{k: cell(values.get(k, "")) for k in cols})
    if accepted:
        raise ValueError("Unmatched Young sections")


def climactic(c):
    """Reconstruct C from C1 and C2 in mm. A questioned partner adds no minimum."""
    a, b = c["c1_mm"], c["c2_mm"]
    if re.fullmatch(r"<\d+", a) and re.fullmatch(r"<\d+", b):
        return "upper_limit", (int(a[1:]) + int(b[1:])) / 10
    if a.isdigit() and re.fullmatch(r"\d+\?", b):
        return "lower_limit", int(a) / 10
    if a.isdigit() and re.fullmatch(r">\d+", b):
        return "lower_limit", (int(a) + int(b[1:])) / 10
    if a.isdigit() and b.isdigit():
        return "measurement", (int(a) + int(b)) / 10
    raise ValueError("Check C sublayer reading")


def earlier(record):
    raw = record["reported"]
    if not re.fullmatch(r"unclear|\d+|[?+]|\((?:\d+|[?+])\)", raw):
        raise ValueError("Check Figure 3 survey punctuation")
    value = raw.strip("()")
    if value.isdigit():
        return "zero" if int(value) == 0 else ("June" if raw.startswith("(") else "December")
    return {"?": "question", "+": "trace", "unclear": "unclear"}[value]


def pinatubo(reported):
    phases = index(rows(PIN / "other-phases/readings.csv"), "evidence_id")
    current = index([r for r in reported if r["EvidenceID"].startswith("K-")], "EvidenceID")
    c_sites = index(rows(SOURCE / "koyaguchi-figure-3.csv"), "id")
    links = defaultdict(dict)
    positive_mm = Counter()
    for p in rows(SOURCE / "context/precursor-thickness.csv"):
        key, k = p["matched_field_site"], p["phase"]
        r = phases.pop(p["evidence_id"])
        if (key not in c_sites or k in links[key] or k not in ("A", "B")
                or (r["phase"], r["linked_C_marker"], r["reported_or_candidate"], r["unit"])
                != (k, key, p["reported"], "mm") or p["units"] != "mm"):
            raise ValueError(f"Check the Figure 3 join for {key}")
        status = earlier(p)
        if key in current and (float(current[key]["Lon"]) != float(p["longitude"])
                               or float(current[key]["Lat"]) != float(p["latitude"])):
            raise ValueError(f"Check shared marker position at {key}")
        if status in ("June", "December"):
            mm = int(p["reported"].strip("()"))
            if float(r["single_positive_cm"]) != mm / 10:
                raise ValueError("Check the Figure 3 unit conversion")
            positive_mm[key] += mm
        elif r["single_positive_cm"]:
            raise ValueError("Qualified or unresolved entry treated as a positive reading")
        links[key][k] = status
    if any(r["linked_C_marker"] or r["source_figure"] == "K3" for r in phases.values()):
        raise ValueError("Unreconciled Figure 3 links")
    for key, c in c_sites.items():
        if set(links[key]) != {"A", "B"}:
            raise ValueError(f"Missing earlier link for {key}")
        survey = {"J": "June", "D": "December", "D/J": "mixed"}[c["survey"]]
        field, cm = climactic(c)
        fit = current.pop(key, None)
        if fit and (fit["Kind"] != field or
                    float(fit["Thickness" if field == "measurement" else "Limit_cm"]) != cm):
            raise ValueError(f"Check C at {key}")
        match = (fit is not None and field == "measurement" and
                 links[key]["A"] == links[key]["B"] == survey)
        # Descriptive only. C1 and C2 already make C. No independent total.
        ratio = f"{100 * positive_mm[key] / (10 * cm):.1f}" if match else ""
        yield dict(marker=key, **links[key], C_survey=survey, C_reading=field,
                   C_in_fit=int(fit is not None), same_survey_positive=int(match),
                   earlier_percent_of_C=ratio)
    if current:
        raise ValueError("Unmatched Pinatubo sites")


def aira(reported):
    """Identify where later units are already recorded beside the opening unit."""
    records = index(rows(DATA / "audits/aira-osumi/localities.csv"), "id")
    direct = index([r for r in reported if r["EvidenceID"].startswith("KM99-")], "EvidenceID")
    table = index(rows(DATA / "sources/aira-osumi/kawai-miyake-table1.csv"), "n")
    for n, row in table.items():
        key = f"KM99-{int(n):02d}"
        record = records[key]
        target = record["accepted_id"]
        kind = direct.pop(key)["Kind"] if key in direct else ""
        if (target == key) != bool(kind) or kind != record["kind"]:
            raise ValueError(f"Check opening record at {key}")
        status = {}
        for k in ("AT2", "AT3", "AT4"):
            token = row[k + "_cm"]
            if token in ("", "なし"):
                status[k] = "blank" if not token else "not_recognized"
            elif re.fullmatch(r"\d+(–\d+)?", token):
                status[k] = "range" if "–" in token else "numeric"
            else:
                raise ValueError(f"Check {k} at {key}")
        yield dict(station=key, opening_kind=kind, accepted_id=target, **status)
    if direct:
        raise ValueError("Unmatched Kawai and Miyake records")


def kikai(reported):
    """Count component sheets at fitted Haruta IDs, including nested entries separately."""
    grouped = defaultdict(set)
    for row in rows(DATA / "audits/kikai-akahoya/sections.csv"):
        if row["sheet"] in grouped[row["id"]]:
            raise ValueError("Duplicate sheet entry for one outcrop")
        grouped[row["id"]].add(row["sheet"])
    counts = Counter()
    for row in reported:
        key = row["EvidenceID"]
        if key == "KA-MIY88":
            continue  # independent excavation
        labels = grouped[key]
        if "A total" not in labels or ("A2" in labels) != (row["Kind"] == "interval"):
            raise ValueError(f"Reconcile the Kikai section at {key}")
        if "tk8" in labels and "A4a(tk2-9)" not in labels:
            raise ValueError("Check nested tk8 entry")
        components = sorted(labels - {"A total", "none_UnitAB", "tk8"})
        counts[" + ".join(components) or "none", int("tk8" in labels)] += 1
    for (sheets, nested), n in sorted(counts.items()):
        yield dict(component_sheets=sheets, nested_tk8=nested, fitted_outcrops=n)


def build():
    summary, reported = catalogue()
    return {"catalogue.csv": summary, "young.csv": list(young(reported["mazama"])),
            "aira.csv": list(aira(reported["aira-osumi"])),
            "kikai.csv": list(kikai(reported["kikai-akahoya"])),
            "koyaguchi.csv": list(pinatubo(reported["pinatubo-1991-layer-c"]))}


def encode(records):
    s = io.StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return s.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Rebuild into a new directory")
    args = parser.parse_args()
    tables = build()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        data = encode(table)
        if args.output:
            (args.output / name).write_bytes(data)
        elif (OUT / name).read_bytes() != data:
            raise ValueError(f"Review changes to the phase inventory in {name}")
        print(name, len(table))


if __name__ == "__main__":
    main()
