"""Index fitting targets, serialize field sections and check archived phase evidence."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import io
from itertools import chain
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "comparisons/phase-fields/sources"
MAZAMA = DATA / "audits/Mazama"
MAZAMA_FIELD_TABLES = (
    DATA / "sources/mazama/blues-soils.csv",
    DATA / "sources/mazama/kweo-soil.csv",
    DATA / "sources/mazama/peat-cores.csv",
    DATA / "sources/mazama/two-rivers.csv",
    DATA / "sources/mazama/palmer.csv",
    DATA / "sources/mazama/rainier-guide.csv",
    DATA / "sources/mazama/sycan.csv",
    DATA / "sources/mazama/lake-transect.csv",
    DATA / "sources/mazama/banff.csv",
    DATA / "sources/mazama/glacier-peak.csv",
    DATA / "sources/mazama/western-lakes.csv",
    DATA / "sources/mazama/core-logs.csv",
    DATA / "sources/mazama/marker-cores.csv",
    DATA / "sources/mazama/paired-cores.csv",
    DATA / "sources/mazama/kidnapspring.csv",
    DATA / "sources/mazama/hogarth-dufurrena.csv",
    DATA / "sources/mazama/northern-sections.csv",
    DATA / "sources/mazama/wigwam.csv",
    DATA / "sources/mazama/smith-draw-saltese.csv",
    DATA / "sources/mazama/kachess-klamath.csv",
    DATA / "sources/mazama/crowsnest.csv",
    DATA / "sources/mazama/oregon-mantles.csv",
    DATA / "sources/mazama/foit-1993.csv",
    DATA / "sources/mazama/alberta.csv",
    DATA / "sources/mazama/montana-kettle.csv",
    DATA / "sources/mazama/little-lake.csv",
)
BTM = DATA / "audits/B-Tm/two-phase"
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
    bed = phase_row(key, key, row["Site"], row["Lon"], row["Lat"], vent, phases,
                    row[value], reference, kind=kind, upper=row["Upper_cm"] or None, scope=scope,
                    attribution=attribution or ("unknown" if phases == "undifferentiated" else "certain"))
    if "DepositType" in row:
        bed["DepositType"] = row["DepositType"]
    return bed


def phase_columns(*, typed):
    """Keep byte-exact historical replays when the source predates DepositType."""
    header = (ROOT / "templates/phases.csv").read_text(encoding="utf-8").strip().split(",")
    if not typed:
        header.remove("DepositType")
    return header


def phase_bytes(records, *, complete=(), partial=()):
    """Apply the case audit once per section, independently of bed qualifiers."""
    index(records, "EvidenceID")
    complete, partial = set(complete), set(partial)
    locations = {}
    for row in records:
        section = row["SectionID"]
        location = row["Site"], row["Lon"], row["Lat"]
        if not section or locations.setdefault(section, location) != location:
            raise ValueError(f"Inconsistent section {section}")
        # In the source replays below, minima document missing material.
        # Keep an explicit field decision when serializing an existing table.
        if "SectionCompleteness" in row:
            continue
        if row["Kind"] == "lower_limit":
            partial.add(section)
        elif row["Phases"] == "ALL" and row["Kind"] in {"measurement", "interval"}:
            complete.add(section)
    if invalid := (complete & partial) | ((complete | partial) - locations.keys()):
        raise ValueError(f"Conflicting or missing sections: {sorted(invalid)}")
    coverage = dict.fromkeys(complete, "complete") | dict.fromkeys(partial, "partial")
    stream = io.StringIO(newline="")
    typed = any("DepositType" in row for row in records)
    if typed:
        from src.empirical_isopach.core.phases import DEPOSIT_TYPES

        for row in records:
            if row.get("DepositType") not in DEPOSIT_TYPES:
                raise ValueError(f"{row['EvidenceID']}: missing or invalid DepositType")
    columns = phase_columns(typed=typed)
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in records:
        section = row["SectionID"]
        status = coverage.setdefault(section, row.get("SectionCompleteness"))
        if status not in {"complete", "partial"} or row.get("SectionCompleteness", status) != status:
            raise ValueError(f"Inconsistent coverage for {section}")
        writer.writerow(dict(row, SectionCompleteness=status))
    return stream.getvalue().encode()


def baseline(record):
    """Select the source survey that precedes a reconstruction from components."""
    sources = [r for r in record.get("previous_inputs", ()) if r.get("phase_baseline")]
    if not sources:
        return record
    source, = sources
    entry = {**record, **source}
    if "path" in record:
        entry["path"] = DATA / source["file"]
    return entry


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
        original = baseline(meta)
        reported[slug] = rows(DATA / original["reported_file"]) if original is not meta else obs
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
        if key in {"KA-MIY88", "KA-KY", "KA-YANA"}:
            continue  # independent excavations and borehole
        labels = grouped[key]
        if "A total" not in labels or ("A2" in labels) != (row["Kind"] == "interval"):
            raise ValueError(f"Reconcile the Kikai section at {key}")
        if "tk8" in labels and "A4a(tk2-9)" not in labels:
            raise ValueError("Check nested tk8 entry")
        components = sorted(labels - {"A total", "none_UnitAB", "tk8"})
        counts[" + ".join(components) or "none", int("tk8" in labels)] += 1
    for (sheets, nested), n in sorted(counts.items()):
        yield dict(component_sheets=sheets, nested_tk8=nested, fitted_outcrops=n)


# Lemke et al. (1975), Table 4. RWL-5 uses the east-bank Lot 5 proxy.
# HS-808 names a quarter section, so take all four of its subdivisions.
MAZAMA_MONTANA = {
    "L1975-RWL-4": ("H20", "MT200210N0010E0SN120ANESE"),
    "L1975-RWL-5": ("H20", "MT200220N0060E0SN190L5"),
    "L1975-RWL-8": ("H21", "MT200220N0010W0SN140ASENW"),
    "L1975-RWL-9": ("H21", "MT200210N0010E0SN270ASWNE"),
    "L1975-HS-808": ("H22", "MT200190N0070W0SN320ANENE", "MT200190N0070W0SN320ANWNE",
                     "MT200190N0070W0SN320ASENE", "MT200190N0070W0SN320ASWNE"),
}
MAZAMA_IDAHO = ("BBC-1", "BBC-3", "BBC-5", "EF-1", "EF-8", "EF-11", "EF-13",
                 "SC-4", "SC-5", "SC-8", "SpC-1", "SpC-2", "SpC-3")
MAZAMA_ADDITIONS = ("169S-1033B", "169S-1034B", "V2023-T1", *MAZAMA_MONTANA,
                    *("BL1983-" + log for log in MAZAMA_IDAHO),
                    *("C1989-" + bog for bog in ("BOW", "NUM", "MCG", "EMG", "GR7", "BEN",
                                                "SNY", "MFK", "CBB", "CL1", "CL4")))


def mazama_glacier_bogs(vent):
    """Use each recovered Mazama bed once, independently of older ashes in the same hole."""
    for r in rows(MAZAMA / "glacier-bogs.csv"):
        key = r["EvidenceID"]
        cm = int(r["LoggedThickness_cm"])
        top, base = r["Top_cm"], r["Base_cm"]
        if (top or base) and int(base) - int(top) != cm:
            raise ValueError(f"Recheck Carrara's contacts at {key}")
        span = f"{top}–{base} cm" if top else "near the surface"
        pages = "pp. 36–37" if key == "C1989-CL1" else "p. " + r["TextPage"]
        ref = (f"Carrara (1989), USGS Bulletin 1902, doi:10.3133/b1902, {pages}, "
               f"Figs. {r['MapFig']} and {r['LogFig']}. ")
        if key == "C1989-BEN":
            ref += "About "
        ref += f"{cm} cm of {r['Color']} Mazama ash {r['Contacts']}, {span}."
        if key in {"C1989-GR7", "C1989-BEN", "C1989-SNY", "C1989-MFK", "C1989-CBB"}:
            ref += " Omit deeper Glacier Peak G."
        ref += " " + {
            "C1989-MFK": "Use the logged offset from Bear Creek mouth.",
            "C1989-CL1": "Common bog symbol proxies hole 1.",
            "C1989-CL4": "Approx. 100 m west of hole 1.",
        }.get(key, "Station symbol proxy.")
        if r["Kind"] == "upper_limit":
            ref += " Mixed-bed ceiling conditional on retention."
        yield phase_row(key, key, r["Site"], r["Lon"], r["Lat"], vent, "undifferentiated", cm,
                        ref, kind=r["Kind"], scope="undifferentiated_distal", attribution="unknown")


def mazama_idaho(vent):
    """Locate the Appendix I cuts along TIGER road segments, retaining conditional ceilings."""
    from math import dist
    from pyproj import Transformer

    ledger = MAZAMA / "idaho.csv"
    if sha256(ledger.read_bytes()).hexdigest() != "af718ffcbb6677e8b317f581006073f48675a3d7bba8f9cf9f10e1dae3bdbad2":
        raise ValueError("Recheck Bloomfield log decisions and road vertices")
    project = Transformer.from_crs(4269, 26911, always_xy=True).transform
    geographic = Transformer.from_crs(26911, 4326, always_xy=True).transform
    areas = {"BBC": "Big Boulder Creek", "EF": "East Fork Salmon River",
             "SC": "Slate Creek", "SpC": "Spar Canyon"}
    for r in rows(ledger):
        if r["decision"] == "omit":
            continue
        log = r["log"]
        key = "BL1983-" + log
        a, b = [project(float(r["lon" + k]), float(r["lat" + k])) for k in ("1", "2")]
        metres = float(r["origin_m"]) + 1609.344 * float(r["route_mi"])
        offset = metres - float(r["start_m"])
        if not 0 <= offset <= dist(a, b) + 1e-5:
            raise ValueError(f"Check road chainage for {log}")
        f = min(1.0, offset / dist(a, b))
        lon, lat = geographic(*(x + f * (y - x) for x, y in zip(a, b)))
        cm = Decimal(r["thickness_cm"].split("–")[-1])
        feet = Decimal(r["thickness_ft"].split("–")[-1])
        # Keep published metric readings within normal rounding. Use the larger
        # endpoint for the two conflicting 0.3 ft conversions (SC-8, SpC-1).
        converted = feet * Decimal("30.48")
        if abs(converted - cm) > Decimal("0.05"):
            cm = max(cm, converted)
        ref = (f"Bloomfield (1983), Appendix I, p. {int(r['pdf_page']) - 19}, {log}, "
               f"{r['thickness_ft']} ft ({r['thickness_cm']} cm). {r['field_notes']} "
               "Conditional on retention of local fall. Road proxy.")
        yield phase_row(key, key, f"{areas[log.split('-')[0]]}, Idaho · {log}",
                        f"{lon:.6f}", f"{lat:.6f}", vent, "undifferentiated", str(cm),
                        ref, kind="upper_limit", scope="undifferentiated_distal", attribution="unknown")


def mazama_montana(vent):
    """Locate the printed package thicknesses for a conditional retention survey."""
    import shapely

    raw = (DATA / "sources/mazama/lemke1975-parcels.json").read_bytes()
    if sha256(raw).hexdigest() != "f9faaf32a548412c81ff36d817bbbda696c7f6d0f2b92d5669c0fdd82d380aab":
        raise ValueError("Check the BLM township survey extract")
    parcels = {f["attributes"]["SECDIVID"]: shapely.Polygon(f["geometry"]["rings"][0])
               for f in json.loads(raw)["features"]}
    logs = index(rows(MAZAMA / "additional-localities.csv"), "record_id")
    for key, (page, *tracts) in MAZAMA_MONTANA.items():
        record = logs[key]
        point = shapely.union_all([parcels[t] for t in tracts]).centroid
        place = "Lot 5 proxy" if key == "L1975-RWL-5" else "parcel centroid"
        yield phase_row(
            key, key, record["locality"], f"{point.x:.6f}", f"{point.y:.6f}", vent,
            "undifferentiated", record["observed_point_cm"],
            f"Lemke et al. (1975), Table 4 p. {page}, {key[6:]}. BLM {place}. "
            "Preserved ash gives a conditional ceiling assuming local retention.",
            kind="upper_limit", scope="undifferentiated_distal", attribution="unknown")


def mazama_retained(reported):
    # Weatherford (2015) Fig. 15 places the 30 m piezometer above the
    # eroded Plinian contact. The basal 53 cm cannot bound primary fall.
    # Saban's LU4 is at Paisley Cave 2. Like P13-C2, the sheltered
    # deposit cannot bound local open-air fallout.
    # Landals documents a mixed band at Maple Leaf. Replace the S1 midpoint in alberta.csv.
    omitted = {"W2015-RM-30M", "S2023-CONNLEY2", "B2020-177"}
    retained = [r.copy() for r in reported if r["EvidenceID"] not in omitted]
    # The live edition cites the degree and DOI on the original thesis record.
    for station in retained:
        if "hdl:1880/26787" in station["Reference"]:
            station["Reference"] = ("B. D. Beierle (1997), University of Calgary MSc thesis, "
                                    "doi:10.11575/PRISM/13885, chapter 5 (individual lake profiles).")
    row = index(retained, "EvidenceID")["Y1990-A104"]
    if row["Kind"] != "lower_limit" or Decimal(row["Limit_cm"]) != 43:
        raise ValueError("Check the original section 104 upper pumice")
    # Fig. 4.14, p. 162. The top 13 cm is strongly reworked.
    row.update(Limit_cm="30.0",
               Evidence="Young (1990), Appendix 1c section 104, Fig. 4.14 and p. 162. Of 43 cm UPU retain "
                        "primary fall from 0 to 30 cm above base. Exclude the strongly reworked 30 to 43 cm cap.",
               Qualification="Minimum on climactic fallout assuming retention without local thickening of the "
                             "lower two layers. Unknown primary contribution to the reworked cap. Earlier pumice "
                             "and divider ash remain separate in the phase register.")
    # Mullineaux (1974), measured sections A–D, and the two Rainier
    # pedons. D is the primary log for the compiled McNeeley reading.
    sites = index(retained, "EvidenceID")
    for core in chain(rows(DATA / "sources/mazama/dismal.csv"),
                      rows(DATA / "sources/mazama/core-revisions.csv")):
        sites[core["EvidenceID"]].update(core)
    sites["D2008-EFFINGHAM"].update(
        Reference="Dallimore et al. (2008), doi:10.1139/E08-042, pp. 1348–1349, 1351–1352 and Table 2. "
                  "Discrete light grey ash at 1646 cm in MD02-2494, seen in slabs and X-radiographs.",
        Evidence="The 0.5 cm layer was sampled for microprobe analysis. The three other candidate layers "
                 "are separate from this bed.",
        Qualification="Infer whole local coverage from the discrete bed in the continuous core. "
                      "Focusing, disturbance and compaction remain possible. No individual pulse tie.")
    # Bound the Oregon ash mantles using the reported mineral horizons.
    for field in [*rows(DATA / "audits/Mazama/rainier.csv"),
                  *rows(DATA / "audits/Mazama/oregon-soils.csv"),
                  *rows(DATA / "audits/Mazama/deschutes-soils.csv"),
                  *rows(DATA / "sources/mazama/paulina-soils.csv")]:
        key = field["EvidenceID"]
        if key == "B2020-104":
            if sites[key]["Thickness"] != "6":
                raise ValueError("Check the original McNeeley reading")
            site = sites[key]
        else:
            if key in sites:
                raise ValueError(f"Duplicate layer O section {key}")
            site = dict.fromkeys(retained[0], "")
            site["Pseudo"] = "No"
            retained.append(site)
            sites[key] = site
        site.update(field, ReportedLower_cm=field["Lower_cm"], ReportedUpper_cm=field["Upper_cm"])
    # A logged basal bed can be intact even when it gives only a floor
    # for the section. Revisit the three original logs in place.
    for field in rows(DATA / "sources/mazama/camp-creek.csv"):
        key = field["EvidenceID"]
        if key in sites:
            sites[key].update(field)
        else:
            sites[key] = field
            retained.append(field)
    return retained


def with_deposit_types(readings, ledger):
    """Join each bed interpretation to one reading before phase_bytes validates the types."""
    types = index(rows(ledger), "EvidenceID")
    for reading in readings:
        key = reading["EvidenceID"]
        item = types.pop(key, None)
        if item is None or not item["Evidence"].strip():
            raise ValueError(f"{ledger}: missing bed evidence for {key}")
        yield dict(reading, DepositType=item["DepositType"])
    if types:
        raise ValueError(f"{ledger}: unmatched beds {sorted(types)}")


def mazama_phases(reported):
    yield from with_deposit_types(_mazama_readings(reported), DATA / "sources/mazama/deposit-types.csv")


def _mazama_readings(reported):
    """Preserve Young's wider stratigraphic window separately from the climactic fit."""
    from .mazama_window import MARKERS, read_sections

    vent, = {(r["Vent Lon"], r["Vent Lat"]) for r in reported if r["Vent Lon"]}
    markers = index(rows(MARKERS), "evidence_id")
    samples = {}
    for entry in rows(MAZAMA / "young-samples.csv"):
        for site in entry["sites"].split():
            k = (site, entry["unit"])
            if k in samples:
                raise ValueError(f"Repeated sample group {k}")
            samples[k] = entry["sample_evidence"]
    for section, tokens in read_sections(reported):
        key = section["section"]
        if section["related"]:  # 047, 103 and 128 may repeat the Buckland pits
            continue
        marker = markers[key]
        site = f"Young Appendix 1 section {marker['site']}"
        joined = {v for v in tokens if v.startswith("J ")}
        if joined and (len(joined) != 1 or tokens[3] not in joined or tokens[1] not in joined | {""}):
            raise ValueError(f"Check joined pumices at {key}")
        for bed, token in zip(("BAB", "LPU", "DAB", "UPU"), tokens, strict=True):
            code = cell(token)
            if code in ("trace", "zero", "blank") or (bed == "LPU" and joined):
                continue
            part, page = ("1c", section["upper_page"]) if bed == "UPU" else ("1b", section["lower_page"])
            if code.startswith("joined"):
                bed = "LPU+UPU"
            kind = {"below": "upper_limit", "minimum": "lower_limit", "joined_min": "lower_limit"}
            source = f"Young (1990) Appendix {part} PDF p. {page}, site {marker['site']}, Th {token} cm"
            value, event = token.strip("J< +"), kind.get(code, "measurement")
            if key == "Y1990-A104" and bed == "UPU":
                if value != "43" or event != "measurement":
                    raise ValueError("Check the Fig. 4.14 contact pair")
                value, event = "30", "lower_limit"
                source += ". Fig. 4.14 and pp. 161-162 support primary fall at 0-10 and 10-30 cm. " \
                          "Exclude 30-43 cm as reworked."
            else:
                source += ", key p. 299"
                if note := samples.pop((marker["site"], bed), None):
                    source += ". " + note
            yield phase_row(
                f"{key}-{bed.replace('+', '-')}", key, site, marker["longitude"], marker["latitude"],
                vent, bed, value, source, kind=event,
                scope="phase_subset" if "+" in bed else "single_phase")
    if samples:
        raise ValueError(f"Unmatched samples {sorted(samples)}")

    # These are named components of particular sections. Their cross-site correlation
    # is a separate question. In particular, two ranges in one wall are not a point.
    components = {
        "B2020-046": [
            ("LPU", 12, None, "Buckland et al. (2024) S1 MZ18065, NLPU"),
            ("DAB", 1, None, "Buckland et al. (2024) Fig. 1Di and field sampling, S1 MZ18064, divider ash <1 cm"),
            ("UPU", 44, None, "Buckland et al. (2024) S1 MZ18061"),
            ("CIA", 7.6, None, "Buckland et al. (2020) Fig. 3a, disputed fine ash cap, see CONTACTS.md")],
        "B2024-UKR": [("UPU", 35, 40, "Buckland et al. (2024) S1 MZ18088, excludes 20 cm slope cover")],
        "R1982-KOOT-776": [
            ("BCV1", 1.5, 2, "Cochran & Leonhardy in Roll (1982) ch. 2, A-776 BCV1"),
            ("BCV2", 0.5, 1, "Cochran & Leonhardy in Roll (1982) ch. 2, A-776 BCV2")],
    }
    # The joint reader can treat a lone "undifferentiated" as a total even
    # with subset scope. Keep local names on the near-field packages.
    partial = {"B2020-026": "upland_fall", "B2020-033": "upland_fall", "B2020-038": "upland_fall",
               "B2020-021": "C1", "B2020-103": "C1", "B2020-072": "lower_ash",
               "B2023-GOLD": "coarse_tephra",
               "SW1995-GLB": "pumiceous_tephra", "J2025-NTL": "coarse_tephra",
               "SC2020-RS16": "discrete_base"}
    for row in mazama_retained(reported):
        key = row["EvidenceID"]
        if key.startswith("Y1990-A"):
            continue
        if key in components:
            for bed, cm, high, ref in components[key]:
                yield phase_row(
                    f"{key}-{bed}", key, row["Site"], row["Lon"], row["Lat"], vent, bed, cm, ref,
                    kind="upper_limit" if bed == "DAB" else "interval" if high else "measurement",
                    upper=high,
                    attribution={"CIA": "ambiguous", "BCV1": "unknown", "BCV2": "unknown"}.get(bed, "certain"))
            continue
        ref = f"{row['Reference']} [reported {key}]"
        if key == "Y1990-C-NEW":
            # Only this member of the three-site description has a usable
            # location and no conflict with another pit in the register.
            location = (key, row["Site"], row["Lon"], row["Lat"], vent)
            yield phase_row(
                key+"-fall", *location, "local_pumice", 30,
                "Young (1990) p. 130, shared medial range beneath ash, Newberry caldera proxy",
                kind="interval", upper=40, scope="phase_subset", attribution="unknown")
            yield phase_row(
                key+"-sand", *location, "lower_sand", 7,
                "Young (1990) pp. 94, 131, sand beneath vitric cap, possible co-Plinian and early co-ignimbrite mix",
                scope="phase_subset", attribution="ambiguous")
            yield reported_bed(row, vent, ref + " pp. 94, 130–132, vitric cap", "CIA")
        elif key == "C2014-SEC5":
            # Both local divisions belong to Young's UPU. Erosion limits the retained thickness.
            yield reported_bed(
                row, vent,
                "Cummings et al. (2014), doi:10.4236/jwarp.2014.619158, §2.1 p. 1764 and pp. 1769–1770, Fig. 9. "
                "Section 5 piezometer, approximately 150 cm after erosion. Both local pumice units correlate to "
                "Young UPU. Conditional minimum. [reported C2014-SEC5]", "UPU")
        elif key == "C2014-WIL":
            yield reported_bed(row, vent, ref + " local lower subunit within Young UPU", "UPU")
        elif key.startswith("W2015-RM-"):
            # The local lower and upper divisions both belong to Young's UPU.
            # The phase tie is conditional on the fit's retained primary interval.
            yield reported_bed(row, vent, ref + " pp. 4–5, 38, 118–123, local divisions of Young UPU", "UPU")
        elif key.startswith("W1993-CC-"):
            yield phase_row(key, key, row["Site"], row["Lon"], row["Lat"], vent,
                            "basal_ash", row["Limit_cm"], ref,
                            scope="phase_subset", attribution="unknown")
        elif key in partial:
            yield reported_bed(row, vent, ref, partial[key], attribution="unknown")
        else:
            yield reported_bed(row, vent, ref)

    # One B hole per drill site. Site 1034's paragraph misidentifies the core.
    for hole, north, west, core, top, base, table in (
            ("1033B", 35.439, 30.200, "5H-6", 52, 54, 5),
            ("1034B", 38.000, 30.000, "7H-1", 3, 5, 6)):
        key = f"169S-{hole}"
        yield phase_row(
            key, key, f"Saanich Inlet ODP Hole {hole}", f"{-123-west/60:.6f}", f"{48+north/60:.6f}",
            vent, "undifferentiated", base-top,
            f"Shipboard Scientific Party (1998) ODP 169S ch. 2, pp. 11–12, Table {table}, {core} {top}–{base} cm",
            scope="undifferentiated_distal", attribution="unknown")
    yield phase_row(
        "V2023-T1", "V2023-T1", "Twin Lakes maars fault trench t1", "-121.760138", "43.707660",
        vent, "local_ABC", 70, "Vadman (2023) pp. 20–21, Fig. 6, 0.7–0.8 m including pedogenic A",
        kind="interval", upper=80, scope="phase_subset", attribution="unknown")
    yield from mazama_montana(vent)
    yield from mazama_idaho(vent)
    yield from mazama_glacier_bogs(vent)
    for row in chain.from_iterable(map(rows, MAZAMA_FIELD_TABLES)):
        yield reported_bed(row, vent, f"{row['Reference']} [reported {row['EvidenceID']}]")


JAPAN_SECTIONS = ("BT-TH01", "BT-HK33", "BT-HK24", "BT-HK10", "BT-SH07", "BT-SH01", "BT-CHU8",
                  "BT-GH93-816", "BT-ORI-A", "BT-SKN-W", "BT-SKN-GS9", "BT-SKN-GS1", "BT-SKN-GS6",
                  "BT-SKN-GS3", "BT-SKN-GS2", "BT-SHZ", "BT-YABITSU", "BT-NOB05")
BTM_ADDITIONS = ("MORI-3", "MORI-4", "jma-V01", "WASH-2012", "SAKA-1", *JAPAN_SECTIONS)
# Revised station support in the expanded edition. The original 150-site
# publication keeps its own coordinates and figure-to-site links.
BTM_LOCATIONS = {
    "old-029": ("Otobe, Machida NJ1 (locality)", 41.97, 140.14,
                "Machida90 Fig. 1 NJ1, GSI Otobe coastal settlement, allow 20 km"),
    "old-052": ("Tomakomai Port, section t", 42 + 39/60 + 18/3600, 141 + 41/60 + 53/3600,
                "Machida83 Figs. 1 and 3 section t, peat between Ta-b and Ta-c, McLean16 §2.1"),
    "old-063": ("Sea of Japan P129", 40 + 44.7/60, 136 + 56.3/60,
                "Machida83 Fig. 3e, 1 cm, Arai81 Table 1 p. 216 P129 station header"),
    "old-082": ("Lake Suigetsu SG06-0226", 35 + 35/60 + 8/3600, 135 + 52/60 + 57/3600,
                "McLean16 §3.1 D-01 in overlapping cores, Nakagawa12 SG06 drilling site"),
    "oga-ni": ("Lake Ni-no-Megata NMG07-1", 39.952953, 139.728045,
               "Kamite10 Fig. 1c NMG07-1, GSI shoreline registration in the expanded audit"),
}


def btm_phases(raw, sites, *, northeast_p2=True):
    """Choose one representation per exposure. Use the P2 interpretation at DFH-6 and YLW.

    With northeast_p2=False only the upper DFH-6 trachyte enters a phase
    directly. Keep the lower layer and YLW fen range unresolved in that case.
    """
    vent, = {(r['Vent Lon'], r['Vent Lat']) for r in raw if r['Vent Lon']}
    japan = index(rows(BTM / "japan.csv") + rows(BTM / "shimokita.csv") + rows(BTM / "pollen.csv"),
                  "EvidenceID")
    contacts = {r['id']: r for r in rows(BTM / 'column-contacts.csv')}
    pairs = {
        'old-002': (35, 115, 'Costa24 Table S1 P77'),
        'old-008': (10, 16, 'Zhang22DFH layers 3–4, lower assignment contested by YangReview'),
        'costa-P78': (10, 50, 'Pan20 Heishi, Costa24 S1 P78'),
        'costa-P80': (50, 40, 'Pan20 Fig. 12 site 1, Costa24 S1 P80'),
        'costa-P81': (10, 40, 'Pan20 Fig. 12 site 2, Costa24 S1 P81'),
        'machida-12': (90, 45, 'Machida90 p. 6 B, YangReview Fig. 6b E at 12 only'),
    }
    first = {'pan3', 'tumen', 'miy-guan', 'miy-west', 'miy-B07', 'miy-B08'}
    second = {'costa-P82', 'costa-P83', 'machida-11', 'wang-xiaoshan', 'miy-D03'}
    totals = {'costa-P79', 'miy-E', 'miy-005', 'miy-021', 'miy-U', 'miy-V', 'sun-DYT'}
    for row in raw:
        key = row['EvidenceID']
        source = sites[key]
        ref = f"{source['source']}, {source['locator']} [sites.csv {key}]"
        if key == 'old-031':
            # NJ3 identifies Tashirotai. No independently located second
            # exposure for the same 4 cm at this mire. Keep Shiba's core.
            if row['Thickness'] != '4' or row['Kind'] != 'measurement':
                raise ValueError('Recheck Machida NJ3 against the Tashiro core')
            continue
        if key == "old-052":
            # One exposure at the east quay. WS-1-2 brackets the earlier 2 cm.
            if row["Thickness"] != "2" or row["Kind"] != "measurement":
                raise ValueError("Reconcile the Tomakomai peat against WS-1-2")
            yield reported_bed(japan[key], vent, japan[key]["Reference"])
            continue
        if key in BTM_LOCATIONS:
            site, lat, lon, evidence = BTM_LOCATIONS[key]
            row = dict(row, Site=site, Lat=f"{lat:.6f}", Lon=f"{lon:.6f}")
            ref += ', expanded position from ' + evidence
        elif key == 'miy-V':
            # Table 1 (printed p. 89) explicitly links station 102 to column V.
            row = dict(row, Lat=f"{42+(60+8.5)/3600:.6f}", Lon=f"{128+(40*60+59.9)/3600:.6f}")
            ref += ', position corrected from Table 1 stop 102'
        elif key == 'kase-nakanogawa':
            # Kase Fig. 3D (**) carries the ash label. The adjacent geoslicer
            # in 3E (*) is not another measured bed.
            row = dict(row, Site='Nakanogawa hand core')
        location = (key, row['Site'], row['Lon'], row['Lat'], vent)
        if northeast_p2 and key in ('old-008', 'yueliangwan'):
            # Yang §3.1 permits either origin for the basal comendite.
            # Fix P2 in this interpretation. Never fit two P2 rows at DFH-6.
            if key == 'old-008':
                if sum(pairs[key][:2]) != float(row['Thickness']):
                    raise ValueError('Recheck the DFH-6 layer 3 and 4 sum')
                basis = 'DFH-6, basal 10 + upper 16 cm in the same core'
            else:
                basis = 'YLW, one fen range, no addition across cores'
            yield reported_bed(row, vent, f'{ref}, {basis}, P2 conditional on basal assignment '
                               '(YangReview §3.1 allows P1 or P2)', 'P2')
        elif key in pairs:
            early, late, citation = pairs[key]
            if early + late != float(row['Thickness']):
                raise ValueError(f"Recheck same-section total at {key}")
            yield phase_row(key+'-P1', *location, 'P1', early, citation,
                            attribution='ambiguous' if key == 'old-008' else 'certain')
            yield phase_row(key+'-P2', *location, 'P2', late, citation)
        elif key == 'sun-SMF':
            yield phase_row(key+'-P1', *location, 'P1', 20, ref + ', SMF-1')
            yield phase_row(key+'-P2', *location, 'P2', 20, ref + ', yellow fall between SMF-2 and SMF-3',
                            kind='interval', upper=30)
        elif key == 'sun-SMFD':
            # Same face. The audited 185–205 cm already excludes the mud.
            # Keep its graphical and black-interbed uncertainty on the upper stack.
            basal = 60
            yield phase_row(key+'-P1', *location, 'P1', basal, ref + ', SMFD-1 over peat')
            yield phase_row(key+'-P2', *location, 'P2', int(row['Lower_cm']) - basal,
                            ref + ', SMFD-2 to -4 conditional on 60 cm basal fall and primary upper ash',
                            kind='interval', upper=int(row['Upper_cm']) - basal)
        elif key == 'sun-YC':
            yield phase_row(key+'-P1', *location, 'P1', 35, ref + ', YC-1 base hidden', kind='lower_limit')
            yield phase_row(key+'-P2', *location, 'P2', 60, ref + ', YC-3/4/6/7 only')
        elif key == 'sun-HSG':
            yield phase_row(key, *location, 'P2', 20, ref + ', yellow bed above flow', kind='interval', upper=30)
        elif key in first | second:
            # The measured fall is a minimum on the event, not on the identified unit.
            yield phase_row(key, *location, 'P1' if key in first else 'P2',
                            row['Thickness'] or row['Limit_cm'], ref + ', ' + source['reported_quantity'])
        elif key in ('miy-B', 'miy-C', 'miy-G'):
            c = contacts[key]
            yield phase_row(key, *location, 'P2', c['lower_read_cm'], ref + ', ' + c['field_basis'],
                            kind='interval', upper=c['upper_read_cm'])
        elif key == 'miy-X':
            yield reported_bed(row, vent, ref, 'P1')
        elif key == 'miy-W':
            yield reported_bed(row, vent, ref + ', p. 104 B visible, late ash uncertain',
                               'P1|P1+P2', attribution='ambiguous')
        elif key == 'tashiro-core':
            if row['Thickness'] != '4' or row['Kind'] != 'measurement':
                raise ValueError('Recheck Tashiro against Machida NJ3')
            yield reported_bed(row, vent, ref + ', Machida90 Fig. 1 NJ3 (old-031) corroborates 4 cm '
                               'at mire scale, Shiba10 interprets the basal mixture as P2, '
                               'minor P1 possible in the same bed', 'P2|P1+P2', attribution='ambiguous')
        elif key in totals:
            yield reported_bed(row, vent, ref, 'ALL')
        elif key in ('miy-D', 'miy-F', 'miy-L', 'miy-N', 'sun-NTC',
                     'zhang-QSH2', 'zhang-QB1', 'zhang-CSL1', 'zhang-SDBH2'):
            yield reported_bed(row, vent, ref, 'P2')
        elif key in ('miy-O', 'miy-P', 'miy-Q', 'miy-R', 'miy-S', 'miy-T',
                     'zhang-CHL1', 'zhang-DFHN1'):
            yield reported_bed(row, vent, ref, 'P1+P2')
        elif key == 'yueliangwan':
            yield reported_bed(row, vent, ref, 'basal_macrotephra', attribution='unknown')
        else:
            yield reported_bed(row, vent, ref)

    # Survey coordinates in degrees and minutes plus decimal seconds (E, N).
    yield phase_row('MORI-3', 'MORI-3', 'Morikawa 3, Mori, Hokkaido',
                    f"{140+(34*60+14.2531)/3600:.6f}", f"{42+(5*60+6.7508)/3600:.6f}",
                    vent, 'undifferentiated', 1, '北埋調報 234 森川3遺跡 (2) pp. 6–7, M-25, IV',
                    kind='interval', upper=3, scope='undifferentiated_distal', attribution='unknown')
    yield phase_row('MORI-4', 'MORI-4', 'Morikawa 4, Mori, Hokkaido',
                    f"{140+(34*60+25)/3600:.6f}", f"{42+5/60:.6f}", vent, 'undifferentiated', 8,
                    '北埋調報 218 森川4遺跡 p. 6, IV, 0–8 cm patch maximum, site abstract B-15-30',
                    kind='upper_limit', scope='undifferentiated_distal', attribution='unknown')
    # One station and one bed. The two local phreatic layers bracket the soil.
    yield phase_row('jma-V01', 'jma-V01', 'Atosanupuri, Atosanobori JMA-V01',
                    f"{144+(27*60+0.6)/3600:.6f}", f"{43+(37*60+6.4)/3600:.6f}",
                    vent, 'undifferentiated', 192 - 187,
                    'JMA11 pp. 25–28, JMA11register pp. 401–402 station 1, Hasegawa17 pp. 272–273, '
                    'Figs. 2–4, B-Tm at 1.87–1.92 m in black soil',
                    scope='undifferentiated_distal', attribution='unknown')
    # The similarly thick lower bed lies below reworked sediment.
    yield phase_row('WASH-2012', 'WASH-2012', 'Washinoki coast, Mori (shoreline proxy)',
                    '140.529', '42.122', vent, 'undifferentiated', '2',
                    'Nakagawa, Takahashi & Miyamoto (2012), B3-10 p. 91, doi:10.18940/vsj.2012.0_91. '
                    'About 2 cm in black soil below Ko-d, Washinoki sea cliff. GSI coast proxy ±2 km',
                    scope='undifferentiated_distal', attribution='unknown')
    yield phase_row(
        "SAKA-1", "SAKA-1", "Sakaehama 1, Yakumo, K-31 paleogully", "140.4501", "42.1730",
        vent, "undifferentiated", 1,
        "Hokkaido Archaeological Operations Center, 調査年報 13, pp. 67–69, B-16-33. "
        "Patches of B-Tm in upper III beneath Ko-d. Buried hollow preserved despite deep ploughing outside. "
        "調査年報 14, pp. 48–49, protection and site grid, K-31 ±0.1 km.",
        kind="interval", upper=3, scope="undifferentiated_distal", attribution="unknown")
    for key in JAPAN_SECTIONS:
        yield reported_bed(japan[key], vent, japan[key]["Reference"])


def btm_survey(reported, phases):
    retained = [row for row in reported if row["EvidenceID"] != "old-031"]
    survey = expanded_survey(retained, phases, BTM_ADDITIONS, ("miy-V", *BTM_LOCATIONS))
    by_site, evidence = index(survey, "EvidenceID"), index(phases, "EvidenceID")
    for field in ("Kind", "Thickness", "Lower_cm", "Upper_cm"):
        by_site["old-052"][field] = evidence["old-052"][field]
    for key in (*BTM_LOCATIONS, "kase-nakanogawa"):
        by_site[key]["Site"] = evidence[key]["Site"]
    return survey


def expanded_survey(reported, phases, additions, relocations=()):
    """Apply only reviewed transfers to a single-field target, once per section."""
    survey = [row.copy() for row in reported]
    base = index(survey, "EvidenceID")
    evidence = index(phases, "EvidenceID")
    counts = Counter(r["SectionID"] for r in phases)
    for key in relocations:
        for field in ("Lon", "Lat"):
            base[key][field] = evidence[key][field]
    sections = set(base)
    for key in additions:
        r = evidence[key]
        section = r["SectionID"]
        if section in sections or counts[section] != 1:
            raise ValueError(f"Repeat or composite transfer at {section}")
        sections.add(section)
        survey.append({k: "" if k in ("Vent Lon", "Vent Lat") else r.get(k, "") for k in survey[0]})
    return survey


def locality_bed(site, vent, suffix, phases, cm, reference, **kwargs):
    key = site["id"]
    return phase_row(key + suffix, key, site["site"], site["longitude"], site["latitude"],
                     vent, phases, cm, reference, **kwargs)


def observer_beds(path):
    """Keep the accepted station rows and leave search metadata in the audit."""
    source = rows(path)
    columns = phase_columns(typed=bool(source and "DepositType" in source[0]))
    for r in source:
        if r["EvidenceID"]:
            yield {k: r[k] for k in columns}


def aniakchak_phases(reported):
    """Reconcile Nicholson's layers with the mapped minima, keeping all faces distinct."""
    from benchmarks.aniakchak_1931 import summed

    folder = DATA / "audits/aniakchak-1931"
    sites = index(rows(folder / "localities.csv"), "id")
    vent = reported[0]["Vent Lon"], reported[0]["Vent Lat"]
    for r in reported:
        yield reported_bed(r, vent, r["Reference"], "T1")

    omit = {"30": "B", "31": "M"}
    layers = index(rows(folder / "T2.csv"), "site")
    for r in layers.values():
        n = r["site"]
        if n in {"22", "38"}:  # pooled specimen and mixed wall, checked separately below
            continue
        ref = f"Nicholson (2003), Appendix A pp. {r['page']}, site {n}, T2 {r['components']}"
        if r["panel"]:
            ref += f", Fig. {r['panel']} minimum {r['label_cm']} cm"
        if n == "8":
            total = Decimal(r["label_cm"])
            ref += ", mapped unit, no independent component sum"
        else:
            total, high, _ = summed(r["components"])
            if (total, high) != (Decimal(r["lower_cm"]), Decimal(r["upper_cm"])):
                raise ValueError(f"Reconcile T2 components at {n}")
            parts = dict(layer.split("=") for layer in r["components"].split())
            if n in omit:
                parts.pop(omit[n])
                ref += f", omit {omit[n]} (disputed phase or bombs)"
            if n == "16":
                parts["S"] = 8 + 14
                parts["F"] = 6 + 2 + 4
                ref += ", smaller S subtotal 8 + 14 and F subtotal 6 + 2 + 4"
            if n == "60":
                parts["F"] = Decimal("2.5") + Decimal("1.5") + 5 + Decimal("1.5")
                ref += ", smaller F subtotal 2.5 + 1.5 + 5 + 1.5"
            if n == "44":
                parts["D"] = Decimal("2.7") + Decimal("2.5")
                ref += ", smaller D subtotal 2.7 + 2.5"
            if n == "10":
                # Appendix A, p. 109 questions primary deposition of G.
                if parts.pop("G", None) != "5":
                    raise ValueError("Recheck Nicholson site 10 upper G before omitting it")
                retained = " ".join(f"{k}={v}" for k, v in parts.items())
                ref = (f"Nicholson (2003), Appendix A p. {r['page']}, site 10, T2 {retained}, "
                       f"omit possibly non-primary G=5 included in Fig. 11 minimum {r['label_cm']} cm")
            if n in omit or n in {"10", "16", "44", "60"}:
                total, _, _ = summed(" ".join(f"{k}={v}" for k, v in parts.items()))
        if n == "15":
            # A is either T1 or T2. Its entire thickness belongs in the local minimum.
            ref = ("Nicholson (2003), Appendix A p. 112, site 15. A 10–12 cm above soil "
                   "(T2 in log, T1 in Fig. 16 and Table 2), B–I 23–23.5 cm T2. "
                   "Use 10 + 23 once. Fig. 11 labels 34.3 cm as a minimum.")
            yield locality_bed(sites["N03-15"], vent, "-T2", "T2|T1+T2", r["lower_cm"], ref,
                               kind="lower_limit", scope="phase_subset", attribution="ambiguous")
            continue
        if n == "53":
            ref += ", use log location, displaced map symbol near 52"
        if n in {"23", "24", "25", "27"}:
            ref += ", T2 on flows and rims, Nicholson et al. (2011) pp. 76, 79, Fig. 6B and §4.1.2"
        uncertain = r["assignment"] == "map only"
        yield locality_bed(sites["N03-" + n], vent, "-T2", "T2", str(total), ref,
                           kind="lower_limit", attribution="ambiguous" if uncertain else "certain")

    for n, cm, note in (("35", "41", "A only, graded scoriaceous bed"),
                        ("37", "13.5", "fine ash only, D-I 1.5 + C-I 8 + A-I 4")):
        site = sites["N03-" + n]
        yield locality_bed(site, vent, "-T3", "T3", cm, site["reference"] + ", " + note,
                           kind="lower_limit")
    # Only three separately logged ash beds qualify in the mixed Main Crater wall.
    parts = dict(layer.split("=") for layer in layers["38"]["components"].split())
    ash, _, _ = summed(" ".join(f"{k}={parts[k]}" for k in ("F", "K", "BB")))
    yield locality_bed(sites["N03-38"], vent, "-T2", "T2", str(ash),
                       "Nicholson (2003), pp. 80, 125–129, site 38. T2 settling ash inferred for F 3, "
                       "K 5 and BB 6–7 cm only. AVO samples 63672 and 63732 check F and K. "
                       "Exclude mixed deposits, bombs and the 40 m bulk wall.", kind="lower_limit")
    site = sites["N03-NA02-10C"]
    # Nicholson pp. 42, 48–50 and 55–57 exclude T1 at the Main Crater wall.
    yield locality_bed(site, vent, "-fall", "T2|T3", "75",
                       site["reference"] + ", isolated lapilli fall within the upper sequence",
                       scope="phase_subset", attribution="ambiguous")
    for key in ("PR126A-56", "PR126A-127"):
        s = sites[key]
        if key == "PR126A-56":
            # CONTACTS.md, Surprise Cone. T2 alone or combined with T1.
            yield locality_bed(s, vent, "", "T2|T1+T2", s["source_value_cm"],
                               s["reference"] + ", bomb-bearing bed caps retained airborne share",
                               scope="phase_subset", attribution="ambiguous", kind="upper_limit")
        else:
            yield locality_bed(s, vent, "", "undifferentiated", s["source_value_cm"],
                               s["reference"] + ", gray ash, 5.5 cm is separation",
                               scope="undifferentiated_distal", attribution="unknown")

    # The PP1810 samples locate the sections. The constraints come from
    # the sampling height in PR126 and the caption in PP1810 respectively.
    cobweb = dict(sites["PP1810B-18"], site="Cobweb flow 97ANB-45")
    yield locality_bed(
        cobweb, vent, "", "undifferentiated", "47",
        "Browne et al. (2022) PR126 App. F rows 167–187, 97ANB-45a and f. Conditional minimum to "
        "47–50 cm above tephra base if uninterrupted 1931 fall. Bacon et al. (2014) PP1810 p. 27 "
        "and B1 row 18. Oxide dates conflict.",
        kind="lower_limit", scope="phase_subset", attribution="unknown")
    pit = dict(sites["PP1810B-28"], site="Pit above Half Cone (98ANB65A proxy)")
    yield locality_bed(
        pit, vent, "", "ALL", "200",
        "Bacon et al. (2014) PP1810 pp. 28–29, Fig. 15A. Approximate local fall total ~200 cm. "
        "Location inferred from B1 row 28 and Browne et al. (2022) PR126 App. F rows 188–200. "
        "The ~35 cm tape is a scale.", scope="cumulative_all")
    yield from observer_beds(folder / "coop.csv")

    # The two surviving field deposits are separate from the much larger
    # historical recollections. Neither has a dated phase or a pit position.
    for place, lon, lat, gnis in (("Ugashik", "-157.3975", "57.5130556", "1411486"),
                                  ("Meshik", "-158.6819444", "56.9125", "1406252")):
        key = "N03-" + place.upper()
        ref = (f"Nicholson (2003), p. 74 §4.4, {place} vicinity. 5 mm remaining ash, conditional "
               f"on 1931 assignment and wind loss. GNIS {gnis} village proxy.")
        yield phase_row(key, key, place + " vicinity", lon, lat, vent, "undifferentiated", "0.5",
                        ref, kind="lower_limit", scope="phase_subset", attribution="unknown")


def with_model_origin(slug, beds):
    """Apply the current source decision after reconstructing the historical readings."""
    registry = json.loads((DATA / "datasets.json").read_text())["datasets"]
    record = index(registry, "slug")[slug]
    receipt = json.loads((DATA / record["audit"]).read_text())
    lon, lat = receipt["vent_lonlat"]
    return [dict(bed, **{"Vent Lon": str(lon), "Vent Lat": str(lat)}) for bed in beds]


def aira_phases(reported):
    # The original Ōsumi-only origin also appears in later source sheets.
    return with_model_origin("aira-osumi", _aira_readings(reported))


def _aira_readings(reported):
    """Opening pumice, co-ignimbrite ash, and unsplit distal beds. AT2 is current veneer."""
    folder = DATA / "sources/aira-osumi"
    sites = index(rows(DATA / "audits/aira-osumi/localities.csv"), "id")
    vent = reported[0]["Vent Lon"], reported[0]["Vent Lat"]
    onami, *additional = rows(DATA / "audits/aira-osumi/tokara.csv")
    if onami["SectionID"] != "K83-02":
        raise ValueError("Check the Ōnami-ike field tie")
    for r in reported:
        if r["EvidenceID"] == "K83-02":
            # The original log locates this same 25 cm fall at the crater lake.
            if r["Thickness"] != onami["Thickness"]:
                raise ValueError("Check the Ōnami-ike depth")
            yield onami
        elif r["EvidenceID"] == "SG06-AOS":
            yield reported_bed(r, vent, r["Reference"] + ", preserved package ceiling 35.1 minus 7.9")
        else:
            attr = "ambiguous" if r["EvidenceID"] == "SER-HOSB" else "certain"
            yield reported_bed(r, vent, r["Reference"], "AT1", attribution=attr)
    for row in rows(folder / "kawai-miyake-table1.csv"):
        site = sites[f"KM99-{int(row['n']):02d}"]
        ref = site["reference"]
        if row["n"] == "10":
            site = dict(site, longitude="131.503341", latitude="32.127990",
                        site=site["site"] + " (Takanabe town proxy)")
            ref += ", Fig. 2, offshore DMS replaced by GeoShape 45401A1968 seat"
        for label in ("AT3", "AT4"):
            token = row[label + "_cm"]
            if token and token != "なし":
                value, _, upper = token.partition("–")
                yield locality_bed(site, vent, "-" + label, label, value, ref + ", " + label,
                                   kind="interval" if upper else "measurement", upper=upper or None)
    hos = sites["SER-HOSB"]
    yield locality_bed(hos, vent, "-b", "AT3", "1", hos["reference"] + ", AT-b, pp. 81–82",
                       kind="interval", upper="3")
    yield locality_bed(hos, vent, "-cd", "AT4", "10", hos["reference"] + ", AT-c + d, 8 + 2, omit e")
    for key, cm, note in (("UWA-UT", "36", "vitric 2 + graded 34, omit 177 reworked"),
                          ("WAK-WB3", "11.5", "WB3-T2 FM47–50 above 0.5 cm clay")):
        s = sites[key]
        yield locality_bed(s, vent, "-later", "AT3+AT4", cm, s["reference"] + ", " + note,
                           scope="phase_subset", attribution="ambiguous")

    for key, kind, cm, note in (
            ("BIWA-BT10", "measurement", "10", "BT10 graded units 3 + 6 + 1"),
            ("MK33", "lower_limit", "10", "MK33 at 29.4 m, >10 cm"),
            ("WAK-WB1", "measurement", "6", "PC04 WB1-T1 L43–44, about 6 cm graded, disturbed"),
            ("WAK-WB4", "upper_limit", "2", "PC03 WB4-T1 L52, patch about 2 cm, conditional cap"),
            ("WAK-WB6", "upper_limit", "3", "PC05 WB6-T4 FM41, disturbed muddy patch, conditional cap"),
            ("WAK-WB8", "measurement", "13.5", "PC01 WB8-T4 FM14–17, graded, basal mixing")):
        s = sites[key]
        yield locality_bed(s, vent, "", "undifferentiated", cm, s["reference"] + ", " + note,
                           scope="undifferentiated_distal", attribution="unknown", kind=kind)

    for r in rows(folder / "exp346-at.csv"):
        def angle(axis):
            return f"{int(r[axis + '_deg']) + float(r[axis + '_min']) / 60:.8f}"
        start, end = Decimal(r["top_cm"]), Decimal(r["base_cm"])
        cm = str(end - start)
        if r["reported_cm"] and r["reported_cm"] != cm:
            raise ValueError(f"Check contacts at {r['hole']}")
        identity = "Expedition 346 lithostratigraphy, AT"
        if r["sample"]:
            a, b = map(int, r["window_cm"].split("-"))
            if not start <= a < b <= end:
                raise ValueError(f"Check contacts at {r['hole']}")
            identity = f"Sagawa et al. (2018), Tables 1, S2, {r['sample']} at {r['window_cm']} cm W"
        key = "IODP-" + r["hole"]
        name = f"346-{r['hole']}-{r['core']}-{r['section']}"
        ref = (f"{identity}, Exp. 346 {r['register']}, {name}, {start}–{end} cm, "
               f"VCD p. {r['vcd_page']}. {r['description']}")
        yield phase_row(key, key, name, angle("lon"), angle("lat"), vent, "undifferentiated", cm,
                        ref, scope="undifferentiated_distal", attribution="unknown")

    yield from marine_at(folder / "marine-at.csv", vent)
    yield from ulleung_at(DATA / "audits/aira-osumi/ulleung-at.csv", vent)
    # Chun et al. (2006) §2 prints decimal minutes. The AT description
    # (§4.3) and Table 1 agree on both contacts at Kita-Yamato Trough.
    key = "AT-20EEZ-1"
    yield phase_row(key, key, "20EEZ-1", f"{133 + 35.7 / 60:.3f}", "39.0", vent,
                    "undifferentiated", str(134 - 128),
                    "Chun et al. (2006), Econ. Environ. Geol. 39, pp. 85, 88–89, "
                    "§§2, 4.3 and Table 1. 20EEZ-1 AT, 128–134 cm below seafloor",
                    scope="undifferentiated_distal", attribution="unknown")
    # Takemura et al., Tables 1 and 2. Where the bed spans a section
    # break the contacts are on the same continuous depth scale.
    for i, lat, lon, sections, top, base in (
            (2, (35, 15, 7.6), (136, 3, .1), "4-1", "8.055", "8.165"),
            (3, (35, 20, .23), (136, 13, 49.66), "5-1 & 5-2", "4.83", "4.94"),
            (4, (35, 20, .97), (136, 12, 57.68), "5-2", "6.505", "6.625"),
            (5, (35, 19, 59.66), (136, 11, 53.95), "4-3 & 4-4", "9.26", "9.41"),
            (6, (35, 13, 59.02), (136, 2, 51.89), "3-3 & 3-4", "9.54", "9.87")):
        key = f"AT-BIW07-{i}"
        ref = (f"Takemura et al. (2010), Tables 1–2, Figs. 1, 3, p. 154, doi:10.4116/jaqua.49.147. "
               f"BIW07-{i} section {sections}, AT {top}–{base} m")
        xy = [f"{d + m/60 + sec/3600:.12g}" for d, m, sec in (lon, lat)]
        cm = (Decimal(base) - Decimal(top)) * 100
        yield phase_row(key, key, f"Lake Biwa BIW07-{i}", *xy, vent, "undifferentiated",
                        format(cm.normalize(), "f"), ref, scope="undifferentiated_distal", attribution="unknown")

    # Matsumoto trench 1. Layer XII includes both the basal fine ash
    # and the pumice-bearing upper ash. No regional pulse tie is given.
    yield phase_row("AT-MAT-T1", "AT-MAT-T1", "Matsumoto excavation, Kunitomi, T-1",
                    "131.37349", "31.99062", vent, "undifferentiated", 18,
                    "Miyazaki Prefectural Archaeological Center (2001), report 44, "
                    "doi:10.24484/sitereports.3823, pp. 72–74, Fig. 43, T-1 XII. "
                    "AT by facies, 3 + 15 cm. Excavation proxy from Fig. 3, inferred Tokyo datum.",
                    scope="undifferentiated_distal", attribution="unknown")

    # Sample 6 is Ōsumi. Sample 5 is explicitly interpreted as airborne,
    # tentatively tied to Tsumaya. The overlying 63 cm Ito current is separate.
    taguchi = "AT-TAG-H16"
    site = "Tōji Taguchi A, H-16 east, Itsuki"
    source = ("Kumamoto Board of Education (2002), report 206, doi:10.24484/sitereports.15599, "
              "pp. 187–189, log 1. H-16 cell proxy from Fig. 6, inferred Tokyo datum. ")
    yield phase_row(taguchi + "-6", taguchi, site, "130.82795", "32.39931", vent, "AT1", 17,
                    source + "Sample 6, coarse ash attributed to Ōsumi.")
    yield phase_row(taguchi + "-5", taguchi, site, "130.82795", "32.39931", vent, "A-Tm_fall", 6,
                    source + "Sample 5, fine fall ash tentatively tied to Tsumaya. Exclude 63 cm Ito.",
                    attribution="ambiguous")

    # Site 798 was revisited at U1426. The graded vitric bed has its own
    # contacts, distinct from the 18 cm turbidite at Site 799.
    yield phase_row("AT-ODP798C", "AT-ODP798C", "128-798C-1H-3, Oki Ridge",
                    "134.7997", "37.0385", vent, "undifferentiated", 78 - 73,
                    "Pouclet and Scott (1992), doi:10.2973/odp.proc.sr.127128-2.198.1992, pp. 793, 796. "
                    "ODP 128, 798C-1H section 3, 73–78 cm, core descriptions PDF p. 72. "
                    "Position from doi:10.1594/PANGAEA.794912. Repeat Oki Ridge station, separate hole.",
                    scope="undifferentiated_distal", attribution="unknown")

    for r in rows(DATA / "audits/aira-osumi/yamato-at.csv"):
        yield phase_row(r["EvidenceID"], r["EvidenceID"], r["Site"], r["Lon"], r["Lat"], vent,
                        "undifferentiated", r["Thickness"], r["Reference"],
                        scope="undifferentiated_distal", attribution="unknown")


    # Kawai (2001), Table 1 rows 3 and 25 resolve additional beds at the
    # guide's KS-13 and the GSJ Tatsumi exposure. Use one log at each.
    for r in rows(DATA / "audits/aira-osumi/outcrops.csv"):
        if r["EvidenceID"] == "AT-J96-KS-13":
            continue
        yield dict(reported_bed(r, vent, r["Reference"], r["Phases"], attribution=r["PhaseAttribution"]),
                   SectionCompleteness=r["SectionCompleteness"])

    yield from ulleung_at(DATA / "audits/aira-osumi/basin-at.csv", vent)
    for r in chain(rows(DATA / "audits/aira-osumi/kyoto-at.csv"),
                   rows(DATA / "audits/aira-osumi/joetsu-at.csv")):
        yield dict(reported_bed(r, vent, r["Reference"], "undifferentiated", attribution="unknown"),
                   SectionCompleteness=r["SectionCompleteness"])
    yield from rows(DATA / "audits/aira-osumi/kozushima.csv")
    yield from rows(DATA / "audits/aira-osumi/iyo.csv")
    yield from rows(DATA / "audits/aira-osumi/seto.csv")
    yield from rows(DATA / "audits/aira-osumi/ishikawa.csv")
    yield from rows(DATA / "audits/aira-osumi/hosoike.csv")
    yield from rows(DATA / "audits/aira-osumi/hakoi.csv")
    yield from (r for r in rows(DATA / "audits/aira-osumi/sueyoshi.csv")
                if r["SectionID"] != "AT-GSJ-TAT")
    yield from additional
    yield from rows(DATA / "audits/aira-osumi/pollen.csv")
    yield from rows(DATA / "audits/aira-osumi/hagigamine.csv")
    yield from rows(DATA / "audits/aira-osumi/kawai-2001.csv")
    yield from rows(DATA / "audits/aira-osumi/nara.csv")
    for r in rows(DATA / "audits/aira-osumi/itai.csv"):
        yield reported_bed(r, vent, r["Reference"])
    yield from rows(DATA / "audits/aira-osumi/hikami.csv")
    yield from rows(DATA / "audits/aira-osumi/hayama.csv")
    yield from rows(DATA / "audits/aira-osumi/tanegashima.csv")


def ulleung_at(path, vent):
    # GHP reports decimal minutes, Chen degrees, minutes and seconds.
    # Subtract the two contacts within each core in centimetres.
    def position(text):
        parts = list(map(Decimal, text.split()))
        degrees, minutes, seconds = parts + [Decimal(0)] if len(parts) == 2 else parts
        value = degrees + minutes / 60 + seconds / 3600
        return f"{value:.9f}".rstrip("0").rstrip(".")

    for bed in rows(path):
        core = bed["core"]
        key = "AT-" + core
        top, base = bed["top_cm"], bed["base_cm"]
        ref = f"{bed['reference']}. {core} AT, {top}–{base} cm below seafloor"
        yield phase_row(key, key, core, position(bed["lon_E"]), position(bed["lat_N"]), vent,
                        "undifferentiated", str(Decimal(base) - Decimal(top)), ref,
                        scope="undifferentiated_distal", attribution="unknown")


def marine_at(path, vent):
    """Read cruise positions and AT beds independently of adjacent marker ashes."""
    citations = {"A81": "Arai et al. (1981), Table 1",
                 "MA88": "Machida & Arai (1988), Table 2",
                 "Z20": "Zou et al. (2020), §4.1, Fig. 3a"}
    for r in rows(path):
        station = r["station"]
        key = "AT-" + station
        lon, lat = (f"{int(r[a + '_deg']) + float(r[a + '_min']) / 60:.8f}" for a in ("lon", "lat"))
        ref = f"{citations[r['source']]}, {station} AT"
        if r["sample"]:
            ref += " #" + r["sample"]
        ref += ", " + r["top_cm"]
        if r["base_cm"]:
            ref += "–" + r["base_cm"]
        ref += " cm"
        if r["map_cm"]:
            ref += ", Fig. 3 point " + r["map_cm"] + " cm"
        ref += ", " + r["note"]
        kind, upper = "measurement", None
        if station == "KH77-3-M5":
            cm = Decimal(r["map_cm"])  # Table 1 has a depth only.
        else:
            cm = Decimal(r["base_cm"]) - Decimal(r["top_cm"])
            if station == "P124":
                cm -= Decimal("0.5")  # sediment between two bracketed AT intervals
            elif station == "P104":
                kind, upper = "interval", cm + (303 - 298)
            elif station in {"KH77-3-M2", "KH77-3-M4"}:
                kind, cm, upper = "interval", Decimal(r["map_cm"]), cm
            elif station == "KH79-3-L3":
                kind = "lower_limit"
        yield phase_row(key, key, station, lon, lat, vent, "undifferentiated", format(cm.normalize(), "f"),
                        ref, scope="undifferentiated_distal", attribution="unknown", kind=kind, upper=upper)


def _pinatubo_phases(reported):
    """Keep measured packages, source dates and independently placed map markers distinct."""
    from benchmarks.pinatubo_sections import marks

    vent = reported[0]["Vent Lon"], reported[0]["Vent Lat"]
    audit = index(rows(PIN / "reaudit/localities.csv"), "EvidenceID")
    p7 = index(rows(SOURCE / "paladio-figure-7.csv"), "id")
    cores = index(rows(SOURCE / "wiesner-2004-table-1.csv"), "station")
    early = index(rows(SOURCE / "wiesner-wang-table-1.csv"), "station")
    c = "C1+C2"
    for r in reported:
        key = r["EvidenceID"]
        if key.startswith(("K-", "Q20-P")) or key == "WW-SCS-C":
            continue  # resolve sublayers and individual pits below, omit the trap equivalent
        rec = audit[key]
        prefix = key.split("-")[0]
        source = {"P2": "Paladio-Melosantos et al. Table 2", "P7": "Paladio-Melosantos et al. Fig. 7",
                  "WW1": "Wiesner & Wang Table 1", "W04": "Wiesner et al. (2004) Table 1",
                  "H01": "Hess et al. Table 1", "S99": "SÜDMEER I+II §3.4",
                  "AIR": "Casadevall et al. 15–16 June"}.get(rec["source"], rec["source"])
        ref = f"{source}, {rec['earlier_source_record'] or key}"
        if prefix == "P7" and p7[key]["mark"] == "total":
            # Open circles measured the package. Only the C-specific edition needs a ceiling.
            yield phase_row(key, key, r["Site"], r["Lon"], r["Lat"], vent, f"{c}|A+{c}|B+{c}|A+B+{c}",
                            p7[key]["reading_cm"], ref + ", open circle", scope="phase_subset",
                            attribution="ambiguous")
        elif prefix in {"P7", "P2", "D96", "Q20", "AIR"}:
            if prefix in {"Q20", "AIR"}:
                ref += ", conditional ceiling on C only"
            yield reported_bed(r, vent, ref, c)
        elif key in {"WW-17920-1", "WW-17921-1"}:
            # The undivided bed includes the fine cap regardless of its land equivalent.
            high = None
            if key == "WW-17920-1":
                entry = index(rows(PIN / "reaudit/so95-surface.csv"), "station")["17920"]
                high = entry["ash"].removesuffix(" cm")
            yield phase_row(key, key, r["Site"], r["Lon"], r["Lat"], vent, "undifferentiated",
                            early[key[3:]]["reading_cm"], "Wiesner & Wang Table 1 and SO95 surface Table 1",
                            scope="undifferentiated_distal", attribution="unknown",
                            kind="interval" if high else "measurement", upper=high)
        elif key in {"W04-SO-140-25", "W04-SO-140-04"}:
            # The Hess ranges at other stations have their own positions.
            site = cores[key[4:]]
            cm = Decimal(site["bulk_mm"]) / 10
            yield reported_bed(dict(r, Kind="measurement", Thickness=cm, Upper_cm=""), vent,
                               f"Wiesner et al. (2004) Table 1, {site['station']} bulk {site['bulk_mm']} mm")
        else:
            yield reported_bed(r, vent, ref)

    # Separate station groups, never individual thicknesses inferred for each cast.
    for g in rows(SOURCE / "hess-table-1.csv"):
        if g["site"] not in {"3", "5", "28"}:
            continue
        key = f"H01-{int(g['site']):02d}"
        lon, lat = [f"{sum(float(v) / 60**j for j, v in enumerate(g[field].split('°'))):.6f}"
                    for field in ("lon_deg_min_e", "lat_deg_min_n")]
        low, high = (Decimal(v) / 10 for v in g["thickness_mm"].split("–"))
        yield phase_row(key, key, g["stations"], lon, lat, vent, "undifferentiated", low,
                        f"Hess et al. Table 1 group {g['site']}, pooled {g['thickness_mm']} mm",
                        kind="interval", upper=high, scope="undifferentiated_distal", attribution="unknown")

    # Figure 3 field markers. Keep substituted June C2 separate from December C1.
    for k in rows(SOURCE / "koyaguchi-figure-3.csv"):
        key = k["id"]
        if key == "K-11":  # possible C repeat of CAB 2
            continue
        site = audit[key]
        for name in ("C1", "C2"):
            raw = k[name.lower() + "_mm"]
            if raw.endswith("?"):
                continue
            visit = k["survey"].split("/")[0 if name == "C1" else -1]
            section = key + ("-June" if k["survey"] == "D/J" and name == "C2" else "")
            kind = {"<": "upper_limit", ">": "lower_limit"}.get(raw[0], "measurement")
            ref = f"Koyaguchi Fig. 3, {key} {name} {raw} mm, {'June' if visit == 'J' else 'December'}"
            yield phase_row(key + "-" + name, section, key, site["Lon"], site["Lat"], vent,
                            name, Decimal(raw.lstrip("<>")) / 10, ref, kind=kind)
    for p in rows(SOURCE / "context/precursor-thickness.csv"):
        visit = earlier(p)
        if visit not in {"June", "December"}:
            continue
        key, site = p["evidence_id"], p["matched_field_site"]
        mm = "15" if key == "KB-31" else p["reported"].strip("()")
        ref = f"Koyaguchi Fig. 3, {site} {p['phase']} {mm} mm, {visit}"
        if key == "KB-31":
            ref += ", reread with P6-087 (archive 5 mm)"
        yield phase_row(key, site, site, p["longitude"], p["latitude"], vent, p["phase"],
                        Decimal(mm) / 10, ref)

    # Reviewed dots and non-duplicated squares. See PHASES.md for selection and alternatives.
    selected = {
        "P3": {10, 11, 13, 14, 15, 16, 17, 20, 22, 26, 27, 30, 31, 32, 33, 34, 36, 40, 47, 48},
        "P6": {6, 9, 13, 14, 16, 18, 19, 21, 23, 27, 29, 33, 35, 40, 42, 46, 48, 51, 55, 56,
               59, 61, 62, 63, 64, 66, 67, 68, 69, 70, 72, 81, 82, 83, 84, 90, 91, 93, 97, 98,
               99, 104, 111, 112, 113, 114, 116, 121, 122, 123, 125, 127, 131, 134, 135, 136,
               137, 139, 140, 141, 144, 147, 149, 150}}
    positions = {m.key: m.xy for frame, group in marks().items() if frame in selected or frame == "P13"
                 for m in group}
    for p in rows(PIN / "other-phases/readings.csv"):
        key, frame = p["evidence_id"], p["source_figure"]
        if frame != "P13" and int(key.split("-")[1]) not in selected.get(frame, ()):
            continue
        cm, kind, high = p["single_positive_cm"], "measurement", None
        if key in {"P3-026", "P13-059"}:
            cm, kind = p["reported_or_candidate"].split()[-1].lstrip("<"), "upper_limit"
        elif key == "P13-063":
            cm, high = p["reported_or_candidate"].split("–")
            kind = "interval"
        elif key == "P13-010":
            kind = "lower_limit"  # Listanco's June survey precedes the end of D
        elif not cm:
            continue
        ref = f"Paladio-Melosantos et al. Fig. {frame[1:]}, {key} ({p['source_x']},{p['source_y']})"
        lon, lat = (f"{v:.6f}" for v in positions[key])
        yield phase_row(key, key, key, lon, lat, vent, p["phase"], cm, ref, kind=kind, upper=high)

    # Fig. 4B identifies the unique 33 cm C maximum. Use its own caption for A, B and early D.
    site = audit["P7-096"]
    for layer, cm, high in (("A", 4, None), ("B", "2.5", 5), ("D-July12", 6, 8)):
        early_d = layer == "D-July12"
        yield phase_row("P4B-" + layer, "P7-096", "P7-096", site["Lon"], site["Lat"], vent, layer,
                        cm, "Paladio-Melosantos et al. Fig. 4B, 12 July, " +
                        ("two 3–4 cm beds excluding reworked interbed" if early_d else
                         "about 4 cm" if layer == "A" else "combined ash"),
                        kind="interval" if high else "measurement", upper=high,
                        attribution="unknown" if early_d else "certain")

    for pit in rows(PIN / "reaudit/quimbo-pits.csv"):
        group, letter = pit["group"], pit["pit"]
        if group == "P5":
            continue  # lahar
        if (group, letter) == ("P1", "b"):
            # Quimbo, Table A3.1. The printed latitude at P1-b misses
            # the leading 1. The forest pit pair is 39 m apart at Bamban.
            if pit["latitude_dms"] != "5 14 44.0":
                raise ValueError("Check the Bamban pit pair")
            pit = dict(pit, latitude_dms="1" + pit["latitude_dms"])
        name = group + "-" + letter
        key = "Q20-" + group + ("" if letter == "a" else "-" + letter)
        lon, lat = [f"{sum(float(v) / 60**j for j, v in enumerate(pit[field].split())):.6f}"
                    for field in ("longitude_dms", "latitude_dms")]
        top, base, soil = (int(pit[field]) for field in ("coarse_top_cm", "coarse_base_cm", "buried_soil_cm"))
        ref = "Quimbo (2020) Table " + ("A4.1 rice P3" if letter == "c" else "A3.1 " + name)
        if name == "P1-b":
            ref += " p. 315 (latitude inferred from the pair and Fig. 3.1)"
        yield phase_row(key, key, name, lon, lat, vent, c, base - top,
                        f"{ref}, pumice {top}–{base} cm", kind="lower_limit", scope="phase_subset")
        # Keep identified ash only. Neither modern soil nor explicitly remobilized ash enters.
        above = {"P1-a": 3, "P1-b": 4, "P2-a": 25, "P2-b": 20, "P2-c": 34}.get(name, top)
        for label, start, end in (("overlying", above, top), ("basal", base, soil)):
            if end > start:
                yield phase_row(key + "-" + label, key, name, lon, lat, vent, label + "_ash", end - start,
                                f"{ref}, ash {start}–{end} cm", scope="phase_subset", attribution="unknown")


def pinatubo_phases(reported):
    """Assign field dots corroborated on two registered layers of the same base map."""
    readings = index(list(_pinatubo_phases(reported)), "EvidenceID")
    for key, field in index(rows(PIN / "sample-support.csv"), "EvidenceID").items():
        readings[key]["Reference"] += (", " if key.startswith("P2-") else ". ") + field["Qualification"]
    links = index(rows(PIN / "paladio-overlay.csv"), "EvidenceID")
    for key, link in links.items():
        anchor = readings[link["SectionID"]]
        item = readings[key]
        if (anchor["EvidenceID"] in links or item["SectionID"] != key
                or anchor["SectionID"] != link["SectionID"]
                or anchor["PhaseAttribution"] != "certain"
                or float(link["black_gap_px"]) > 3 or float(link["water_gap_px"]) > 3.5
                or float(link["black_competitor_px"]) < 4.5
                or float(link["water_competitor_px"]) <= float(link["water_gap_px"])):
            raise ValueError(f"Check Paladio-Melosantos registration at {key}")
        readings[key] = dict(item, **{k: anchor[k] for k in ("SectionID", "Site", "Lon", "Lat")})
    # Table 1 distinguishes two settling units. Only the lower one has a
    # proposed C equivalent. Neither contact distinguishes terrestrial C1/C2.
    for core in rows(SOURCE / "wiesner-2004-table-1.csv"):
        if not core["unit_i_mm"]:
            continue
        bed = readings["W04-" + core["station"]]
        lower, upper = core["unit_i_mm"], core["unit_ii_mm"]
        if (int(lower) + int(upper) != int(core["bulk_mm"])
                or 10 * Decimal(bed["Thickness"] or bed["Upper_cm"]) != Decimal(core["bulk_mm"])
                or any(Decimal(bed[a]) != Decimal(core[b]) for a, b in (("Lat", "latitude"), ("Lon", "longitude")))):
            raise ValueError(f"Reconcile submarine contacts at {core['station']}")
        bed["PhaseAttribution"] = "ambiguous"
        bed["Reference"] += (f". Marine correlation: Wiesner et al. (2004), Table 1, units I and II {lower} and "
                             f"{upper} mm. Possible C and later fine fallout, pp. 233–234, doi:10.1007/s00445-003-0306-x.")
    # Site descriptions also distinguish lower and upper material where
    # Table 1 reports only bulk. Preserve each original bulk reading once.
    for key, note in {
        "WW-17921-1": "Wiesner & Wang (1996), core 1, Fig. 2 discussion. About 1 cm fine cap, possible C and D.",
        "WW-17920-1": "Wiesner & Wang (1996), core 2, Fig. 2B. Graded 5 cm and fine 1 cm resemble C and D.",
        "W04-SO-132-13": "Wiesner et al. (2004), pp. 230–231, 233–234, Fig. 6. Gradational units I and II "
                         "1 and 29 mm, possible C and later fine fallout. Keep 31 mm bulk, doi:10.1007/s00445-003-0306-x.",
    }.items():
        bed = readings[key]
        bed["PhaseAttribution"] = "ambiguous"
        bed["Reference"] += ". Marine correlation: " + note
    readings.update(index(rows(PIN / "airport-windows.csv"), "EvidenceID"))
    readings.update(index(rows(PIN / "farm-sections.csv"), "EvidenceID"))
    return list(readings.values())


def pinatubo_survey(phases):
    """Sum disjoint beds at a shared section, retaining one visit per position."""
    selected = []
    seasons = {}
    for r in phases:
        key = r["SectionID"]
        if key in {"H01-03", "H01-05", "H01-28"} or key.endswith(("-b", "-c")):
            continue  # prefer original measured core or pit a to closely spaced replicates
        if key in {"K-26", "K-41"}:
            continue  # June C2 alone equals or exceeds the separate December A+B+C1
        if key.startswith("K-"):
            # Fig. 3 has the same 52 markers in all panels. Compare visit tags
            # independently of the section ID to catch substitutions between visits.
            visit = r["Reference"].split(", ")[2]
            if visit not in {"June", "December"} or seasons.setdefault(key, visit) != visit:
                raise ValueError(f"Inconsistent Koyaguchi survey date at {key}")
        if key.startswith(("W04-", "WW-")):
            # The single-field edition cites the bulk measurement or grouped range.
            r = dict(r, Reference=r["Reference"].partition(". Marine correlation: ")[0])
        selected.append(r)
    return list(section_survey(selected))


TAUPO = DATA / "audits/taupo-232"
HATEPE = "HaA+HaB+HaC+HaD"
ROTONGAIO = "RnA+RnB+RnC+RnD+RnE+RnF+RnG1+RnG2+RnG3"
PLINIAN = "Y5base+Y5main"


def initial_ash():
    """Wilson & Walker Fig. 4. Read only the station dots, using the yard grid of Fig. 2."""
    import numpy as np
    from pyproj import Transformer

    # Fit eastings and northings independently. Withhold two ticks per axis.
    def register(ticks):
        xyz = np.asarray(ticks)
        design = np.column_stack((xyz[:, :2], np.ones(8)))
        use = np.array([True, False, True, True, True, True, False, True])
        coeff = np.linalg.lstsq(design[use], xyz[use, 2], rcond=None)[0]
        if max(abs((design @ coeff - xyz[:, 2])[~use])) > 20:  # NZGD49 yards
            raise ValueError("Check Fig. 4 registration against the independent ticks")
        return coeff

    east = register([(x, y, 340000 + 10000*i)
                     for y, strip in [(613, [1094, 1684.5, 2276, 2862.5]),
                                      (3018, [1097, 1688.5, 2276.5, 2865.5])]
                     for i, x in enumerate(strip)])
    north = register([(x, y, 440000 - 10000*i)
                      for x, strip in [(880, [708.5, 1291.5, 1876, 2462]),
                                       (3424, [713.5, 1297, 1881, 2466])]
                      for i, y in enumerate(strip)])
    # Inverse North Island Grid (EPSG:27291), then NZGD49 to WGS 84 (2).
    inverse = Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=0.914398414616029 +xy_out=m "
        "+step +inv +proj=tmerc +lat_0=-39 +lon_0=175.5 +k=1 +x_0=274319.524384809 "
        "+y_0=365759.365846411 +ellps=intl +step +proj=push +v_3 +step +proj=cart +ellps=intl "
        "+step +proj=helmert +x=59.47 +y=-5.04 +z=187.44 +rx=-0.47 +ry=0.1 +rz=-1.024 "
        "+s=-4.5993 +convention=coordinate_frame +step +inv +proj=cart +ellps=WGS84 "
        "+step +proj=pop +v_3 +step +proj=unitconvert +xy_in=rad +xy_out=deg")
    for r in rows(TAUPO / "wilson-1985.csv"):
        xy = np.array([float(r["x"]), float(r["y"]), 1.])
        e, n = xy @ east, xy @ north
        lon, lat = inverse.transform(e, n)
        check = (round(e, 1), round(n, 1), round(lon, 7), round(lat, 7))
        if (check != tuple(float(r[k]) for k in ("east_yd", "north_yd", "lon", "lat"))
                or r["reread_cm"] != r["reading_cm"]):
            raise ValueError("Check initial ash mark " + r["mark"])
        if r["reading_cm"] not in ("T", "A"):
            yield r


def taupo_value(token, divisor):
    """Normalize mm or cm while retaining both endpoints and the direction of a bound."""
    value = token.removeprefix("?")
    if not value or value in ("-", "tr", "ab", "ne", "er", "u", "na", "rw", "nm",
                               "prox", "trans", "slope", "lake", "G5", "18?40", "50?90"):
        return None
    parts = value.lstrip("<>").split("-")
    low = min(Decimal(p.lstrip(">")) for p in parts) / divisor
    high = max(Decimal(p.lstrip(">")) for p in parts) / divisor
    if low == 0 or value.startswith("<"):
        return str(high), dict(kind="upper_limit")
    if ">" in value:
        return str(low), dict(kind="lower_limit")
    if len(parts) == 2:
        return str(low), dict(kind="interval", upper=str(high))
    return str(low), {}


def taupo_phases(reported):
    """Disjoint Unit Y airfall packages. Keep a common origin and separate physical logs."""
    from pyproj import Transformer
    from benchmarks.nz_airfall import NZMG

    vent = reported[0]["Vent Lon"], reported[0]["Vent Lat"]
    utm = Transformer.from_crs(32760, 4326, always_xy=True)
    primary = index(reported, "EvidenceID")

    def bed(key, site, xy, code, package, token, source, divisor=1):
        parsed = taupo_value(token, divisor)
        if parsed is None:
            return
        cm, options = parsed
        if package == "undifferentiated":
            options.update(scope="undifferentiated_distal", attribution="unknown")
        elif "+" in package:
            options.update(scope="phase_subset")
        if "|" in package:
            options.update(attribution="ambiguous")
        yield phase_row(key + "-" + code, key, site, *xy, vent, package, cm, source, **options)

    for r in initial_ash():
        k = r["mark"]
        yield from bed(k, "Initial ash " + k, (r["lon"], r["lat"]), "Y1", "Y1", r["reading_cm"],
                       f"Wilson & Walker (1985) Fig. 4 dot {k} at ({r['x']}, {r['y']})")

    logs = index(rows(TAUPO / "localities.csv"), "id")
    smith = index(rows(TAUPO / "smith-phases-mm.csv"), "locality")
    if list(smith) != [str(i) for i in range(1, 199)]:
        raise ValueError("Incomplete Smith register")
    for r in smith.values():
        i = int(r.pop("locality"))
        k = f"RNC-{i:03}"
        log = logs[k]
        xy = log["longitude"], log["latitude"]
        source = f"Smith (1998) App. 1 p. {312+(i-1)//67} site {i}"
        for code, token in r.items():
            if code == "RnC":
                archived = log["appendix_rn_c_mm"].removesuffix(".").replace("?trace", "?tr")
                if token != archived and (archived or token not in {"na", "ne", "er", "lake", "slope", "u"}):
                    raise ValueError(f"Check Smith row alignment at {k}")
                if k in primary:  # Includes the one mapped interval at locality 165.
                    yield reported_bed(primary[k], vent, primary[k]["Reference"], "RnC")
                continue
            if i == 29 and code in ("HaA", "HaB"):
                continue  # struck entries
            phase = {"RnG": "RnG1+RnG2+RnG3", "Ha_bulk": HATEPE, "Rn_bulk": ROTONGAIO}.get(code, code)
            value = ">" + token if i in (135, 138) and code == "Rn_bulk" else token
            yield from bed(k, log["site"], xy, code, phase, value, f"{source} {code} {token} mm", 10)

    for r in rows(TAUPO / "tapscott.csv"):
        xy = tuple(f"{v:.7f}" for v in utm.transform(float(r["easting"]), float(r["northing"])))
        j = r["J"]
        k = "T23-" + (r["exposure"] or "J" + j)
        source = f"Tapscott (2023) App. J row {j} and Fig. 3.2"
        for code, part in zip(("RnG1", "RnG2", "RnG3", "Y5base"), ("lower", "middle", "upper", "base")):
            token = r[part]
            if token == "a":
                continue
            # Trace is explicitly <1 mm. The basal Y5 ash may include a density current.
            value = "<1" if token == "t" else ("<" if part == "base" else "") + token
            yield from bed(k, k, xy, code, code, value, f"{source} {part} {token} (mm)", 10)
        if r["main_min_cm"]:
            # App. A starts at the base of G and can include early flow units.
            g = sum(Decimal(r[k]) for k in ("lower", "middle", "upper") if r[k] != "a")
            available = Decimal(r["package_cm"]) - (g + Decimal(r["base"])) / 10
            if not 0 < Decimal(r["main_min_cm"]) <= available:
                raise ValueError(f"Recheck the fall and flow split at {k}")
            yield from bed(k, k, xy, "fall", "Y5main", ">" + r["main_min_cm"],
                           f"Tapscott (2023) Apps. A–B, §§3.2, 5.2 exposure {r['exposure']} after flow screen")

    for r in rows(TAUPO / "other-falls.csv"):
        coords = float(r["x"]), float(r["y"])
        if r["system"] != "WGS84":
            coords = {"UTM60S": utm, "NZMG": NZMG}[r["system"]].transform(*coords)
        xy = tuple(f"{v:.7f}" for v in coords)
        for code, phase in (("Y2", "Y2"), ("Ha", HATEPE), ("Rn", ROTONGAIO),
                            ("Y5", PLINIAN), ("distal", "undifferentiated")):
            yield from bed(r["id"], r["site"], xy, code, phase, r[code], r["reference"] + " " + code)

    coords = tuple(f"{v:.7f}" for v in NZMG.transform(2845400, 6214600))
    for code, phase, mm in (("1c", "Y2|" + HATEPE, "25"), ("1b", ROTONGAIO, "10"), ("1a", PLINIAN, "15")):
        yield from bed("TUT-4", "Lake Tūtira swamp core 4", coords, code, phase, mm,
                       f"Eden et al. (1993) Table 1 bed {code}, {mm} mm, V20/454146", 10)


    # Carter et al. Table 1 gives depths. Fig. 7A labels the compacted
    # samples separately from the uncompacted contours. R646 starts at core top.
    for core, lat_m, lon_m, top, base in (
            ("S936", (36, 22.7), (178, 57), 2, 6),
            ("R646", (36, 38.09), (177, 30), 0, 5),
            ("S932", (37, 15.08), (176, 11.9), 5, 20)):
        lon, lat = (f"{-d - m / 60:.7f}" for d, m in (lon_m, lat_m))
        key = "TP-" + core
        ref = (f"Carter et al. (1995), doi:10.1080/00288306.1995.9514637, Table 1, Figs. 1, 7A, "
               f"{core} Tp {top}–{base} cm. Compacted bed" +
               (", top recovery uncertain" if top == 0 else "") + ". Possible current modification.")
        yield phase_row(key, key, "NZOI " + core, lon, lat, vent, "undifferentiated",
                        str(base - top), ref, kind="measurement" if top else "lower_limit",
                        scope="undifferentiated_distal", attribution="unknown")

    # The late cloud fall is ash, separate from the ignimbrite.
    yield phase_row("TP-E4", "TP-E4", "Lake Rotokauri E4 Upper",
                    f"{175 + 11/60 + 47/3600:.7f}", f"{-37 - 45/60 - 40/3600:.7f}", vent,
                    "umbrella", "0.6", "Piva (2023), Victoria University of Wellington, Figs. 5.2–5.3, "
                    "pp. 194–195. 76–76.6 cm, probable late cloud ash.", attribution="ambiguous")
    # Two disjoint LT24 beds and the retained package at Waihau.
    yield from rows(TAUPO / "barker.csv")
    yield from rows(DATA / "audits/taupo-232/rijkse.csv")
    yield from rows(DATA / "audits/taupo-232/vucetich.csv")
    yield from rows(DATA / "audits/taupo-232/tongariro.csv")
    yield from rows(DATA / "audits/taupo-232/pacific.csv")
    # Paleosol-to-paleosol host, with no fall/flow split. See PULLAR.md.
    for r in rows(TAUPO / "pullar.csv"):
        key = r["SectionID"]
        # Outer contact picks and shortest compatible two-metre ruler,
        # rounded out to the next 5 cm. Each pick allows three pixels.
        span = int(r["Base_px"]) - int(r["Top_px"]) + 6
        ruler = int(r["Two_m_px"]) - int(r["Zero_px"]) - 6
        cm = 5 * -(-40 * span // ruler)
        if str(cm) != r["Upper_cm"] or min(span, ruler) <= 0:
            raise ValueError(f"Check Pullar contacts at {key}")
        yield phase_row(key, key, r["Site"], r["Lon"], r["Lat"], vent, "undifferentiated", str(cm),
                        f"Pullar (1980), NZ Soil Bureau Scientific Report 44, DOI 10.7931/DL1-SBSR-44, "
                        f"Fig. 8 p. {r['Page']}, section {r['Number']}, {r['Grid']}. "
                        f"Tp between Ka and {r['Below']}. Conditional ceiling from the full formation "
                        "including soil and possible flow. Assumes retention and compatible packing.",
                        kind="upper_limit", scope="undifferentiated_distal", attribution="unknown")
    yield from rows(TAUPO / "wairoa.csv")
    yield from rows(TAUPO / "deep-pits.csv")
    yield from rows(TAUPO / "iodp.csv")
    yield from rows(TAUPO / "tapapa.csv")


# Includes two northern Y6* beds bounded by soil on both sides.
TAUPO_RETAINED = {"TP-E4", "TP-LT24", "TP-WAI", "TP-Y6-4221", "TP-Y6-4274"}


def taupo_survey(phases):
    """Use the stronger retained minimum at two shared UTM references, without merging visits."""
    selected = {}
    pairs = ({"T23-E", "W20-2"}, {"T23-G", "W20-7"})
    for r in section_survey(phases, retained=TAUPO_RETAINED):
        pos = r["Lon"], r["Lat"]
        if pos in selected:
            prev = selected[pos]
            if ({prev["EvidenceID"], r["EvidenceID"]} not in pairs or
                    prev["Kind"] != "lower_limit" or r["Kind"] != "lower_limit"):
                raise ValueError(f"Review duplicate Taupō logs at {pos}")
            if Decimal(prev["Limit_cm"]) >= Decimal(r["Limit_cm"]):
                continue
            # Keep the selected log in source order.
            del selected[pos]
        selected[pos] = r
    return list(selected.values())


def askja_phases(reported):
    """Tie Fig. 10 by field marks and keep the named rim logs and eastern pits distinct."""
    from benchmarks.askja_airfall import LAYER_C, lonlat
    from benchmarks.askja_sections import opening_beds

    vent = reported[0]["Vent Lon"], reported[0]["Vent Lat"]
    for r in reported:
        yield reported_bed(r, vent, r["Reference"], "D")
        key = r["EvidenceID"]
        if key == "ASK-X1":
            for unit, low, high in reversed(list(opening_beds())):
                ref = f"Carey et al. (2010) Fig. 2b, X1 {unit}, scaled log. DOI 10.1007/s00445-009-0317-3"
                yield phase_row(key + "-" + unit, key, r["Site"], r["Lon"], r["Lat"], vent, unit,
                                str(low or high), ref, kind="interval" if low else "upper_limit",
                                upper=str(high) if low else None)
        # At 07-61, Meara (2011) Fig. 5.15 and p. 94 interpret C1 as
        # density-current material. Only D has a separate fallout depth.

    # Match in plate coordinates before assigning geographic positions. The
    # independent inset scales diverge even at repeated field marks.
    ties = index(rows(LAYER_C.parent / "coincidences.csv"), "C_id")
    stations = index(reported, "EvidenceID")
    used = set()
    for site in rows(LAYER_C / "localities.csv"):
        if not site["accepted_id"]:
            continue
        bed = locality_bed(site, vent, "", "C1|C1+C2ash", site["value_cm"],
                           site["reference"] + " Possible airborne C2 contribution per Carey et al. (2010).",
                           attribution="ambiguous", scope="phase_subset")
        tie = ties[site["id"]]
        if tie["decision"] == "pair":
            key = tie["D_id"]
            if key in used or not key.startswith("ASK-D-") or tie["panel"] != site["panel"]:
                raise ValueError(f"Check Fig. 10 registration for {key}")
            used.add(key)
            bed.update(SectionID=key, **{k: stations[key][k] for k in ("Site", "Lon", "Lat")})
            bed["Reference"] += f" Fig. 10b–a overlay ties this dot to {key} ({tie['dist_px']} px)."
        yield bed
    yield phase_row("ASK-SG25", "ASK-SG25", "SG-25, Hafnargata, Seyðisfjörður", "-13.9966", "65.2627",
                    vent, "undifferentiated", "2", "Knudsen & Larsen (2013) RH-21-2013, Figs. 14, 17 and "
                    "SG-25 description. A-1875 at 75 cm depth. IS 50V Austurvegur–Fossgata junction.",
                    scope="undifferentiated_distal", attribution="unknown")
    # Outer limits on intact *preserved* layers. A reported depth through
    # the ash need not mark its top. Never substitute that depth for thickness.
    kl = "Knudsen & Larsen (2013), RH-21-2013"
    hh = "Helgason & Hjartarson (2018), JKH/AH/2018-01, Table 1"
    for number, site, east, north, cap, ref in (
        (21, "Múlavegur", 733113, 537876, 87 - 10,
         f"{kl} Fig. 9, between gravel and older ash. Approximate lot by numbers 41 and 30."),
        (24, "Leikvöllur", 733317, 538355, 94 - 3 - 8 - 15,
         f"{kl} Fig. 13, upper 94 cm less three debris beds. Near Austurvegur 34 and Brekkuvegur 3."),
        (28, "Botnar", 733981, 538168 - 20, 20,
         f"{kl} Fig. 16, enclosed in 20 cm of soil. 20 m S of SB-09, Guðmundsson et al. (2003) App. 3."),
        (34, "Fjarðarbakki", 732687, 538185, 24,
         f"{hh}, Fig. 8. Ash at 15 cm above a 24–35 cm debris bed."),
        (35, "Hamrabakki", 732622, 538196, 19,
         f"{hh}, Fig. 9. Ash at 14 cm above a 19–24 cm debris bed."),
    ):
        key = f"ASK-SG{number}"
        lon, lat = lonlat(complex(east, north))
        yield phase_row(key, key, f"SG-{number}, {site}, Seyðisfjörður", f"{lon:.9f}", f"{lat:.9f}",
                        vent, "undifferentiated", str(cap), f"Preserved A-1875 ceiling, SG-{number}. {ref}",
                        kind="upper_limit", scope="undifferentiated_distal", attribution="unknown")


def pozpetr_position():
    """Locate the named 1982 core despite invalid sexagesimal print in Nooren et al. (2009)."""
    import numpy as np
    from pyproj import Geod

    # Nooren et al. (2017), Fig. 2b and Table A2. Pixel frame in sections/README.md.
    geod = Geod(ellps="WGS84")
    center = (-92.52, 18.5)
    pixels, controls = [], []
    for x, y, lon, lat in (
        (867, 95, -92.594, 18.595), (855, 285, -92.575, 18.549), (820, 190, -92.595, 18.568),
        (301, 108, -92.733, 18.530), (312, 148, -92.726, 18.522), (322, 181, -92.719, 18.515),
        (102, 297, -92.761, 18.463), (74, 459, -92.749, 18.422),
    ):
        az, _, distance = geod.inv(*center, lon, lat)
        controls.append(distance * 1j * np.exp(-1j * np.radians(az)))
        pixels.append(complex(x - 941, 545 - y))  # named dot, south of 336 and north of PP1
    scale, offset = np.linalg.lstsq(np.c_[pixels, np.ones(len(pixels))], controls, rcond=None)[0]
    if max(abs(np.array(pixels) * scale + offset - controls)) > 60:
        raise ValueError("Check the delta station markers against Table A2")
    lon, lat, _ = geod.fwd(*center, 90 - np.angle(offset, deg=True), abs(offset))
    return tuple(f"{np.trunc(x * 1e9) / 1e9:.9f}" for x in (lon, lat))


def chichon_phases(reported):
    """Preserve the Carey stations and locate added sections by distance and mapped bearing."""
    from math import atan2, degrees
    from pyproj import Geod

    vent = reported[0]["Vent Lon"], reported[0]["Vent Lat"]
    geod = Geod(ellps="WGS84")

    def position(km, x, y, center=(492.6, 427)):
        angle = degrees(atan2(float(x) - center[0], center[1] - float(y)))
        lon, lat, _ = geod.fwd(*map(float, vent), angle, float(km) * 1000)
        return f"{lon:.9f}", f"{lat:.9f}"

    for r in reported:
        # Carey & Sigurdsson (1986), p. 130. Later currents eroded proximal B.
        _, _, distance_m = geod.inv(*map(float, vent), float(r["Lon"]), float(r["Lat"]))
        if distance_m < 8000:
            r = dict(r, Thickness="", Kind="lower_limit", Limit_cm=r["Thickness"],
                     Reference=r["Reference"] + " Proximal erosion minimum, p. 130 (within 8 km).")
        yield reported_bed(r, vent, r["Reference"], "B")
    for log in rows(DATA / "audits/el-chichon-1982/sections/logs.csv"):
        panel, number, km = log["Figure"], log["Log"], log["km"]
        if not any(log[col] for col in ("Early_cm", "B_cm", "C_cm")):
            continue
        station = number if number != "3b" else f"{number}-{km}"
        key = "EC-SM-" + station
        site = f"Section {number}, {km} km"
        center = (180, 235) if number == "125" else (492.6, 427)
        xy = position(km, log["x"], log["y"], center)
        source = ("Scolamacchia & Macías (2005), 10.22201/igc.20072902e.2005.2.852"
                  if panel.startswith("4") or panel == "Table 2" else "Scolamacchia Ruffino (2005), UNAM TES01000345305")
        locator = panel if panel == "Table 2" else f"Fig. {panel}"
        for bed, column in (("A", "Early_cm"), ("B", "B_cm"), ("C", "C_cm")):
            if cm := log[column]:
                early = bed == "A"
                # S1 can strip A2 and cut into A1. Respect scoured contacts below
                # S1-0, S2 and S3 (Table 2, pp. 166, 169 and thesis pp. 55, 78–81).
                uncertain = early and number in {"3b", "5", "10", "52", "76", "104", "106"}
                phases = "A1+A2" if early else bed
                eroded = ((early and number in {"10", "52", "76"})
                          or (bed == "B" and number in {"107", "3b", "67", "82", "84", "90", "104"})
                          or (bed == "C" and number == "107"))
                if early and number == "52":
                    cm = "13"  # Lower of the two published values for the eroded bed.
                yield phase_row(f"{key}-{bed}", key, site, *xy, vent, "A1|A1+A2" if uncertain else phases, cm,
                                f"{source}, {locator}, {site}, fall {bed}. {log['Decision']}.",
                                kind="lower_limit" if eroded else "measurement",
                                scope="phase_subset" if early else "single_phase",
                                attribution="ambiguous" if uncertain else "certain")

    village = position(3.5, 611, 463)
    for trench, bed, cm in (("133", "A1", "10"), ("133", "B", "9"), ("134", "B", "10"), ("134b", "B", "10")):
        key = "EC-EG-" + trench
        yield phase_row(f"{key}-{bed}", key, f"Esquípula Guayabal trench {trench}", *village, vent, bed, cm,
                        "Scolamacchia & Schouwenaars (2009), 10.1029/2008JB005848, §§6–7, Figs. 3–4. "
                        f"Trench {trench}, {bed}. Former village proxy.",
                        kind="lower_limit" if (trench, bed) == ("133", "B") else "measurement")

    nicapa = ("-93.209998611", "17.423747500")
    tectuapan = ("-93.159390000", "17.445795833")
    for profile, site, xy, lo, hi in (
        ("I", "NNE flank", position(5.2, 346, 628, (317, 782)), "18", "21"),
        ("II", "Nicapa", nicapa, "11", "14"),
        ("III", "Tectuapan", tectuapan, "5", "8"),
    ):
        key = "EC-SR-" + profile
        yield phase_row(key, key, f"Profile {profile}, {site}", *xy, vent, "A1", lo,
                        f"Sánchez-Rubio (1985), pp. 48–49, Figs. 1 and 3, dot {profile}. "
                        "28–29 March layer A, graphical interval.", kind="interval", upper=hi)

    sean = "Smithsonian SEAN 7(3), 10.5479/si.GVP.SEAN198203-341120"
    yield phase_row("EC-APR3", "EC-APR3", "Nicapa, 3 April", *nicapa, vent, "A2", "7.5",
                    f"{sean}. New ash before the evening explosions. Assignment by timing, town proxy.")
    for key, site, xy, cm, high, ref in (
        ("EC-NIC", "Nicapa", nicapa, "25", "40", f"{sean}. Airfall after 4 April, flagged by SEAN."),
        ("EC-OST", "Ostuacán", ("-93.337136389", "17.405591111"), "15", "20",
         f"{sean}. Tephra after 4 April, distinct from 15 cm clasts."),
        ("EC-TEC", "Tectuapan", tectuapan, "15", None,
         "Hernández Galván (2018), UNAM 0772393, p. 52. Up to 15 cm of ash in 1982."),
    ):
        yield phase_row(key, key, site, *xy, vent, "undifferentiated", cm, ref + " Town proxy.",
                        kind="interval" if high else "upper_limit", upper=high,
                        scope="undifferentiated_distal", attribution="unknown")
    yield phase_row("EC-POZ", "EC-POZ", "Pozo Petrolero, Tabasco", *pozpetr_position(),
                    vent, "undifferentiated", "0.1", "Nooren et al. (2009), Geofísica Internacional 48, "
                    "pp. 99, 109. 1982 bed ~1 mm at ~1 cm depth. Pozpetr on Nooren et al. (2017) Fig. 2b.",
                    scope="undifferentiated_distal", attribution="unknown")


def hudson_southern_support(source):
    """Attach the original local spread and contact evidence to the station mean."""
    grass = {
        "CCL1": "Diffuse top under turf, sharp base on brown fibres (row 38).",
        "CCL2": "Diffuse top under turf, sharp base on clay (row 50).",
        "CCL3_G01": "Both contacts diffuse in short meadow cover.",
        "CCL3_G03": "Possible periodic flooding. Retention uncertain.",
        "CCL3_G04": "Possible surface wash at the meadow edge. Retention uncertain.",
        "CCL3_G05": "Cover like G01. Contacts inferred from the pit protocol.",
        "CCL3_G06": "Cover like G01. Contacts inferred from the pit protocol.",
        "CCL3_G07": "No individual contact note. Coverage inferred from the pit protocol.",
    }
    cores = {
        "CCL1": "Organic cover over ash on clay (rows 24–29).",
        "CCL2": "Generally sharp contacts between organic cover and clay (row 30).",
        "CCL3_01": "Organic cover and generally sharp base on dark mud.",
    }
    support = {}
    for land in (True, False):
        file = "terrestrial_measurements.csv" if land else "lake_core_measurements.csv"
        for r in rows(source / file):
            code = r["Sample_ID" if land else "Core_ID"]
            if not code.startswith("CCL") or code == "CCL3_G02":  # investigator discard
                continue
            lake, site = code.split("_")
            column = "Thickness measurement" if land else "Thickness"
            mm = [int(r[f"{column} {i} (mm)"]) for i in range(1, 5) if r[f"{column} {i} (mm)"] != "NA"]
            if not land:
                method = f"Core in {r['Depth of lake at core location']} m of water"
                note = cores.get(lake, cores.get(code, "Contacts inferred from the coring protocol."))
            elif site.startswith("G"):
                method = "Grass pit"
                note = grass[lake] if lake in grass else grass[code]
                if code == "CCL2_G01":
                    note += " Faces average 106.25 mm, sheet mean 114 mm."
            else:
                method = "Exposed face under shrub cover"
                if code == "CCL2_S06":
                    note = "40° slope. Retention uncertain."
                elif lake == "CCL1":
                    note = ("Includes basal fine and upper coarse ash." if int(site[1:]) <= 3
                            else "One coarse layer (rows 47–49).")
                else:
                    note = "Dry ash precluded a turf block."
            if len(mm) == 1:
                span = f"one extruded reading of {mm[0]} mm"
            elif len(mm) == 2 and mm[0] == mm[1]:
                span = f"both readings {mm[0]} mm"
            else:
                span = f"{len(mm)} readings spanning {min(mm)}–{max(mm)} mm"
            key = ("H91-T-" if land else "H91-C-") + code
            support[key] = f"{method}, {span}. {note}"
    return support


def hudson_northern_support(source):
    """Join one account of the four local readings to each retained northern bed."""
    notes = index(rows(DATA / "audits/hudson-1991/northern.csv"), "Station")
    support = {}
    for land in (True, False):
        file = "terrestrial_measurements.csv" if land else "lake_core_measurements.csv"
        column = "Thickness measurement" if land else "Thickness"
        for r in rows(source / file):
            code = r["Sample_ID" if land else "Core_ID"]
            if code not in notes:
                continue
            mm = [int(r[f"{column} {i} (mm)"]) for i in range(1, 5)]
            if min(mm) <= 0:
                raise ValueError(f"Missing thickness for {code}")
            if land:
                method = "Four pit faces"
            else:
                depth = r["Depth of lake at core location"]
                method = "Four core readings" + (f" in {depth} m of water" if depth != "NA" else "")
            key = ("H91-T-" if land else "H91-C-") + code
            support[key] = f"{method}, {min(mm)}–{max(mm)} mm. " + notes.pop(code)["Qualification"]
    if notes:
        raise ValueError(f"Unmatched Hudson observations: {sorted(notes)}")
    return support


def hudson_columns(vent, units):
    """Check the Phase II packages against the contiguous Fig. 2 layer readings."""
    folder = DATA / "audits/hudson-1991"
    heights = {}
    top = {}
    for row in rows(folder / "scasso-layers.csv"):
        site = row["Column"]
        base, y = Decimal(row["Base_y"]), Decimal(row["Top_y"])
        if top.get(site, base) != base or y >= base:
            raise ValueError(f"Check Hudson contacts at {site}")
        top[site] = y
        if row["Layer"] == "10":  # wind drift over Chile Chico
            continue
        heights[site] = heights.get(site, 0) + Decimal(row["Thickness_cm"])
    columns = index(rows(folder / "scasso.csv"), "EvidenceID")
    for key, field in columns.items():
        site = field["Site"]
        if site in heights and heights[site] != Decimal(field["Lower_cm"]):
            raise ValueError(f"Check Hudson column at {site}")
        upper = field["Upper_cm"] or None
        columns[key] = phase_row(
            key, key, field["Site"], field["Lon"], field["Lat"], vent,
            "+".join(units), field["Lower_cm"], field["Reference"],
            kind="interval" if upper else "measurement", upper=upper, scope="phase_subset")
    return columns


def hudson_phases(reported):
    """Separate the northern fall and the southeast sequence, using only solid internal ties."""
    from pyproj import Geod

    vent = reported[0]["Vent Lon"], reported[0]["Vent Lat"]
    source = DATA / "sources/hudson-1991"
    support = hudson_southern_support(source) | hudson_northern_support(source)
    units = ("II-A", "II-B", "II-C", "II-late")
    # Kratzmann et al. (2010) Fig. 10. Index of the next package and contact y,
    # measured down from the top. D and the overlying beds stay together.
    contacts = {
        "28": [(1, 956.5), (2, 887.5)],
        "29": [(1, 942.5), (2, 882.5)],
        "30": [(1, 1037.5), (2, 819), (3, 623.5)],
        "31": [(1, 932.5), (2, 643.5), (3, 542.5)],
        "17": [(1, 1108.5), (2, 863.5), (3, 768.5)],
        "32": [(1, 1095.5), (2, 925.5), (3, 873.5)],
        "33": [(1, 1105.5)],
    }
    columns = hudson_columns(vent, units)
    logs = index(rows(source / "Kratzmann-F10.csv"), "Locale")
    for r in reported:
        key = r["EvidenceID"]
        ref = r["Reference"]
        if key in support:
            ref += ". " + support.pop(key)
        if key == "H91-T-LS_G04":
            continue  # Field sheet row 29 explicitly records reworking.
        if key in columns:
            # Retain the original survey order and locality for both town proxies.
            column = columns.pop(key)
            if any(column[k] != r[k] for k in ("Lon", "Lat", "Site")):
                raise ValueError(f"Reconcile the Hudson locality at {key}")
            yield column
            continue
        if key == "H91-T-LLP_W02":
            # Two of the four faces include 10 mm of undated basal ash.
            yield phase_row(key, key, r["Site"], r["Lon"], r["Lat"], vent, "undifferentiated", "4.6",
                            ref,
                            kind="interval", upper="5.1", scope="undifferentiated_distal", attribution="unknown")
        elif key.startswith(("H91-T-", "H91-C-")) or key == "H91-LJe14B-E1":
            yield reported_bed(r, vent, ref)
        elif key.startswith("H91-K") and key[5:] in contacts:
            number = key[5:]
            # Round cumulative heights on the same half-cm scale as the
            # original total before differencing. Each contact is used once.
            start, bottom = 0, 0
            for end, y in contacts[number] + [(len(units), float(logs[number]["top_y"]))]:
                height = round((float(logs[number]["base_y"]) - y) * 160 / 1077) / 2
                label = "+".join(units[start:end])
                yield phase_row(key + "-" + units[start], key, r["Site"], r["Lon"], r["Lat"], vent,
                                label, f"{height - bottom:g}", ref + f". {label} to y={y:g} px.",
                                scope="single_phase" if end == start + 1 else "phase_subset")
                start, bottom = end, height
            if bottom != float(r["Thickness"]):
                raise ValueError(f"Check Phase II column height at {key}")
        else:
            yield reported_bed(r, vent, ref + ". Phase II package.", "+".join(units))

    # LS01 lacks a field reading. The registered sample and the independent
    # 55 mm circle in the northern survey agree (see the Laguna Serena audit).
    ls, = (r for r in rows(source / "lake_core_measurements.csv") if r["Core_ID"] == "LS01")
    if ls["Mean thickness (mm)"] != "NA" or ls["Sample collected?"] != "Y":
        raise ValueError("Check the published LS01 field record")
    yield phase_row("H91-C-LS01", "H91-C-LS01", "Laguna Serena LS01", ls["E"], ls["N"], vent,
                    "undifferentiated", "5.5",
                    "Lawson et al. (2024), lake_core_measurements.csv row 2, LS01. Inferred from "
                    "Streeter (2023), doi:10.58052/IERTS0001 and Streeter et al. (2024), "
                    "doi:10.3389/feart.2024.1433960, §3.3, Fig. 5A.",
                    scope="undifferentiated_distal", attribution="unknown")

    naranjo = "Naranjo, Moreno & Banks (1993), Boletín 44"
    yield phase_row("H91-PC", "H91-PC", "Puerto Chacabuco", "-72.81667", "-45.46667", vent, "I", "0.5",
                    naranjo + ", pp. 11, 30. 5–7 mm on 8–9 August. GeoNames 3950166.",
                    kind="interval", upper="0.7")
    yield phase_row("H91-PA", "H91-PA", "Puerto Aysén", "-72.69184", "-45.40303", vent, "I", "0.5",
                    naranjo + ", pp. 11, 30. 5 mm in 16 hours. GeoNames 3874997.")

    for t in rows(source / "related-reports.csv"):
        if t["profile"] != "Partial report during ashfall":
            continue
        cm = t["raw_cm"]
        yield phase_row(t["id"], t["id"], t["site"], t["longitude"], t["latitude"], vent,
                        "II-in-progress", cm.lstrip("<"), naranjo + ", pp. 19–20. 13 August, 10:30 local."
                        + " Possible II-A with earlier fallout. Kratzmann et al. (2010), pp. 339–340, 349, 351."
                        + " Superseded in the map by " + t["linked"] + ".",
                        kind="upper_limit" if cm.startswith("<") else "measurement",
                        scope="phase_subset", attribution="ambiguous")

    # Saba & de Lamo (1994), Fig. 1 and pp. 115–116. The three locations
    # represent field areas. The site 3 proxy is south toward La Vizcaína.
    geod = Geod(ellps="WGS84")
    town = (-70.92574, -46.59050)
    bearing, _, _ = geod.inv(*town, -70.94233, -47.12446)
    lon, lat, _ = geod.fwd(*town, bearing, 54000)
    for number, site, x, y, low, high, note in (
        (2, "Jeinimeni alluvial plain", "-71.666667", "-46.550000", "19", "27",
         "Mounds to intermounds. Paso Río Jeinemeni proxy (1997 bilateral agreement, p. 5)."),
        (3, "Valley north of La Vizcaína", f"{lon:.6f}", f"{lat:.6f}", "3", None,
         "Intermound bed, 54 km south of Perito Moreno toward GeoNames 3847162."),
        (4, "Estancia La Frisia", "-70.03772", "-47.21289", "4", "11",
         "Intermounds to mounds. Ranch proxy, GeoNames 3851171."),
    ):
        key = f"H91-SD{number}"
        yield phase_row(key, key, site, x, y, vent, "undifferentiated", low,
                        f"Saba & de Lamo (1994), pp. 115–116, Fig. 1 site {number}. {note}",
                        kind="interval" if high else "measurement", upper=high,
                        scope="undifferentiated_distal", attribution="unknown")


    # Stern et al. (2016) Table 1 locates the B core only.
    key = "H91-PC0607B"
    yield phase_row(key, key, "Anónima bog PC0607B", "-72.373025000", "-47.245500000", vent,
                    "undifferentiated", "1",
                    "Stern et al. (2016), doi:10.5027/andgeoV43n1-a01, §3.3, Table 1, Anónima PC0607B T1 "
                    "at 7–8 cm, 1 cm. Table 7 analyses PC0607A, 5–6 cm.",
                    scope="undifferentiated_distal", attribution="unknown")

    # Wils et al. Fig. 9. Bound the red marker at the AY20 depth scale.
    # The offset to the truncated MD07-3117 top is not a thickness.
    key = "H91-AY20"
    yield phase_row(key, key, "Aysén Fjord AY20", "-72.949", "-45.435", vent,
                    "undifferentiated", "1.5",
                    "Wils et al. (2020), doi:10.1029/2020JB019405, Figs. 2 and 9, pp. 5–6, 13–14. "
                    "AY20 gravity core, 1991 Hudson ash at about 19–21 cm. Interpreted 1.5–2.5 cm "
                    "from the correlation band. Map position. MD07-3117 corroborates the correlation.",
                    kind="interval", upper="2.5", scope="undifferentiated_distal", attribution="unknown")

    # The two grass pits have a distinct coarse layer despite soil admixture.
    # Use the published whole-mm means across four faces at each station.
    for n, pit in enumerate(rows(source / "terrestrial_measurements.csv"), 2):
        code = pit["Sample_ID"]
        if code not in {"LM_G05", "LM_G06"}:
            continue
        key = f"H91-T-{code}"
        yield phase_row(key, key, f"Laguna Magdalena {code}", pit["E"], pit["N"], vent,
                        "undifferentiated", f"{int(pit['Mean_T (mm)']) / 10:g}",
                        f"Lawson et al. (2024), terrestrial_measurements.csv row {n}, {code}. "
                        f"{support.pop(key)} "
                        "Streeter et al. (2024), §§2.4, 3.2–3.3, 4.1 and Fig. 5A.",
                        scope="undifferentiated_distal", attribution="unknown")

    # Mixed layers in two Magdalena drives. Use the largest enclosing width,
    # conditional on retention and comparable packing (PHASES.md).
    for n, core in enumerate(rows(source / "lake_core_measurements.csv"), 2):
        code = core["Core_ID"]
        if code not in {"LM01a", "LM02"}:
            continue
        key = "H91-C-" + code
        mm = [int(core[f"Thickness {i} (mm)"]) for i in range(1, 5)]
        yield phase_row(key, key, f"Laguna Magdalena {code}", core["E"], core["N"], vent,
                        "undifferentiated", f"{max(mm) / 10:g}",
                        f"Lawson et al. (2024), lake_core_measurements.csv row {n}, {code}. "
                        f"{support.pop(key)} Streeter et al. (2024), §§2.4–2.5, 4.3 and Table 2. "
                        "Assume local retention within the mixed bed and compatible packing.",
                        kind="upper_limit", scope="undifferentiated_distal", attribution="unknown")

    if support:
        raise ValueError(f"Missing Hudson stations: {sorted(support)}")

    for field in rows(DATA / "audits/hudson-1991/Deruelle-1993.csv"):
        key = field["EvidenceID"]
        yield phase_row(key, key, field["Site"], field["Lon"], field["Lat"], vent, "+".join(units),
                        format(Decimal(field["Lower_m"]) * 100, ".0f"), field["Reference"],
                        kind="interval", upper=format(Decimal(field["Upper_m"]) * 100, ".0f"), scope="phase_subset")

    for field in rows(DATA / "audits/hudson-1991/fissure.csv"):
        key = field["EvidenceID"]
        yield phase_row(key, key, field["Site"], field["Lon"], field["Lat"], vent,
                        field["Phase"], field["Thickness_cm"], field["Reference"])

    yield from columns.values()

    # All visible beds were logged here. The August 8–9 fall went north of this trench.
    key = "H91-JA12"
    yield phase_row(key, key, "Juncal Alto bog", "-71.9438000", "-46.2515000", vent,
                    "+".join(units), "4",
                    "Lachowycz (2016), 10.5287/ora-jvy17qav5, Table S4.1 p. 266, JA12. "
                    "About 4 cm of white lapilli, base 6 cm. Fig. 4.2b(iii), pp. 117, 127, 129–130. "
                    "Phase II bed inferred to cover local fallout. Exclude older JA11.",
                    scope="phase_subset")

    for field in rows(DATA / "audits/hudson-1991/aysen-fields.csv"):
        key = field["EvidenceID"]
        upper = field["Upper_cm"] or None
        yield phase_row(key, key, field["Site"], field["Lon"], field["Lat"], vent,
                        field["Phases"], field["Lower_cm"], field["Reference"],
                        kind="interval" if upper else "measurement", upper=upper,
                        scope="phase_subset" if "+" in field["Phases"] else "single_phase")


def hudson_local_beds(phases):
    """Resolve the two logged textures at Laguna sin Nombre after survey replay."""
    land = index(rows(DATA / "sources/hudson-1991/terrestrial_measurements.csv"), "Sample_ID")
    pending = {"CCL1_S01", "CCL1_S02", "CCL1_S03"}
    for row in phases:
        code = row["SectionID"].removeprefix("H91-T-")
        if code not in pending:
            yield row
            continue
        pending.remove(code)
        source = land[code]
        readings = [int(source[f"Thickness measurement {i} (mm)"]) for i in (1, 2)]
        match = re.search(r"\((\d+) & (\d+) mm", source["Notes"])
        if not match or row["Phases"] != "undifferentiated":
            raise ValueError(f"Recheck the paired ash contacts at {code}")
        basal = list(map(int, match.groups()))
        upper = [x - y for x, y in zip(readings, basal)]
        # Round cumulative contacts to the field means' whole-millimetre scale.
        top = (sum(readings) + 1) // 2
        contact = (sum(basal) + 1) // 2
        if (min(basal + upper) <= 0 or top != int(source["Mean_T (mm)"])
                or Decimal(row["Thickness"]) * 10 != top
                or (source["E"], source["N"]) != (row["Lon"], row["Lat"])):
            raise ValueError(f"Reconcile the two faces at {code}")
        for unit, faces, width in (("basal", basal, contact), ("upper", upper, top - contact)):
            reference = (row["Reference"] + f" Local {unit} bed, {faces[0]} and {faces[1]} mm. "
                         "Rounded mean contacts. No pulse tie.")
            yield dict(row, EvidenceID=row["SectionID"] + "-" + unit, Phases=code + "-" + unit,
                       Thickness=str(Decimal(width) / 10), SequenceScope="phase_subset", Reference=reference)
    if pending:
        raise ValueError(f"Missing Laguna sin Nombre sections: {sorted(pending)}")


def hudson_glass(phases):
    """Apply glass correlations after reconstructing the original unsplit field survey."""
    beds = index([dict(r) for r in phases], "EvidenceID")
    ii = "II-A+II-B+II-C+II-late"

    def assign(key, contributor, evidence):
        bed = beds[key]
        if bed["Phases"] != "undifferentiated" or bed["PhaseAttribution"] != "unknown":
            raise ValueError(f"Recheck the unsplit Hudson bed at {key}")
        choices = ("I" if contributor == "I" else ii) + "|I+" + ii
        bed.update(SequenceScope="phase_subset", Phases=choices, PhaseAttribution="ambiguous",
                   Reference=bed["Reference"].rstrip(".") + ". " + evidence)

    assign("H91-AY20", "I", "Basaltic trachyandesite glass supports I, with II unresolved. "
           "Kratzmann (2009), doi:10.23860/diss-2317, p. 71.")
    assign("H91-LJe14B-E1", "II", "Also §§4.3, 5.1, pp. 6–7, 9. E1 at 4.5–5 cm, sharp base. "
           "Glass supports II, with I unresolved. Kratzmann (2009), doi:10.23860/diss-2317, p. 71.")
    sampled = set()
    for sample in rows(DATA / "audits/hudson-1991/glass.csv"):
        if sample["EarthChem"] != "yes" or sample["SESAR_year"] != "1991" or sample["Fitted"] != "yes":
            continue
        key = sample["FieldID"]
        if any(Decimal(sample[k]) != Decimal(beds[key][k]) for k in ("Lon", "Lat")):
            raise ValueError(f"Check Hudson sample {key}")
        if not (int(sample["LastRow"]) - int(sample["FirstRow"]) + 1 == int(sample["Analyses"])
                and int(sample["Accepted"]) >= int(sample["II_window"]) > 0 and sample["I_window"] == "0"):
            raise ValueError(f"Check the station glass analyses for {key}")
        assign(key, "II", f"Sample {sample['IGSN']}. Streeter (2024), doi:10.60520/IEDA/113146, "
               f"Analytical Data rows {sample['FirstRow']}–{sample['LastRow']}. "
               f"{sample['Accepted']} analyses after screening, median SiO₂ {sample['SiO2_median']} wt%. "
               "Glass supports II, with I unresolved.")
        sampled.add(key)

    # The original field logs tie a group of adjacent sections to a single
    # sampled horizon. Never propagate this inference through another link.
    cores = rows(DATA / "sources/hudson-1991/lake_core_measurements.csv")
    pits = rows(DATA / "sources/hudson-1991/terrestrial_measurements.csv")
    for link in rows(DATA / "audits/hudson-1991/horizon-links.csv"):
        key, anchor = link["FieldID"], link["SampleFieldID"]
        i = int(link["SourceRow"]) - 2
        source, column = (cores, "Core_ID") if key.startswith("H91-C-") else (pits, "Sample_ID")
        if (anchor not in sampled or key[:-2] != anchor[:-2] or i < 0
                or key[6:] != source[i][column]):
            raise ValueError(f"Check Hudson horizon link from {key} to {anchor}")
        assign(key, "II", link["Reference"])
    return list(beds.values())


def hudson_survey(phases):
    """Use the final surveys once, with no overlap from the 13 August reports."""
    final = (t for t in phases if t["Phases"] != "II-in-progress")
    for r in section_survey(final, retained={"H91-JA12"}):
        if r["EvidenceID"].startswith("H91-K"):
            number = r["EvidenceID"][5:]
            r["Reference"] = (f"Minimum from Phase II column L{number}, Kratzmann (2009), Appendix A, "
                              "Table 1.S1 and Fig. 3.10, Kratzmann et al. (2010), Fig. 10.")
        yield r


def package_sources(beds):
    """Cite the original survey columns once while summing the finer partition."""
    ids = {r["EvidenceID"] for r in beds}
    for r in beds:
        key = r["SectionID"]
        field = r["EvidenceID"].removeprefix(key + "-")
        if key.startswith("FJK98-") and ids == {key + "-pumice", key + "-scoria"}:
            # Both lithologies share one Koyama log. Keep the top-contact qualification.
            if field == "pumice":
                continue
            pumice = next(b for b in beds if b["EvidenceID"] == key + "-pumice")
            source, note = r["Reference"].split(" Overlying black scoria. No fixed alphabetic contacts. ")
            depth = r["Thickness"] or "at least " + r["Limit_cm"]
            yield f"{source} Pumice {pumice['Thickness']} cm and scoria {depth} cm. {note}"
            continue
        if r["EvidenceID"] == "RO-DF05-C" and "RO-DF05-B" in ids:
            continue  # DF05-B already cites both values from Table 2.
        if key.startswith("PC-"):
            if ((field == "C-D" and key + "-E-F" in ids)
                    or (field in {"K1", "K2"} and key + "-K3-K5" in ids)
                    or (key == "PC-070" and field == "K2" and "PC-070-K3" in ids)):
                continue
            if field in {"E-F", "K3-K5"} or r["EvidenceID"] == "PC-070-K3":
                yield r["Reference"].split(" (cm). ", 1)[0] + " (cm)"
                continue
        yield r["Reference"]


def section_survey(phases, *, use_coverage=False, retained=(), preserve_single=False,
                   bed_bounds=(), interim=()):
    """Single-field sensitivity. Select the strongest retained-package constraint per log."""
    groups = defaultdict(list)
    for r in phases:
        groups[r["SectionID"]].append(r)
    fields = ("EvidenceID", "Site", "Lon", "Lat", "Thickness", "Vent Lon", "Vent Lat",
              "Kind", "Limit_cm", "Lower_cm", "Upper_cm", "Reference")
    for key, group in groups.items():
        if key in {"IODP-U1426D", "AT-ODP798C"}:  # use fingerprinted U1426A once at Oki Ridge
            continue
        if key in {"AT-HS-B3", "AT-HS-C1", "AT-HS-M82"}:  # One graded log (B1) per Hosoike moor proxy in this survey.
            continue
        if key == "AT-KH79-3-L3":  # prefer the through-going C3 log at cruise station 3
            continue
        # One log per shared village proxy. Keep trench 133 and the directly surveyed
        # March profiles at Nicapa and Tectuapan. Other accounts stay in the register.
        if key in {"EC-EG-134", "EC-EG-134b", "EC-NIC", "EC-APR3", "EC-TEC"}:
            continue
        row = {k: group[0][k] for k in fields}
        row["EvidenceID"] = key
        if len(group) == 1 and key not in interim:
            bed = group[0]
            preserve = preserve_single and (
                bed["SectionCompleteness"] == "complete" or bed["Phases"] == "Spfa1_package")
            if (bed["SequenceScope"] == "undifferentiated_distal" or preserve
                    or key in bed_bounds or key == "PR126A-56"):
                yield row
                continue
        members = [r["Phases"] for r in group]
        # Competing readings of a package can share beds. Independent rows cannot.
        alternatives = [s.split("+") for label in members for s in label.split("|")]
        units = [set(label.replace("|", "+").split("+")) for label in members]
        if (any(len(s) != len(set(s)) for s in alternatives) or sum(map(len, units)) != len(set.union(*units))
                or len({(r["Site"], r["Lon"], r["Lat"]) for r in group}) != 1):
            raise ValueError(f"Repeated layer or inconsistent site at {key}")
        # No ceiling on a single component can cap a missing sequence.
        positive = [r for r in group if r["Kind"] != "upper_limit"]
        if not positive:
            continue
        low = sum(Decimal(r["Thickness"] or r["Lower_cm"] or r["Limit_cm"]) for r in positive)
        row.update(Thickness="", Lower_cm="", Upper_cm="", Kind="lower_limit", Limit_cm=str(low),
                   Reference="Minimum from " + " / ".join(package_sources(positive)))
        # With audited coverage the union of recorded parts can exhaust
        # the local sequence even when some eruptive units never arrived.
        if use_coverage:
            if len({r["SectionCompleteness"] for r in group}) != 1:
                raise ValueError(f"Conflicting coverage at {key}")
            whole = group[0]["SectionCompleteness"] == "complete"
            if whole and any(r["Kind"] == "lower_limit" for r in group):
                raise ValueError(f"Review open bound on complete stack at {key}")
        else:
            whole = set(members) in ({"AT1", "AT3", "AT4"}, {"AT1", "AT3+AT4"})
        if whole or key in retained:
            high = sum(Decimal(r["Thickness"] or r["Upper_cm"] or r["Limit_cm"]) for r in group)
            # Sumita reports both subunits in one shared citation.
            if set(members) == {"Aso-4l", "Aso-4u"}:
                reference, = {r["Reference"] for r in group}
            else:
                reference = "Retained package from " + " / ".join(package_sources(group))
            row.update(Limit_cm="", Reference=reference)
            if key == "SER-HOSB":
                # Prefer the authors' direct package range over rounded component sums.
                low, high = 12, 14
                row["Reference"] += ", measured lower succession a–d"
            if low == high:
                row.update(Kind="measurement", Thickness=str(low))
            else:
                row.update(Kind="interval", Lower_cm=str(low), Upper_cm=str(high))
        yield row


def calbuco_survey(phases):
    """Use the depth actually retained at each site. Contains data supplied by UKRI."""
    notes = index(rows(DATA / "audits/calbuco-2015/field-notes.csv"), "EvidenceID")
    checks = index(rows(DATA / "audits/calbuco-2015/survey-qualifiers.csv"), "EvidenceID")
    kal = index([r for r in rows(DATA / "audits/calbuco-2015/Segura-KAL.csv")
                 if r["decision"] in {"match", "add"}], "SectionID")
    for row in section_survey(phases, use_coverage=True, preserve_single=True):
        key = row["EvidenceID"]
        basis = date = qualifier = ""
        if key.startswith("V-"):
            field = notes.pop(key)
            date, qualifier = field["Measurement_date"], field["Preserved_note"]
            original, preserved = field["Original_mm"], field["Preserved_mm"]
            reference = row["Reference"]
            if not date or f"Table S3 D{field['S3_row']} " not in reference:
                raise ValueError(f"Check the Calbuco S3 reading at {key}")
            if field["Map_row"] and (f"CalbucoMapLocs row {field['Map_row']}." not in reference
                                      or field["Map_id"].removeprefix("AA-") != row["Site"]):
                raise ValueError(f"Check the CalbucoMapLocs join at {key}")
            if original and key != "V-CAL112":
                # F identifies the original reading in the ranges at CAL023–025.
                if (preserved and preserved != original
                        or Decimal(original) != 10 * Decimal(row["Thickness"] or row["Upper_cm"])):
                    raise ValueError(f"Reconcile original and retained thickness at {key}")
                basis = "original" if not preserved or "orig" in qualifier else "original = preserved"
            elif preserved or qualifier:
                # CAL112 has a separate original estimate. The surviving range
                # supplies only a floor for the complete airfall in this edition.
                basis = "preserved"
            if key in checks:
                check = checks.pop(key)
                if (any(check[k] != field[k] for k in ("S3_row", "Map_row"))
                        or not check["Qualification"] or not reference.endswith(check["Qualification"])):
                    raise ValueError(f"Check the Calbuco station qualifier at {key}")
                qualifier = ". ".join(filter(None, (qualifier, check["Qualification"])))
        elif key == "CAY17":
            basis, date = "Forest floor below mulch", "March 2017"
            qualifier = "Preserved thickness above older ash. No separate April pulse identified."
        elif key.startswith("C20-"):
            # Cottet pp. 25–26 and logs. The two mixed beds only cap the
            # Calbuco component under the stated retention assumptions.
            basis = "Lake core bed" if row["Kind"] == "measurement" else "Mixed lake bed"
            date = "February 2017" if key == "C20-CA1-C-T70" else "April 2016"
            qualifier = row["Reference"].split("195–196. ", 1)[1]
        elif key == "D18-MR":
            basis = "Upper ash above stony fill in four soil pits"
            qualifier = ("Single 3–5 cm plot estimate. Photographic dimensions include 2.5 and 6 cm. "
                         "Probable attribution, uncertain preservation.")
        elif key == "D18-TOT90217-T5":
            basis, date = "Lake core after extrusion", "February 2017"
            qualifier = "0–2 cm gray ash at the core top. Surface recovery uncertain."
        elif key == "L24-PIE1-10422-T7":
            basis, date = "Scaled core radiograph and plotted band", "April 2022"
            qualifier = "Inferred reading range. No separate pulse contacts."
        elif key == "GA-CALRO-2":
            basis, date = "logged fall beds", "06 Jan 2019"
        elif key in kal:
            field = kal.pop(key)
            if row["Kind"] != "measurement" or Decimal(row["Thickness"]) != Decimal(field["total_cm"]):
                raise ValueError(f"Reconcile Segura Tables 30–31 at {key}")
            basis, date = "logged fall beds", field["date"]
        elif key in {"TEPU-T5", "RO21-P6"} or key.startswith("RO-DF"):
            basis = "logged fall beds"
        row.update(Thickness_basis=basis, Measurement_date=date, Qualification=qualifier)
        yield row
    if checks:
        raise ValueError(f"Unmatched Calbuco station qualifiers: {sorted(checks)}")
    if kal:
        raise ValueError(f"Unmatched KAL stations: {sorted(kal)}")
    if notes:
        raise ValueError(f"Unmatched Calbuco field notes: {sorted(notes)}")


# Registered map and datum corrections from the outcrop crosswalk.
# Keep the opening GSJ locations independently checkable.
SHIKOTSU_POSITIONS = {
    "S063": (("144.647222222", "43.850000000"), ("144.6459", "43.8658")),
    "S066": (("142.797222222", "42.958333333"), ("142.9156", "43.0303")),
    "S067": (("143.130833333", "42.568888889"), ("143.1270", "42.5714")),
    "S069": (("141.820555556", "42.728333333"), ("141.8168", "42.7308")),
    "S071": (("141.169444444", "42.437500000"), ("141.1608", "42.4454")),
}


def check_outcrops(slug, phases, survey):
    """Check the Hokkaido field logs against both the bed and whole-site readings."""
    beds = index(phases, "EvidenceID")
    sites = index(survey, "EvidenceID")
    for field in rows(DATA / "audits" / slug / "outcrops.csv"):
        key = field["SectionID"]
        bed, site = beds[field["EvidenceID"]], sites[key]
        if any(field[k] != value for k, value in bed.items()):
            raise ValueError(f"Recheck the {slug} logged bed at {key}")
        if (site["Kind"], site["Limit_cm"]) != (field["SurveyKind"], field["SurveyLimit_cm"]):
            raise ValueError(f"Recheck the {slug} section bound at {key}")
        if slug == "shikotsu-1" and key in {"S071", "S072"}:
            # The field reference already explains the basal-fall minimum.
            site["Reference"] = field["Reference"]


def preserved_survey(slug, phases):
    """Expand an opening-fall field to the surviving airfall at each section."""
    if slug == "calbuco-2015":
        return list(calbuco_survey(phases))
    if slug == "shikotsu-1":
        # The A and F logs share a reach locator with the B log. Only the
        # continuous Fig. 8 B column contributes to the single-field minimum.
        # At GUIDE-3 only the A2 component is bounded. The 3 m composite
        # includes surge material and a truncated top.
        # At Shimamatsu the photograph bounds only the mixed basal package.
        phases = [r for r in phases if r["SectionID"] not in {"OPP-A", "OPP-F", "GUIDE-3", "A9"}]
        # These constraints apply to the local marker itself. Resolving possible
        # sources of its shards does not turn a core interval into a lower limit.
        return list(section_survey(phases, use_coverage=True, preserve_single=True,
                                   # At Tomakomai the measured Spfa1 package
                                   # may omit other fallout in the current area.
                                   interim={"K59-12"},
                                   bed_bounds={"S189", "S190", "S191", "S192", "S201"}))
    if slug == "tajogaite-2021":
        # Biass et al. (2024), Fig. 3a and supplement pp. 10 and 14.
        # The damaged roof log has incompatible component and package totals.
        # LP68 has unresolved exposure on a lava-surrounded property.
        phases = [r for r in phases if r["SectionID"] not in {"DSLP-6", "LP68"}]
        return list(section_survey(phases, use_coverage=True, preserve_single=True))
    if slug == "toya":
        # Candidate correlations do not divide the measured marker thickness.
        # Only the basal U1 beds beneath currents give new sequence minima.
        return list(section_survey(phases, use_coverage=True, preserve_single=True))
    if slug == "sakurajima-bunmei":
        # Matsumoto, Fig. 43. Only trench 6 brackets the thin white ash.
        # Keep 17-E as a second log within the same excavation footprint.
        # The four Kiriki logs also share one site proxy. Use Trench 10,
        # whose stated 25 cm confirms the GSJ representative reading.
        others = {"MAT-17E", "P3-KIRI-C11", "P3-KIRI-R13", "P3-KIRI-T15"}
        phases = [r for r in phases if r["SectionID"] not in others]
    if slug in {"sakurajima-satsuma", "sakurajima-bunmei", "hunga-2022"}:
        # Preserve the field team's undivided readings, including ranges and
        # ceilings. Two S2 columns bound the surviving fallout between PDCs.
        # Neither a bulk reading nor that sum establishes intact contacts.
        # A cap-only ceiling at either Araon box core cannot bound a
        # missing sequence. section_survey drops these partial ceilings.
        retained, incomplete = set(), set()
        if slug == "sakurajima-satsuma":
            # The 2004 Kiriki east wall represents the site in this survey.
            phases = [r for r in phases if r["SectionID"] not in {"P14-KIRI-T1", "P14-KIRI-T9"}]
            retained = {"S2-T8", "S2-T19"}
            # The Maeharawada wedge preserves only part of the local stack.
            incomplete.add("GSJ-1A-01")
        if slug in {"sakurajima-satsuma", "sakurajima-bunmei"}:
            # An interval on a surviving bed cannot cap the entire fall.
            incomplete.update(r["SectionID"] for r in phases
                              if r["SectionCompleteness"] == "partial" and r["Kind"] == "interval")
        return list(section_survey(phases, use_coverage=True, retained=retained,
                                   preserve_single=True, interim=incomplete))
    if slug == "fuji-1707":
        # Baba et al. (2022) §8.2. At MK-4 keep the 60 cm fall once.
        # The other three possible correlations are unsafe to add to it.
        phases = [r for r in phases if r["EvidenceID"] not in {"HO-B-040", "HO-C-040", "HO-D-040"}]
    # Reproduce the published single-field editions. Only these columns had
    # independent total evidence at publication. Subsequent judgments for
    # joint fitting do not turn published minimum readings into measurements.
    published_whole = {
        "fuji-1707": {"HO-006", "HO-028", "HO-072", "GS732-011202-2", "NK86", "YM", "YA-1", "MF20-01"},
        "cordon-caulle-2011": {"PC-001", "PC-005", "PC-066R", "PC-CC13MV", "PC-A25-CS"},
    }
    if slug in published_whole:
        interim = set()
        if slug == "fuji-1707":
            # Paired lithologies at a Tsuya or Koyama section, or the bounded
            # Akatsuka profile. Include village totals documented at or
            # after cessation. Preserve the earlier time-limited readings.
            published_whole[slug].update(r["SectionID"] for r in phases
                                         if r["SectionID"].startswith(("TS55-", "TK07-", "CD06-", "FJK98-"))
                                         and r["SectionCompleteness"] == "complete")
        if slug == "cordon-caulle-2011":
            # The January 2012 forest ranges predate the end of fallout.
            # Use one natural woodland reading at the shared Meliquina fix.
            interim = {"PC-C14-PU", "PC-C14-PC", "PC-C14-CHA"}
            phases = [r for r in phases if r["SectionID"] != "PC-B16-MEL-P"]
        return list(section_survey(phases, retained=published_whole[slug], interim=interim))
    return list(section_survey(phases, use_coverage=True))


def expanded_phase_bytes(slug, phases, survey):
    """Reconcile local stacks with the independently qualified expanded survey."""
    groups = defaultdict(list)
    for row in phases:
        groups[row["SectionID"]].append(row)
    minima = {r["EvidenceID"] for r in survey if r["Kind"] == "lower_limit"}
    complete, partial = set(), set()
    for key, beds in groups.items():
        if slug == "aira-osumi" and (
                key.startswith(("AT-J96-", "AT-GSJ-", "AT-KYO-", "AT-MD179-", "AT-AB12-", "AT-T82-", "AT-HON-", "AT-HKE", "AT-GS-OC-", "AT-KR07-"))
                or key.startswith(("AT-O92-", "AT-Y86-", "AT-SANK"))
                or key in {"AT-OJI", "AT-P2", "AT-SEKI", "AT-MT8-2"}
                or key in {"AT-AYA33", "AT-KASH94", "AT-NK7", "AT-HIKAMI", "AT-NEXCO20", "AT-OTSUBOBATA", "AT-KOZONO"}
                or key in {"AT-NKM-2", "AT-FUSEDAME", "AT-NJ88", "AT-MD01-2421", "JMA-V35"}):
            {"complete": complete, "partial": partial}[beds[0]["SectionCompleteness"]].add(key)
            continue
        units = {r["Phases"] for r in beds}
        if any(r["Kind"] == "lower_limit" for r in beds):
            continue  # phase_bytes preserves loss across the entire section.
        if slug == "taupo-232" and key in TAUPO_RETAINED:
            complete.add(key)
            continue
        # Whole local ash beds, independent of pulse identity. See Mazama/PHASES.md
        # for the contact pairs and reworked caps, and Morgan et al. (2023) Fig. 4.
        if slug == "mazama" and key in {
                "169S-1033B", "169S-1034B", "M2018-OVERLAND", "M2018-SOLDIER",
                "M1974-A", "M1974-B", "M1974-C", "NRCS-MOUNTWOW", "NRCS-UNICORNPEAK",
                "NRCS-STEIGER", "NRCS-SHUKASH", "NRCS-DEEPDISH",
                "NRCS-FREMKLE", "NRCS-WANOGA", "NRCS-SISTERS",
                "S2022-GOOSE", "D2025-LOST", "J1985-FLODELLE",
                "M2014-CLELAND-F", "S2009-FOY-A", "R2006-CYP-T", "R2006-CYP-W",
                "B2020-182", "B2020-183", "B2020-184", "B2020-247",
                "BBS2021", "SP2006-FLAT",
                "M2023-YL16-2C", "M2023-YL16-3A", "M2023-YL16-4C", "M2023-YL16-5A",
                "M2023-YL92-1A", "M2023-YL92-2A", "M2023-YL92-3A"}:
            complete.add(key)
            continue
        # Streeter §§2.3–2.4, 3.2–3.3 and Lawson's contact notes, plus Fagel
        # Fig. 2. The whole local layer can be visible without a pulse tie.
        if slug == "hudson-1991" and key in {
                "H91-C-LM06a", "H91-PC0607B", "H91-JA12",
                *(f"H91-T-CCL3_G{i:02d}" for i in (1, 5, 6, 7)),
                *(f"H91-T-CCL{lake}_S{i:02d}" for lake in (1, 2, 3)
                  for i in range(1, 7) if (lake, i) != (2, 6)),
                "H91-C-LS01", "H91-C-LS02", "H91-C-LS03", "H91-C-LS04", "H91-C-LS05a",
                "H91-C-LLP01", "H91-C-LLP02", "H91-C-LLP03a", "H91-C-LLP04",
                "H91-C-LLP05", "H91-C-LLP06", "H91-C-LM03", "H91-C-LM04", "H91-C-LM05",
                *(f"H91-C-CCL{lake}_{drive:02d}" for lake in (1, 2, 3) for drive in range(1, 7)),
                *(f"H91-T-CCL{lake}_G{pit:02d}" for lake in (1, 2) for pit in range(1, 7)),
                *(f"H91-T-LS_W{pit:02d}" for pit in range(1, 7)),
                "H91-T-LS_G05", "H91-T-LS_G06",
                "H91-T-LLP_G04", "H91-T-LLP_G06", "H91-T-LLP_W01", "H91-T-LM_W04",
                "H91-T-LS_G01", "H91-T-LS_G02", "H91-T-LS_G03", "H91-LJe14B-E1"}:
            complete.add(key)
            continue
        # B-Tm/two-phase/README.md records contacts for the Nakanishi
        # localities and the individual Japanese cores, independently of P1/P2.
        if slug == "b-tm" and key in {
                "old-046", "old-047", "old-043", "old-057", "old-074",
                "old-044", "old-059", "old-034", "naka-31",
                "old-033", "old-066", "old-067", "old-068", "old-080", "kase-nakanogawa",
                "SAKA-1", "WASH-2012", "jma-V01", "jma-V105", "oga-ni", "oga-san", "ogawara12",
                "ogawara95", "tashiro-core", "old-052", "old-082"}:
            complete.add(key)
            continue
        if slug == "aira-osumi" and key in {
                *(f"AT-BIW07-{i}" for i in range(2, 7)),
                "AT-20EEZ-1", "AT-01GHP-01", "AT-01GHP-02", "AT-01GHP-04", "AT-01GHP-05", "AT-01GHP-06", "AT-01GHP-07",
                "AT-03GHP-02", "AT-03GHP-03", "AT-03GHP-05", "AT-13PT-P4",
                "AT-P103", "AT-KH77-3-M3", "AT-KH79-3-C3", "AT-P124", "AT-P127", "AT-V28-268",
                "AT-T1", "AT-KH69-2-25", "AT-St.6920", "AT-KT84-14-P1", "AT-KH82-4-8",
                "AT-KH76-2-7", "AT-CSH1", "AT-MAT-T1", "AT-KT99-14-P11", "AT-KT96-17-P2",
                "AT-KUSADANIHARA", "MK09-20", "AT-IYO8", "AT-HAKOI", "AT-OD1", "AT-OD4",
                "AT-HS-B1", "AT-HS-B3", "AT-HS-C1", "AT-KR39E",
                "AT-HACHIHAM", "AT-YAMAKADO", "AT-HS-M82", "AT-IWAYA"}:
            complete.add(key)
            continue
        if all(r["SequenceScope"] == "undifferentiated_distal" for r in beds):
            continue
        if slug == "b-tm" and (units == {"P1", "P2"} or key == "old-008"):
            complete.add(key)  # Includes both DFH-6 layers assigned to P2.
        elif slug == "aira-osumi" and key != "SER-HOSB" and units in (
                {"AT1", "AT3", "AT4"}, {"AT1", "AT3+AT4"}):
            complete.add(key)
        elif (key in minima or slug == "hudson-1991"
              or (slug == "aira-osumi" and units == {"AT1"})
              or (slug == "taupo-232" and units == {"Y5base"})
              or (slug == "pinatubo-1991-layer-c" and units <= {"C1", "C2", "C1+C2"})):
            partial.add(key)
    # Infer the remaining local inventories from the survey context documented
    # in each case README. Never extend an individual phase to a whole deposit
    # merely because its thickness was measured exactly.
    for key in groups.keys() - complete - partial:
        beds = groups[key]
        if any(r["Kind"] == "lower_limit" or r["Phases"] == "ALL" for r in beds):
            continue  # handled in phase_bytes
        marker = all(r["Phases"] == "undifferentiated" for r in beds)
        if slug == "mazama":
            whole = marker and key != "S2009-FOY-C"
        elif slug == "b-tm":
            whole = key not in {"miy-X", "miy-W", "MORI-4", "Lv53-27"}
        elif slug == "aira-osumi":
            whole = key.startswith("AT-IT-") or key in {"AT-BB55", "SER-HOSB", "SG06-AOS", "BIWA-BT10", "WAK-WB8", "IODP-U1426A", "IODP-U1426D",
                            "IODP-U1427A", "IODP-U1428A", "IODP-U1429C", "AT-KH77-3-M5", "AT-ODP798C"}
        elif slug == "hudson-1991":
            # Lawson et al. row 22 records a 40° woodland edge.
            whole = marker and key != "H91-T-LM_W03" and not key.startswith("H91-T-CCL")
        elif slug == "askja-1875":
            whole = key == "ASK-SG25"
        elif slug == "aniakchak-1931-t1":
            whole = key == "PR126A-127"  # PR126, Fig. 8D, between soils
        elif slug in {"el-chichon-1982", "taupo-232", "pinatubo-1991-layer-c"}:
            whole = marker
        else:
            raise ValueError(f"Review section coverage for {slug} at {key}")
        (complete if whole else partial).add(key)
    if slug == "hudson-1991":
        phases = list(hudson_local_beds(hudson_glass(phases)))
    return phase_bytes(phases, complete=complete, partial=partial)


def machida_positions():
    """Reconcile the historic rounding and the restored Table S2 coordinates."""
    folder = DATA / "audits/Aso-4/occurrence-review"
    sites = index(rows(folder / "localities.csv"), "id")
    table = index(rows(folder / "takarada-crosswalk.csv"), "s2_number")
    changes = {}
    for key, entry in index(rows(folder / "machida-stations.csv"), "SectionID").items():
        station = table[entry["S2"]]
        if station["linked_id"] != key or station["site"].split()[0] != entry["Station"]:
            raise ValueError(f"Check the Table S2 station at {key}")
        before = tuple(sites[key][k] for k in ("longitude", "latitude"))
        coords = [Decimal(station["original_" + k]) for k in ("longitude", "latitude")]
        after = tuple(f"{value:.6f}" for value in coords)
        if (after != (entry["Lon"], entry["Lat"])
                or any(abs(Decimal(old) - value) > Decimal("0.0005")
                       for old, value in zip(before, coords))):
            raise ValueError(f"Check Table S2 coordinates at {key}")
        changes[key] = before, after
    return changes


# Aso-4 occurrence-review/PHASES.md and nojiri.md. These station ties change
# between the historical 116-site edition and the expanded survey (lon, lat).
ASO_POSITIONS = {
    **machida_positions(),
    # Mirai cruise positions (JAMSTECR 41, 44 and 45).
    "ASO-LEGACY-002": (("146.416", "33.083"), ("146.415", "33.083333333")),
    "ASO-LEGACY-003": (("149.85", "40.083"), ("149.85", "40.083333333")),
    "ASO-LEGACY-008": (("146", "40"), ("145.999971667", "39.999870000")),
    "ASO-LEGACY-046": (("152.5", "35"), ("152.5", "35.000333333")),
    "ASO-LEGACY-042": (("143.365", "38.895"), ("143.3685", "38.892")),
    # Expedition 350 Table T1, Hole U1436A. The lower glass tie marks the primary bed.
    "ASO-LEGACY-054": (("140.365467", "32.39805"), ("140.365473333", "32.398056667")),
    "ASO-LEGACY-063": (("138.217353", "36.830197"), ("138.2132419", "36.8294562")),
    "BIWA-BT22": (("136.05", "35.25"), ("136.0509918", "35.2481940")),
    "ASO-LEGACY-021": (("135.883", "35.583"), ("135.8825", "35.58555556")),
    "ASO-LEGACY-030": (("143.367", "39.182"), ("143.331925", "39.1819117")),
    "IODP-U1422D": (("138.833167", "43.7665"), ("138.832975", "43.76649833")),
    "IODP-U1425B": (("134.4425", "39.49066667"), ("134.44250333", "39.49079333")),
}


def expedition_totals(phases):
    """Use one Ukak Camp offset for the adjacent profiles. Keep FEN1 in the register."""
    for key in ("FEN2", "FEN3", "FEN4", "FEN5", "FEN6", "FEN7", "SHIP19"):
        beds = [r for r in phases if r["SectionID"] == key]
        if len({(r["Lon"], r["Lat"], r["SectionCompleteness"]) for r in beds}) != 1:
            raise ValueError(f"Reconcile the log at {key}")
        lo, hi = (sum(Decimal(r["Thickness"] or r[field]) for r in beds)
                  for field in ("Lower_cm", "Upper_cm"))
        row = {k: beds[0][k] for k in ("Site", "Lon", "Lat", "Vent Lon", "Vent Lat")}
        row.update(EvidenceID=key, Thickness="", Limit_cm="", Lower_cm="", Upper_cm="",
                   Reference=beds[0]["Reference"].split(" Local ")[0])
        if beds[0]["SectionCompleteness"] == "partial":
            row.update(Kind="lower_limit", Limit_cm=format(lo.normalize(), "f"))
        else:
            row.update(Kind="interval", Lower_cm=format(lo.normalize(), "f"), Upper_cm=format(hi.normalize(), "f"))
        yield row


def novarupta_survey(reported, phases):
    """Carry forward the 72 original sections, correcting the shaved B2 contact."""
    profiles = ("FKB-IST", "SWAN-COVI", "SWAN-THFO", "SWAN-NAK", "SWAN-HAM", "SWAN-PIKE")
    additions = ("KN60", "KN62", "SH-DM", "SH-BT", "SH-SP", "SH-SC", *profiles)
    survey = expanded_survey(reported, phases, additions)
    # These soil profiles carry both vent fields in the field register.
    markers = index(phases, "EvidenceID")
    stations = index(survey, "EvidenceID")
    for key in profiles:
        for field in ("Vent Lon", "Vent Lat"):
            stations[key][field] = markers[key][field]
    mageik = index(survey, "EvidenceID")["S5"]
    parts = [r for r in phases if r["SectionID"] == "S5"]
    if (len(parts) != 9 or {r["SectionCompleteness"] for r in parts} != {"partial"}
            or {(r["Lon"], r["Lat"]) for r in parts} != {(mageik["Lon"], mageik["Lat"])}
            or [r["Phases"] for r in parts if r["Kind"] != "measurement"] != ["B2"]
            or index(parts, "Phases")["B2"]["Kind"] != "lower_limit"):
        raise ValueError("Check the disjoint Lower Mageik Creek section")
    preserved = sum(Decimal(r["Thickness"] or r["Limit_cm"]) for r in parts)
    if int(preserved) != Decimal(mageik["Thickness"]):
        raise ValueError("Recheck the whole-centimetre minimum at S5")
    mageik.update(Kind="lower_limit", Thickness="", Limit_cm=str(int(preserved)))
    mageik["Reference"] += ", B2 eroded (Fierstein and Hildreth 1992 p. 663 Fig. 3 section 5)"
    survey.extend(expedition_totals(phases))
    # These pits, historical records and coastal sections give one constraint each.
    survey.extend({field: bed[field] for field in reported[0]}
                  for bed in phases if bed["EvidenceID"].startswith(("RW-", "GR-", "G19-"))
                  or bed["EvidenceID"] in {"EB-1912", "APA-NAK"})
    survey.extend({field: bed[field] for field in reported[0]}
                  for bed in phases if bed["EvidenceID"].startswith("M13-") or bed["EvidenceID"] in {"BB24", "BB25"})
    return survey


def sonne_positions():
    """Only the 36KL event adds precision to the published station pairs."""
    return {r["EvidenceID"]: (("99.794", "-0.875"), (r["Lon"], r["Lat"]))
            for r in rows(DATA / "audits/YTT/sonne.csv") if r["Decision"] == "refine"}


CHALA_POSITION = {"T062": (("37.7", "-3.32"), ("37.70403", "-3.31676"))}


def lamont_positions():
    return {r["EvidenceID"]: ((r["Prior_Lon"], r["Prior_Lat"]), (r["Lon"], r["Lat"]))
            for r in rows(DATA / "audits/YTT/lamont.csv") if r["Position"] in {"restore minutes", "relocate"}}


def ytt_survey(reported, phases):
    """Keep the marine ranges. Either Unit 2 interbed alone bounds its local total."""
    markers = index(phases, "EvidenceID")
    for key, (_, position) in (sonne_positions() | CHALA_POSITION).items():
        bed = markers[key]
        station = "ICDP5061EH43001" if key in CHALA_POSITION else "SO189/2_036"
        if (bed["Lon"], bed["Lat"]) != position or station not in bed["Reference"]:
            raise ValueError(f"Check YTT station {key}")
        i, = (i for i, row in enumerate(reported) if row["EvidenceID"] == key)
        reported[i] = dict(reported[i], Lon=position[0], Lat=position[1])
    # Match to the original Lamont split. The acidic RC14-44 host gives a ceiling.
    for core in rows(DATA / "audits/YTT/lamont.csv"):
        key = core["EvidenceID"]
        if core["Position"] == "relocate occurrence":
            continue
        i, = (i for i, row in enumerate(reported) if row["EvidenceID"] == key)
        site = dict(reported[i], Lon=core["Lon"], Lat=core["Lat"])
        if core["Split_top_cm"]:
            width = int(core["Split_base_cm"]) - int(core["Split_top_cm"])
            if site["Kind"] == "upper_limit":
                site["Limit_cm"] = str(min(width, int(site["Limit_cm"])))
            else:
                lo, hi = sorted((width, int(site["Thickness"])))
                site.update(Kind="interval", Thickness="", Lower_cm=str(lo), Upper_cm=str(hi))
        if any(site[k] != markers[key][k] for k in site):
            raise ValueError(f"Check Lamont split {key}")
        reported[i] = site
    # Expedition 353. Keep the two readings of each contact together.
    for key, upper in (("T023", "7.5"), ("N006", "23.5")):
        i, = (i for i, row in enumerate(reported) if row["EvidenceID"] == key)
        site, bed = reported[i], markers[key]
        window = dict(site, Kind="interval", Lower_cm=site["Thickness"], Upper_cm=upper, Thickness="")
        if any(window[k] != bed[k] for k in window):
            raise ValueError(f"Recheck Expedition 353 contacts at {key}")
        reported[i] = window
    for loc in rows(DATA / "audits/YTT/unit2.csv"):
        if not loc["reading"]:
            continue
        bed = markers[loc["record_id"]]
        if (loc["longitude"], loc["latitude"], loc["reading"], loc["source"]) != (
                bed["Lon"], bed["Lat"], "~" + bed["Thickness"] + " cm", bed["Reference"]):
            raise ValueError(f"Check Unit 2 at {loc['record_id']}")
        row = {field: bed[field] for field in reported[0]}
        row.update(Kind="lower_limit", Limit_cm=bed["Thickness"], Thickness="")
        reported.append(row)
    return reported


def verify_companions():
    """Check component registers, registered survey inputs and provenance hashes."""
    from src.empirical_isopach.core.fitting import fitting_bytes

    records = index(json.loads((DATA / "datasets.json").read_text())["datasets"], "slug")
    for slug, build_phases in (("b-tm", lambda r: btm_phases(r, index(rows(BTM / "sites.csv"), "id"))),
                               ("mazama", mazama_phases),
                               ("aniakchak-1931-t1", aniakchak_phases),
                               ("aira-osumi", aira_phases),
                               ("taupo-232", taupo_phases),
                               ("askja-1875", askja_phases),
                               ("el-chichon-1982", chichon_phases),
                               ("hudson-1991", hudson_phases),
                               ("fuji-1707", None),
                               ("cordon-caulle-2011", None),
                               ("calbuco-2015", None),
                               ("sakurajima-satsuma", None),
                               ("sakurajima-bunmei", None),
                               ("tajogaite-2021", None),
                               ("aso-4", None),
                               ("toya", None),
                               ("shikotsu-1", None),
                               ("hunga-2022", None),
                               ("novarupta-1912", None),
                               ("ytt", None),
                               ("pinatubo-1991-layer-c", pinatubo_phases)):
        record = records[slug]
        reported = rows(DATA / baseline(record)["reported_file"])
        register = DATA / record["phases_file"]
        phases = list(build_phases(reported)) if build_phases else rows(register)
        if build_phases is None:
            survey = (novarupta_survey(reported, phases) if slug == "novarupta-1912"
                      else ytt_survey(reported.copy(), phases) if slug == "ytt"
                      else preserved_survey(slug, phases))
            if slug in {"shikotsu-1", "toya"}:
                check_outcrops(slug, phases, survey)
            # The opening observation can carry a bed ID (HO-A-...) while
            # the expanded survey carries the shared section ID (HO-...).
            # The legacy Aso-4 sheet also contains six display-only points.
            opening_xy = {(Decimal(r["Lon"]), Decimal(r["Lat"])) for r in reported if not r.get("Pseudo")}
            expanded_xy = {(Decimal(r["Lon"]), Decimal(r["Lat"])) for r in survey}
            if slug == "fuji-1707":
                # The Pharmacy excavation identifies the campus locality.
                original = index(reported, "EvidenceID")["HO-A-072"]
                updated = index(survey, "EvidenceID")["HO-072"]
                if ((original["Lon"], original["Lat"]) != ("139.76639", "35.71071")
                        or (updated["Lon"], updated["Lat"]) != ("139.76354327", "35.70977285")):
                    raise ValueError("Check the Hongō campus registration")
                opening_xy.remove((Decimal(original["Lon"]), Decimal(original["Lat"])))
                opening_xy.add((Decimal(updated["Lon"]), Decimal(updated["Lat"])))
            if slug == "sakurajima-satsuma":
                # Yamanokuchi sample B-16 is a mixed, unconfirmed horizon.
                # Replace the Taguchi site centroid by the logged F-6 cell.
                original = index(reported, "EvidenceID")
                current = index(survey, "EvidenceID")
                # At Nakao the 30 cm is soil hosting scattered pumice.
                rejected = {"GSJ-1D-26", "GSJ-1A-30"}
                for key in rejected | {"GSJ-1F-02"}:
                    site = original[key]
                    opening_xy.remove((Decimal(site["Lon"]), Decimal(site["Lat"])))
                log = current["GSJ-1F-02"]
                if rejected.intersection(current) or (log["Lon"], log["Lat"]) != ("130.82696", "32.39968"):
                    raise ValueError("Recheck the P14 excavation decisions")
                opening_xy.add((Decimal(log["Lon"]), Decimal(log["Lat"])))
            if slug in {"aso-4", "sakurajima-bunmei", "shikotsu-1", "ytt"}:
                original = index([r for r in reported if not r.get("Pseudo")], "EvidenceID")
                current = index(survey, "EvidenceID")
                if slug == "aso-4":
                    # Mixed core-catcher sample and redeposited cycles at Nagate.
                    for key, lon, lat, cm in (("ASO-LEGACY-036", "142.917", "40.555", 2),
                                              ("ASO-LEGACY-065", "133.894478", "34.047358", 18)):
                        sample = original[key]
                        xy = (Decimal(sample["Lon"]), Decimal(sample["Lat"]))
                        if (key in current or xy != (Decimal(lon), Decimal(lat))
                                or Decimal(sample["Thickness"]) != cm):
                            raise ValueError(f"Recheck the withdrawn thickness at {key}")
                        opening_xy.remove(xy)
                positions = ASO_POSITIONS if slug == "aso-4" else {
                    # Matsumoto, excavation grid in Fig. 3 replaces the site DMS.
                    "GSJ-1D-08": (("131.37379899999999", "32.003500000000003"),
                                  ("131.37349", "31.99062")),
                }
                if slug == "sakurajima-bunmei":
                    # Ikuta's logged range replaces a nearby unkeyed map label.
                    # A shared section is possible but the identity is unproved.
                    old = original["P3-L39"]
                    log = current["I16-2701"]
                    if ("P3-L39" in current or (old["Lon"], old["Lat"], old["Thickness"])
                            != ("130.8361", "31.6165", "40")
                            or (log["Lon"], log["Lat"], log["Lower_cm"], log["Upper_cm"])
                            != ("130.836778", "31.617778", "20", "40")):
                        raise ValueError("Check the Fukuyamachō roadcut and P3-L39")
                    opening_xy.remove((Decimal(old["Lon"]), Decimal(old["Lat"])))
                    opening_xy.add((Decimal(log["Lon"]), Decimal(log["Lat"])))
                if slug == "shikotsu-1":
                    positions = SHIKOTSU_POSITIONS
                    # S139 matches a sample interval in an unidentified horizon.
                    sample = original["S139"]
                    xy = (Decimal(sample["Lon"]), Decimal(sample["Lat"]))
                    if ("S139" in current or Decimal(sample["Thickness"]) != 14
                            or xy != (Decimal("141.772222222"), Decimal("43.171388889"))):
                        raise ValueError("Check the Midorigaoka sample against GSJ feature 139")
                    opening_xy.remove(xy)
                if slug == "ytt":
                    positions = sonne_positions() | CHALA_POSITION | lamont_positions()
                for key, (before, after) in positions.items():
                    for station, xy in ((original[key], before), (current[key], after)):
                        if (station["Lon"], station["Lat"]) != xy:
                            raise ValueError(f"Check the {slug} location for {key}")
                    opening_xy.remove(tuple(map(Decimal, before)))
                    opening_xy.add(tuple(map(Decimal, after)))
            if not opening_xy <= expanded_xy or len(expanded_xy) != len(survey):
                raise ValueError(f"Reconcile the {slug} opening stations")
        elif slug == "b-tm":
            survey = btm_survey(reported, phases)
        elif slug == "mazama":
            survey = expanded_survey(mazama_retained(reported), phases, MAZAMA_ADDITIONS)
            for row in chain.from_iterable(map(rows, MAZAMA_FIELD_TABLES)):
                site = {key: row.get(key, "") for key in survey[0]}
                site["Pseudo"] = "No"
                survey.append(site)
        elif slug == "aniakchak-1931-t1":
            # Preserve the reported bounds at Cobweb and Chignik and total at Half Cone.
            survey = list(section_survey(phases, bed_bounds={
                "PP1810B-18", "PP1810B-28", "AN31-COOP-501716"}))
        elif slug == "pinatubo-1991-layer-c":
            survey = pinatubo_survey(phases)
        elif slug == "taupo-232":
            survey = taupo_survey(phases)
        elif slug == "hudson-1991":
            survey = list(hudson_survey(phases))
        else:
            survey = list(section_survey(phases))
        replay = expanded_phase_bytes(slug, phases, survey) if build_phases else phase_bytes(phases)
        if replay != register.read_bytes():
            raise ValueError(f"Reconcile the {slug} field register")
        source = DATA / record["reported_file"]
        if encode(survey) != source.read_bytes():
            raise ValueError(f"Check the {slug} transfers")
        fit = fitting_bytes(source)
        audit = json.loads((DATA / record["audit"]).read_bytes())
        expected = audit["fitting_sha256"]
        if audit["cases"][record["audit_case"]]["sha256"] != sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"Check the {slug} survey source")
        if audit.get("phase_register") and (audit["phase_register"] != record["phases_file"]
                                             or sha256(replay).hexdigest() != audit["phase_sha256"]):
            raise ValueError(f"Check the {slug} phase source")
        if fit != (DATA / record["file"]).read_bytes() or sha256(fit).hexdigest() != expected:
            raise ValueError(f"Check the {slug} survey fit")
        print(slug, len(phases), "phase readings,", len(survey), "survey observations")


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="Rebuild into a new directory")
    mode.add_argument("--verify-companions", action="store_true", help="Replay registered section surveys")
    args = parser.parse_args()
    if args.verify_companions:
        return verify_companions()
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
