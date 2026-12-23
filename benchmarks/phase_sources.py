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


def mazama_phases(reported):
    """Preserve Young's wider stratigraphic window separately from the climactic fit."""
    from .mazama_window import MARKERS, read_sections

    vent, = {(r["Vent Lon"], r["Vent Lat"]) for r in reported if r["Vent Lon"]}
    markers = index(rows(MARKERS), "evidence_id")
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
            yield phase_row(
                f"{key}-{bed.replace('+', '-')}", key, site, marker["longitude"], marker["latitude"],
                vent, bed, token.strip("J< +"),
                f"Young (1990) Appendix {part} PDF p. {page}, site {marker['site']}, Th {token} cm, key p. 299",
                kind=kind.get(code, "measurement"), scope="phase_subset" if "+" in bed else "single_phase")

    # These are named components of particular sections. Their cross-site correlation
    # is a separate question. In particular, two ranges in one wall are not a point.
    components = {
        "B2020-046": [
            ("LPU", 12, None, "Buckland et al. (2024) S1 MZ18065, NLPU"),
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
               "S2023-CONNLEY2": "LU4",
               "B2020-021": "C1", "B2020-103": "C1", "B2020-072": "lower_ash",
               "C2014-SEC5": "residual_pumice", "B2023-GOLD": "coarse_tephra",
               "SW1995-GLB": "pumiceous_tephra", "J2025-NTL": "coarse_tephra",
               "SC2020-RS16": "discrete_base"}
    for row in reported:
        key = row["EvidenceID"]
        if key.startswith("Y1990-A"):
            continue
        if key in components:
            for bed, cm, high, ref in components[key]:
                yield phase_row(
                    f"{key}-{bed}", key, row["Site"], row["Lon"], row["Lat"], vent, bed, cm, ref,
                    kind="interval" if high else "measurement", upper=high,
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
                "Young (1990) pp. 94, 131, dark sand below cap, possible mixed airborne sources",
                scope="phase_subset", attribution="unknown")
            yield reported_bed(row, vent, ref + " pp. 94, 130–132, vitric cap", "CIA")
        elif key == "C2014-WIL":
            yield reported_bed(row, vent, ref + " local lower subunit within Young UPU", "UPU")
        elif key.startswith(("W2015-RM-", "W1993-CC-")) or key in partial:
            local = "basal_ash" if key.startswith("W1993") else "graded_pumice"
            yield reported_bed(row, vent, ref, partial.get(key, local), attribution="unknown")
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


def btm_phases(raw, sites, *, northeast_p2=True):
    """Choose one representation per exposure. Use the P2 interpretation at DFH-6 and YLW.

    With northeast_p2=False only the upper DFH-6 trachyte enters a phase
    directly. Keep the lower layer and YLW fen range unresolved in that case.
    """
    vent, = {(r['Vent Lon'], r['Vent Lat']) for r in raw if r['Vent Lon']}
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
        if key == 'miy-V':
            # Table 1 (printed p. 89) explicitly links station 102 to column V.
            row = dict(row, Lat=f"{42+(60+8.5)/3600:.6f}", Lon=f"{128+(40*60+59.9)/3600:.6f}")
            ref += ', position corrected from Table 1 stop 102'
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


def verify_companions():
    """Check component registers, matching single-field surveys and rendered maps together."""
    from src.empirical_isopach.core.fitting import fitting_bytes

    records = index(json.loads((DATA / "datasets.json").read_text())["datasets"], "slug")
    for slug, additions, moves in (
            ("b-tm", ("MORI-3", "MORI-4"), ("miy-V",)),
            ("mazama", ("169S-1033B", "169S-1034B", "V2023-T1"), ())):
        record = records[slug]
        reported = rows(DATA / record["reported_file"])
        if slug == "b-tm":
            phases = list(btm_phases(reported, index(rows(BTM / "sites.csv"), "id")))
        else:
            phases = list(mazama_phases(reported))
        if phase_bytes(phases) != (DATA / record["phases_file"]).read_bytes():
            raise ValueError(f"Reconcile the {slug} field register")
        edition = record["expanded_survey"]
        survey = expanded_survey(reported, phases, additions, moves)
        source = DATA / edition["reported_file"]
        if encode(survey) != source.read_bytes():
            raise ValueError(f"Check the {slug} transfers")
        fit = fitting_bytes(source)
        if fit != (DATA / edition["file"]).read_bytes() or sha256(fit).hexdigest() != edition["input_sha256"]:
            raise ValueError(f"Check the {slug} expanded fit")
        image = ROOT / "eruptions" / slug / "results/expanded-transport-trend.png"
        if sha256(image.read_bytes()).hexdigest() != edition["map_sha256"]:
            raise ValueError(f"Review the {slug} expanded survey map")
        print(slug, len(phases), "phase readings,", len(survey), "expanded observations")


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
    mode.add_argument("--verify-companions", action="store_true", help="Replay B-Tm and Mazama survey editions")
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
