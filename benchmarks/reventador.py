"""Rebuild the 3–6 November 2002 El Reventador observation ledger and registered survey."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from math import dist
from pathlib import Path
import re
import subprocess

from pyproj import Geod, Transformer

from benchmarks.european_airfall import COLUMNS, ROOT, json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

SLUG = "reventador-2002"
SOURCE = ROOT / "data/sources" / SLUG
AUDIT = ROOT / "data/audits" / SLUG
TABLE = SOURCE / "survey.csv"
LEDGER = AUDIT / "localities.csv"
INPUT = ROOT / "data/inputs" / f"{SLUG}-survey-observations.csv"
CRATER = (872041, 9991024)
GEOD = Geod(ellps="WGS84")
TO_WGS = {n: Transformer.from_crs(n, 4326, always_xy=True) for n in (32617, 32717, 32718)}
GRID = Transformer.from_crs(4326, 32717, always_xy=True)
VENT = tuple(round(z, 8) for z in TO_WGS[32717].transform(*CRATER))
SUPPLEMENT = "4bbf7156e6fb742c484b8bbd691bab6172e0e7caf27dc974d8be5a30d6ae99b7"
SURVEY = "278b5517034a66cc274679679c2da335c194f32809bc49fee01cf5de7e36db2a"
DEFINITION = ("El Reventador, Ecuador, 3 November 2002 paroxysm. Combined ash fall as observed "
              "on 3–6 November, including early outside reports and the old Quito airport range. "
              "Provisional mixed compaction and settling times. Limited proximal coverage and "
              "no identified eastern cloud survey. Excludes pyroclastic currents and later activity.")


def check_pdf(path):
    """Optional extraction from an independently obtained publisher supplement."""
    if sha256(path.read_bytes()).hexdigest() != SUPPLEMENT:
        raise ValueError("Check Le Pennec et al. (2026) supplementary edition")
    text = subprocess.check_output(["pdftotext", "-layout", "-l", "2", path, "-"]).decode()
    rows = [line.split() for line in text.splitlines()]
    records = [r for r in rows if len(r) == 9 and re.fullmatch("S[0-9]+", r[1])]
    if ([list(r.values()) for r in read_csv(TABLE)] != records or
            ["Crater", *map(str, CRATER), "0", "-", "-", "-", "-"] not in rows):
        raise ValueError("Check Appendix A1 including the crater and northern stations")


def cm(mm):
    return ("<" if mm.startswith("<") else "") + f"{Decimal(mm.lstrip('<')) / 10:f}"


def station(key, name, xy, ref, value, reason, *, epsg="", km=None, literal=None, hold=""):
    az, _, metres = GEOD.inv(*VENT, *xy)
    grid = dist(CRATER, GRID.transform(*xy)) / 1000
    return dict(id=key, site=name, latitude=f"{xy[1]:.8f}", longitude=f"{xy[0]:.8f}", epsg=epsg,
                distance_km=f"{metres / 1000:.4f}", bearing_deg=f"{az % 360:.3f}",
                literal_zone_km="" if literal is None else f"{literal:.4f}",
                grid17_km=f"{grid:.4f}", grid_minus_print_km="" if km is None else f"{grid-km:.4f}",
                reference=ref, decision=reason, adopted_cm=value, accepted_id=key if value else "",
                archive=hold)


def survey():
    for r in read_csv(TABLE):
        key = r["id"]
        i = int(key[1:])
        e, n = r["easting_m"], r["northing_m"]
        if e.startswith("*") != n.startswith("*") or e.startswith("*") != (i in (4, 37, 38)):
            raise ValueError(f"Check northern hemisphere flags at {key}")
        literal = 32617 if e.startswith("*") else 32717
        epsg = 32718 if i <= 3 else literal
        en = int(e.lstrip("*")), int(n.lstrip("*"))
        km = GEOD.inv(*VENT, *TO_WGS[literal].transform(*en))[2] / 1000
        ref = f"Le Pennec et al. (2026), Appendix A1 p. {1 if i <= 46 else 2}, {key}"
        value, hold = cm(r["raw_mm"]), ""
        note = "Retain site mean at survey compaction."
        if i <= 3:
            note = "Outside report. Infer zone 18S from Fig. 2d and distance. Early deposit."
        elif i <= 5:
            note = "Reported zero, off map, no detection threshold."
            if i == 5:
                note += " Southern distance conflict unresolved."
            value, hold = "", "inspected_no_bed"
        elif i <= 8:
            note = "Early Quito reading. No common exposure endpoint."
        elif i in (14, 15):
            note = "Keep reported upper bound."
        elif i in (36, 68):
            note = "Prefer mapped position to printed distance. See Fig. 2d."
        yield station(key, "Quito Tennis S8" if i == 8 else key, TO_WGS[epsg].transform(*en),
                      ref, value, note, epsg=epsg, km=int(r["printed_km"]), literal=km, hold=hold)


def extra():
    yield station("SEQU", "Mariscal Sucre (old Quito airport)",
                  (-(78 + 29/60 + 19/3600), -(8/60 + 28/3600)),
                  "USGS, Quito Intl. Airport during an eruption of Reventador, caption and DGAC p. 16",
                  "0.3-0.5", "One facility range at the old airport reference point. Surface uncertain.")
    yield station("ANT", "Antizana summit pit", TO_WGS[32717].transform(818139, 9946346),
                  "Cáceres et al. (2003), Glaciar 15, Cuadros 2.2 and 2.5", "",
                  "183–187 cm in snow, May 2003. Accumulation, melt and ash fraction unresolved. "
                  "Approximate summit GPS tie. Assume WGS84.", epsg=32717, hold="unclear_thickness")


def observation(site, value):
    row = dict.fromkeys(COLUMNS, "")
    row.update(EvidenceID=site["id"], Site=site["site"], Lon=site["longitude"], Lat=site["latitude"],
               Reference=site["reference"])
    row["Vent Lon"], row["Vent Lat"] = VENT
    if value.startswith("<"):
        row.update(Kind="upper_limit", Limit_cm=value[1:])
    elif "-" in value:
        low, high = value.split("-")
        row.update(Kind="interval", Lower_cm=low, Upper_cm=high)
    elif Decimal(value) > 0:
        row.update(Kind="measurement", Thickness=value)
    else:
        raise ValueError("A positive reading or explicit constraint is required")
    return row


def build():
    if sha256(TABLE.read_bytes()).hexdigest() != SURVEY:
        raise ValueError("Check Appendix A1 transcription")
    ledger = [*survey(), *extra()]
    obs = [observation(s, s["adopted_cm"]) for s in ledger if s["accepted_id"]]
    holds = [dict(id=s["id"], name=s["site"], longitude=float(s["longitude"]),
                  latitude=float(s["latitude"]), reading=s["archive"], confidence="reviewed",
                  reference=s["reference"], inspection=s["decision"]) for s in ledger if s["archive"]]
    counts = Counter(r["Kind"] for r in obs)
    if (len({s["id"] for s in ledger}) != 71 or len({(s["latitude"], s["longitude"]) for s in ledger}) != 71
            or counts != dict(measurement=65, upper_limit=2, interval=1) or len(holds) != 3):
        raise ValueError("Check El Reventador inventory")
    data = csv_bytes(COLUMNS, obs)
    archive = json_bytes(dict(schema="tephra-archive-evidence-v1", sites=holds, scenarios=[]))
    audit = dict(cases=dict(principal=dict(definition=DEFINITION, sha256=sha256(data).hexdigest())),
                 principal_limits=[], rows_reviewed=len(ledger), rows_fitted=len(obs), vent_lonlat=VENT,
                 reported_events=counts, survey_sha256=SURVEY, supplement_sha256=SUPPLEMENT,
                 archive_sha256=sha256(archive).hexdigest())
    return {INPUT: data, LEDGER: csv_bytes(list(ledger[0]), ledger),
            AUDIT / "archive-sites.json": archive, AUDIT / "provenance.json": json_bytes(audit)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create absent derived tables only")
    parser.add_argument("--pdf", type=Path, help="Verify the original Appendix A1 with pdftotext")
    args = parser.parse_args()
    if args.pdf:
        check_pdf(args.pdf)
    for path, payload in build().items():
        if args.write and not path.exists():
            path.write_bytes(payload)
        if path.read_bytes() != payload:
            raise ValueError(f"Check {path}")
    print("El Reventador verified, 71 candidates, 68 accepted. PDF", "checked" if args.pdf else "skipped")
