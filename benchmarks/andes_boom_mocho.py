"""Test BOOM section links against the original Mocho-Choshuenco station register."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from benchmarks import andes_boom as boom
from benchmarks import mocho_airfall as mocho
from benchmarks.european_airfall import read_csv

OUT = boom.OUT/"mocho.json"


def link_code(r):
    """Exact within-event identity with two explicit spelling and one omission rule."""
    name = r["section"]
    if not name:
        if r["event"][1] == "Neltume" and r["sample"].startswith("130106-08"):
            return "130106-08"
        raise ValueError(f"Missing station ID on analytical row {r['index']}")
    return {"130120_16": "130120-16", "140114-3": "130111I09/140114-3"}.get(name, name)


def metres(p, x, y):
    return boom.GEOD.inv(*map(float, p), float(x), float(y))[2]


def check(rows):
    base = dict(mocho.sheet(mocho.WORKBOOK, 6, expected_sha256=mocho.DIGEST))
    if sha256(mocho.APPENDIX.read_bytes()).hexdigest() != mocho.APPENDIX_DIGEST:
        raise ValueError("Check A.6 revision")
    thesis = {int(r["SD6"]): r for r in read_csv(mocho.APPENDIX)}
    regional = read_csv(mocho.BASE/"fontijn/crosswalk.csv")
    summary = {}
    for slug, (_, lo, hi, _, _) in mocho.CASES.items():
        event = slug[6:].capitalize()
        ledger = read_csv(mocho.ROOT/"data/audits"/slug/"localities.csv")
        evidence = [r for r in rows if r["event"] == ("Mocho-Choshuenco", event) and boom.quantity(r)]
        links = defaultdict(list)
        for r in evidence:
            match = [v for v in ledger if v["site"] == link_code(r)]
            if len(match) != 1 or not match[0]["id"].startswith("SD6-"):
                raise ValueError("Match by field ID before considering any location")
            i = int(match[0]["id"].split("-")[1])
            if not lo < i <= hi or base[i]["F"] != match[0]["source_value_cm"]:
                raise ValueError("Published field record differs")
            if base[i]["F"] != thesis[i]["Th_cm"]:
                raise ValueError("Check thesis thickness convention")
            links[i].append((r, match[0]))
        mismatch, flagged, raw_gap, adjusted = [], [], {}, {}
        for i, records in sorted(links.items()):
            values = {r["value"] for r, _ in records}
            if values != {boom.reading(base[i]["F"])}:
                mismatch.append(i)
            for r, row in records:
                if not boom.position_candidate(r):
                    flagged.append(i)
                    continue
                p = r["pos"]
                d = metres(p, base[i]["C"], base[i]["B"])
                if d > 1000:
                    alt = min((round(metres(p, x["C"], x["B"]), 1), j) for j, x in base.items()
                              if x.get("B", "").startswith("-") and x.get("C", "").startswith("-"))
                    raw_gap[str(i)] = dict(sd6_gap_m=round(d, 1), nearest_sd6=alt[1],
                                           nearest_gap_m=alt[0],
                                           regional_sd6_gaps_m=sorted(float(t["distance_m"]) for t in regional
                                               if t["SD6_comparison_row"] == str(i)
                                               and t["name"] == row["site"]))
                field_gap = metres(p, row["longitude"], row["latitude"])
                if field_gap > 1000 and d <= 1000:
                    adjusted[str(i)] = round(field_gap, 1)
        summary[event] = dict(analysis_records=len(evidence), linked_sd6_rows=len(links),
                              flagged_location_rows=sorted(set(flagged)), different_thickness_rows=mismatch,
                              over_km_from_sd6=raw_gap, over_km_after_location_correction_only=adjusted)
    return summary


def verify(source=None, write=False):
    if source:
        raw = check(list(boom.records(source)))
        body = (json.dumps(raw, indent=2, ensure_ascii=False, sort_keys=True)+"\n").encode()
        if write:
            OUT.write_bytes(body)
        elif OUT.read_bytes() != body:
            raise ValueError("Check the source, register and linkage")
    stored = json.loads(OUT.read_bytes())
    catalog = {r["event"]: r for r in read_csv(boom.OUT/"events.csv") if r["volcano"] == "Mocho-Choshuenco"}
    for k, group in stored.items():
        if group["analysis_records"] != int(catalog[k]["quantitative"]):
            raise ValueError("Incomplete section comparison")
    return stored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Pinned local BOOMDataset.csv")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and not args.source:
        parser.error("--write needs --source")
    for site, group in verify(args.source, args.write).items():
        print(site, group["analysis_records"], "linked to", group["linked_sd6_rows"], "SD6 rows")
