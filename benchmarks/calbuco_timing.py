"""Check archival Calbuco field dates against nearby airport reports.

Contains data supplied by UKRI. The raw station files stay external.
This reader is for the pinned editions and observed codes, not a general decoder.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from pyproj import Geod

from .wrapped_angular.calbuco_qualifiers import STUDY, VENT, require
from .wrapped_angular.calbuco_withheld import check_dates
from .wrapped_angular.calibration_calbuco_sources import workbooks

FOLDER = STUDY.parent / "timing"
START, END = datetime(2015, 4, 21, 3), datetime(2015, 5, 2, 3)
VISIT, ONSET = datetime(2015, 4, 30, 3), datetime(2015, 4, 30, 16, 8)
OFFSET = timedelta(hours=3)
BRC, CPC, BOL = "877650", "877610", "878000"
AIR = ("VA", "VCVA", "BLVA", "DRVA", "DZVA")
DZ = ("DZ", "-DZ", "DZBR", "DZVA")
WINDOWS = {
    "background": (START, datetime(2015, 4, 22, 3)),
    "main_dates": (datetime(2015, 4, 22, 3), datetime(2015, 4, 24, 3)),
    "intervening": (datetime(2015, 4, 24, 3), VISIT),
    "before_onset": (VISIT, ONSET),
    "from_onset": (ONSET, VISIT + timedelta(days=1)),
    "may1": (VISIT + timedelta(days=1), END),
}


def sources(folder):
    catalog = (FOLDER / "weather_sources.json").read_bytes()
    require("Weather source edition", sha256(catalog).hexdigest() ==
            "ebcccfb5a44c230839d1789cf3530c45cf5c275aeca49a70a805a5d5c105b733")
    files = {}
    for entry in json.loads(catalog)["files"]:
        name = entry["file"]
        blob = (folder / name).read_bytes()
        require(f"Changed source {name}", len(blob) == entry["bytes"] and sha256(blob).hexdigest() == entry["sha256"])
        files[name] = blob
    return files


def rows(blob):
    return csv.DictReader(StringIO(blob.decode("utf-8-sig")))


def location_checks(history, s3, positions):
    check_dates(s3)
    geod = Geod(ellps="WGS84")
    stations = {r["USAF"] + r["WBAN"]: (float(r["LON"]), float(r["LAT"])) for r in rows(history)
                if r["BEGIN"] <= "20150430" <= r["END"] and r["LON"] and r["LAT"]}
    result = {}
    for s in s3:
        if s["row"] not in {"21", "22", "23"}:
            continue
        xy = (float(s["C"]), float(s["B"]))

        def distance(point):
            return geod.inv(*xy, *point)[2] / 1000

        km, st = min((distance(v), k) for k, v in stations.items())
        az, _, dist = geod.inv(*VENT, *xy)
        uncertainty = [distance(v) for v in positions]
        result[s["A"].strip()] = dict(s3_row=int(s["row"]), nearest=st, km=round(km, 3),
                                       from_vent_km=round(dist / 1000, 3), bearing=round(az % 360, 2),
                                       bariloche_report_km=[round(min(uncertainty), 3),
                                                            round(max(uncertainty), 3)])
    require("Nearest sites changed", [s["nearest"] for s in result.values()] ==
            [CPC + "99999", BRC + "99999", BRC + "99999"])
    return result


def remark(line, kind):
    """Respect the declared remark length. Element quality data can follow it."""
    prefix, tag, data = line.partition("REM")
    require("Missing source remark", tag and data.startswith(kind) and data[3:6].isdigit())
    n = int(data[3:6])
    require("Truncated remark", n > 0 and len(data) >= n + 6)
    return prefix[105:], data[6:6+n]


def section3(text):
    """Return None for a missing section, keeping 444 and 555 out of scope."""
    groups = text.rstrip("=").split()
    if "333" not in groups:
        return None
    out = []
    for item in groups[groups.index("333") + 1:]:
        if item in ("444", "555"):
            break
        out.append(item)
    return out


def aviation(text, stamp, allow_missing_z=False):
    body, sep, after = text.rstrip("=").partition(" Q")
    require("Pressure group", sep and after[:3].isdigit())
    parts = body.split()
    start = parts.index("SAZS")
    clock = parts[start+1]
    expected = stamp.strftime("%d%H%M")
    require("Report time", clock == expected + "Z" or (allow_missing_z and clock == expected))
    # Exact tokens before pressure only. REVA and concentration notes are separate.
    tokens = parts[start+2:]
    ash = [token for token in tokens if token in AIR]
    require("Unhandled ash code", len(ash) <= 1 and all("VA" not in t or t in AIR for t in tokens))
    return dict(body=tokens, ash=ash[0] if ash else None, drizzle=any(t in DZ for t in tokens),
                recent="REVA" in after.split(), missing_z=clock == expected)


def parse(blob, code):
    met, syn, positions = {}, {}, set()
    lines = gzip.decompress(blob).decode("ascii").splitlines()
    for line in lines:
        require("Station or length", line[4:15] == code + "99999" and len(line) == 105 + int(line[:4]))
        t = datetime.strptime(line[15:27], "%Y%m%d%H%M")
        kind = line[41:46]
        if START <= t < END and code == BRC:
            positions.add((int(line[34:41]) / 1000, int(line[28:34]) / 1000))
        if kind == "FM-12":
            extra, text = remark(line, "SYN")
            require("Synoptic ID", text == "BUFR" or text.startswith(code[:5] + " "))
            require("Repeated SYNOP", t not in syn)
            groups = section3(text)
            aa = re.findall(r"AA[1-4](\d{8})", extra)
            traces = sorted(int(a[:2]) for a in aa if a[2:] == "000021")
            raw = text.rstrip("=").split()
            syn[t] = dict(section=groups is not None, placeholder=text == "BUFR",
                          aloft="96104" in (groups or []), deposition="96120" in (groups or []),
                          unplaced="96120" in raw and groups is None, cloud_nw="99357" in (groups or []),
                          traces=traces, aa_count=len(aa),
                          raw_traces=sorted({"69901": 6, "69904": 24}[w] for w in raw if w in ("69901", "69904")))
        elif START <= t < END:
            require("Unexpected aviation type", kind in ("FM-15", "FM-16") and code == BRC)
            extra, text = remark(line, "MET")
            require("Repeated METAR or SPECI", t not in met)
            require("Report type", text.startswith("METAR " if kind == "FM-15" else "SPECI "))
            met[t] = dict(aviation(text, t), special=kind == "FM-16", mw04="MW104" in extra)
    return len(lines), met, syn, positions


def iowa(blob):
    obs = {}
    for r in rows(blob):
        stamp = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M")
        if START <= stamp < END:
            require("IEM station or duplicate", r["station"] == "SAZS" and stamp not in obs)
            obs[stamp] = aviation(r["metar"], stamp, allow_missing_z=True)
    return obs


def select(data, start, end):
    return {t: v for t, v in data.items() if start <= t < end}


def weather_summary(met):
    values = list(met.values())
    counts = Counter(v["ash"] for v in values)
    return dict(reports=len(values), **{t: counts[t] for t in AIR},
                recent=sum(v["recent"] for v in values), drizzle=sum(v["drizzle"] for v in values),
                blowing_dust=sum("BLDU" in v["body"] for v in values))


def syn_summary(syn):
    return dict(reports=len(syn), **{k: sum(r[k] for r in syn.values()) for k in
                                    ("section", "placeholder", "aloft", "deposition", "unplaced", "cloud_nw")})


def overlap(met, other):
    common = sorted(met.keys() & other.keys())
    times = [t for t in common if met[t]["ash"] != other[t]["ash"]]
    return dict(shared=len(common), noaa_only=len(met)-len(common), iem_only=len(other)-len(common),
                body_disagreements=sum(met[t]["body"] != other[t]["body"] for t in common),
                ash_disagreements=len(times), iem_missing_z=sum(r["missing_z"] for r in other.values()))


def audit(source_dir, book_dir):
    files = sources(source_dir)
    for name in ("America/Argentina/Salta", "America/Argentina/Buenos_Aires", "America/Santiago"):
        for stamp in (START, ONSET, END):
            require("Time zone", ZoneInfo(name).utcoffset(stamp) == -OFFSET)
    records = {code: parse(files[f"{code}-99999-2015.gz"], code) for code in (BRC, CPC, BOL)}
    _, met, syn, positions = records[BRC]
    bol = records[BOL][2]
    iem = iowa(files["iem.csv"])
    day = select(met, VISIT, VISIT + timedelta(days=1))
    day2 = select(iem, VISIT, VISIT + timedelta(days=1))
    require("Local day", len(day) == 24 and all(not v["special"] and not t.minute for t, v in day.items()))
    require("Coverage at Campos changed", not records[CPC][1] and not select(records[CPC][2], START, END))
    near = select(syn, START, END)
    traces = [h for s in near.values() for h in s["traces"]]
    require("Unexpected AA", sum(s["aa_count"] for s in near.values()) == len(traces))
    mismatches = [t for t, s in near.items() if s["traces"] != s["raw_traces"]]
    require("Review raw traces", mismatches == [datetime(2015, 4, 28, 12)])
    covered = met.keys() | near.keys()
    monthly = {name: [syn_summary({t: v for t, v in obs.items() if t.month == m}) for m in range(1, 13)]
               for name, obs in (("bariloche", syn), ("el_bolson", bol))}
    windows = {}
    for name, limits in WINDOWS.items():
        windows[name] = dict(aviation=weather_summary(select(met, *limits)),
                             bariloche=syn_summary(select(syn, *limits)),
                             el_bolson=syn_summary(select(bol, *limits)))
    return dict(
        locations=location_checks(files["isd-history.csv"], workbooks(book_dir)[0], positions),
        annual_lines={k: val[0] for k, val in records.items()}, local_windows=windows,
        bariloche_coverage=dict(metar=sum(not v["special"] for v in met.values()),
                               speci=sum(v["special"] for v in met.values()), synop=len(near),
                               timestamps=len(covered), common_times=len(met.keys() & near.keys()),
                               hourly_bins=len({t.replace(minute=0) for t in covered})),
        weather_checks=dict(mw04=sum(v["mw04"] for v in met.values()),
                            mw04_on_april30=sum(v["mw04"] for v in day.values()),
                            blva_without_mw04=sum(v["ash"] == "BLVA" and not v["mw04"] for v in met.values()),
                            trace_6h=traces.count(6), trace_24h=traces.count(24),
                            reports_with_trace=sum(bool(v["traces"]) for v in near.values()),
                            reports_with_unmatched_trace=len(mismatches)),
        match=overlap(met, iem), match_april30=overlap(day, day2),
        iem_april30=[day2.get(VISIT + timedelta(hours=i), {}).get("ash", "missing") for i in range(24)],
        utc_months=monthly,
    )


def verify(summary):
    windows = summary["local_windows"]
    a, b = windows["before_onset"], windows["from_onset"]
    require("Count before", (a["aviation"]["reports"], a["aviation"]["VA"], a["aviation"]["VCVA"]) == (14, 8, 5))
    require("Count after", b["aviation"]["reports"] == b["aviation"]["VCVA"] == 10)
    require("Both sides", all(v["bariloche"]["aloft"] == v["bariloche"]["deposition"] ==
                              v["bariloche"]["reports"] > 0 for v in (a, b)))
    shared = summary["match_april30"]
    hours = summary["iem_april30"]
    require("Comparing archives", shared["ash_disagreements"] == shared["body_disagreements"] ==
            shared["iem_only"] == 0 and shared["shared"] == 20 and len(hours) == 24 and
            hours.count("missing") == shared["noaa_only"] == 4)
    for split, subset in ((a, hours[:14]), (b, hours[14:])):
        counts = Counter(subset)
        full = split["aviation"]
        require("Inconsistent clock or codes", all(counts[k] <= full[k] for k in AIR) and
                counts[None] <= full["reports"] - sum(full[k] for k in AIR))
    require("Coverage", sum(s["aviation"]["reports"] for s in windows.values()) == 253)
    for site, months in summary["utc_months"].items():
        require("Year", len(months) == 12)
        for k in ("aloft", "deposition", "cloud_nw"):
            require(site + " counts", all(0 <= m[k] <= m["section"] <= m["reports"] for m in months))
    brc = summary["utc_months"]["bariloche"]
    require("December", (brc[-1]["reports"], brc[-1]["deposition"], brc[-1]["aloft"]) == (244, 199, 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path, help="External directory with the five weather files")
    parser.add_argument("--workbooks", type=Path, help="External directory with the two BGS workbooks")
    parser.add_argument("--write-new", type=Path, help="Save a fresh reduction instead of comparing it")
    args = parser.parse_args()
    if bool(args.originals) != bool(args.workbooks) or (args.write_new and not args.originals):
        parser.error("Supply both source directories for a fresh calculation")
    stored = FOLDER / "weather.json"
    if args.originals:
        result = audit(args.originals, args.workbooks)
        verify(result)
        if args.write_new:
            with args.write_new.open("x", encoding="utf-8") as out:
                json.dump(result, out, allow_nan=False, indent=2)
                out.write("\n")
        else:
            require("Changed reduction", result == json.loads(stored.read_text()))
        print("Rebuilt station and calendar checks from both weather archives and BGS workbooks.")
    else:
        verify(json.loads(stored.read_text()))
        print("Checked saved counts only. Pass --originals and --workbooks to verify sources.")
