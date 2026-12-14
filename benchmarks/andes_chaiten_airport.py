"""Check the old Chaitén airport record against retained WMO reports.

Post hoc. Only aggregate counts, checks on coded reports and distances between
different station positions are released. No WMO station observations are
shipped. A valid report need not come from a working gauge at the airport.
"""
import argparse
from collections import Counter
from datetime import datetime
from gzip import open as gzip_open
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re

from benchmarks import andes_chaiten_dmc as dmc
from benchmarks import andes_chaiten_stations as stations
from benchmarks.andes_chaiten_rain import OUT, GEOD, weather
from benchmarks.european_airfall import json_bytes, read_csv

FOLDER = OUT/"airport"
WMO = "85830"
SIX = re.compile(r"AA[1-4]06(\d{4})([0-9A-Z])([0-9A-Z])")
PAST = re.compile(r"AY[12]6[15]06[15]")
NAMES = ("coverage.csv", "distances.csv")


def classify(six, synop, past):
    """Only AA1–4 fields with period 06. Condition 9 does not rule out a trace."""
    counter = Counter(six_reports=len(six))
    if len(six) > 1:
        raise ValueError("Check repeated precipitation reports")
    if not six:
        return counter
    (depth, condition, qc), = six
    if qc not in "15" or condition not in "29" or depth == "9999":
        raise ValueError("Inspect missing, flagged or period accumulation")
    trace = condition == "2"
    positive = not trace and int(depth) > 0
    counter["trace_flags"] = int(trace)
    counter["unflagged_zero"] = int(not trace and int(depth) == 0)
    counter["positive"] = int(positive)
    counter["positive_and_manual_rain"] = int(positive and past)
    # The retained remark is a second representation of the same message.
    # In section 1, check integer amounts only (ordinary 6RRR1, RRR < 989).
    # Keep all excluded codes and discrepancies in the counts.
    first = synop.partition(";")[0].split()
    if "333" in first:
        first = first[:first.index("333")]
    codes = [int(group[1:4]) for group in first[4:] if re.fullmatch(r"6\d{3}1", group)]
    if len(codes) != 1:
        raise ValueError("Unexpected retained SYNOP in six-hour reports")
    if codes[0] >= 989:
        counter["special_raw_code"] = 1
    else:
        delta = abs(int(depth)-10*codes[0])
        counter["ordinary_compared"] = 1
        counter["exact_ordinary"] = int(delta == 0)
        counter["ordinary_diff_le_01_mm"] = int(delta <= 1)
    return counter


def summary(path):
    monthly = {k: Counter() for k in range(1, 6)}
    seen = set()
    loc = set()
    with gzip_open(path, "rt", encoding="ascii") as reader:
        for line in reader:
            text = line.rstrip()
            t = datetime.strptime(text[15:27], "%Y%m%d%H%M")
            if (t.year != 2008 or t in seen or text[4:15] != WMO+"099999" or
                    text[41:46] != "FM-12" or len(text) != 105+int(text[:4])):
                raise ValueError("Different surface report identity")
            seen.add(t)
            loc.add((int(text[34:41])/1000, int(text[28:34])/1000))
            extra, marker, rem = text[105:].partition("REMSYN")
            if not marker:
                raise ValueError("Missing original station remark")
            source = rem[3:3+int(rem[:3])]
            st = source.split()
            if st[0] != "AAXX" or st[1][:4] != t.strftime("%d%H") or st[2] != WMO:
                raise ValueError("Original station or timestamp discrepancy")
            c = monthly[t.month]
            c["reports"] += 1
            c["winds"] += weather.isd_wind(text)[0] != "missing"
            c["daily_groups"] += len(re.findall(r"AA[1-4]24\d{4}..", extra))
            c.update(classify(SIX.findall(extra), source, PAST.search(extra) is not None))
    if len(loc) != 1 or len(seen) != 364:
        raise ValueError("Changed station series")
    names = ("reports", "winds", "daily_groups", "six_reports", "unflagged_zero", "trace_flags",
             "positive", "positive_and_manual_rain", "ordinary_compared", "special_raw_code",
             "exact_ordinary", "ordinary_diff_le_01_mm")
    data = [dict(month=month, **{name: c[name] for name in names}) for month, c in monthly.items()]
    return data, loc.pop()


def inputs(root):
    records = {r["file"]: r for r in read_csv(weather.SOURCE/"originals.csv")}
    name = "isd-858300.gz"
    annual = root/name
    if sha256(annual.read_bytes()).hexdigest() != records[name]["sha256"]:
        raise ValueError("Station archive changed")
    reports, xy = summary(annual)
    history, = [r for r in read_csv(root/"isdh.csv") if r["USAF"] == WMO+"0" and r["WBAN"] == "99999"]
    if history["END"] != "20080505":
        raise ValueError("Review latest history entry")
    site, = [r for r in read_csv(dmc.OUT/"inventory.csv") if r["code"] == "420004"]
    if site["wmo"] != WMO:
        raise ValueError("Different WMO association")
    points = {"ISD_858300_records": xy,
              "ISD_858300_history": (float(history["LON"]), float(history["LAT"])),
              "DMC_420004_site": (float(site["station_longitude"]), float(site["station_latitude"]))}
    selected = {"10683001", "10683002", "420004"}
    for r in read_csv(stations.SOURCE/"inventory.csv"):
        if r["codigo_estacion"] in selected:
            points["CR2_"+r["codigo_estacion"]] = float(r["longitud"]), float(r["latitud"])
    if len(points) != 6:
        raise ValueError("Unexpected Chaitén station screen")
    distances = [dict(first=a, second=b, metres=round(GEOD.inv(*points[a], *points[b])[2], 3))
                 for a, b in combinations(points, 2)]
    return {"coverage.csv": weather.csv_data(reports), "distances.csv": weather.csv_data(distances)}


def run(*, root=None, verify=True):
    if root is None and not verify:
        raise ValueError("Pass the private annual ISD file and isdh.csv directory")
    dmc.run()
    files = inputs(root) if root else {name: (FOLDER/name).read_bytes() for name in NAMES}
    source = (weather.SOURCE/"originals.csv", dmc.OUT/"inventory.csv", stations.SOURCE/"inventory.csv")
    files["summary.json"] = json_bytes({
        "design": "Post hoc catalogue discrepancy",
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": {str(path.relative_to(weather.SOURCE.parent)): sha256(path.read_bytes()).hexdigest()
                          for path in source},
        "sha256": {name: sha256(files[name]).hexdigest() for name in NAMES},
    })
    stations.save(files, FOLDER, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(root=args.originals, verify=args.verify)
