"""Generate an accessible appendix figure directly from the signed trajectory counts."""
import argparse
import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
from xml.sax.saxutils import escape

from benchmarks import andes_chaiten_encounters as study
from benchmarks import andes_chaiten_paths as motion

OUTPUT = study.OUT/"approaches.svg"
INK, SOFT, RULE = "#122F42", "#3A5363", "#BDC9CF"
BINS = ("#00536B", "#2996AA", "#F2A662", "#E9EEF1")
METHODS = {
    "hourly": "Hourly, bilinear",
    "nearest": "Hourly, nearest",
    "six-hourly": "6-hourly, bilinear",
    "six-nearest": "6-hourly, nearest",
    "half-step": "Hourly, 30 s steps",
}


def rows():
    path = study.OUT/"attempts.csv.gz"
    manifest = json.loads((study.OUT/"encounters.json").read_text())
    if study.wind.digest(path) != manifest["sha256"][path.name]:
        raise ValueError("Changed attempts")
    data = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            launch = datetime.fromisoformat(r["utc"].removesuffix("Z"))-timedelta(hours=4)
            hour = int((launch-datetime(2008, 5, 27)).total_seconds()/3600)
            v = int(r["launch_m"]), float(r["descent_mps"])
            slot = r["method"], motion.INITIAL.index(v), hour
            if slot in data or launch.date().isoformat() != r["local_day"]:
                raise ValueError("Inconsistent launch clock")
            data[slot] = (float(r["closest_m"])/1000, r["truncated"] == "True")
    if len(data) != 5*12*72:
        raise ValueError("Incomplete trajectory summary")
    return data


def render(data):
    buf = ['<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="830" viewBox="0 0 1340 830" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">Chaitén wind paths passing Chumildén, 27 to 29 May 2008</title>',
           '<desc id="desc">The main grid shows 864 accepted path portions. Ten come within two '
           'kilometres horizontally, five on each of the final two launch days. The lower grid '
           'compares launch hours under alternate wind sampling. These are horizontal distances '
           'at altitude and cannot establish deposition.</desc>',
           '<rect width="1340" height="830" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, s, size=15, color=INK, anchor="start", weight=400):
        buf.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')

    def box(x, y, w, h, fill, hint=""):
        content = f"<title>{escape(hint)}</title>" if hint else ""
        buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}">{content}</rect>')

    def mark(x, y):
        buf.append(f'<path d="M{x+2} {y+18} l9 -13" stroke="#67808D" stroke-width="1.25"/>')

    def tick(hour):
        return 190+14*hour+10*(hour//24)

    def clock(y):
        for day in range(3):
            base = day*24
            left = tick(base)
            text(left+167, y, f"{27+day} May", 17, INK, "middle", 700)
            box(left, y+7, 335, 1, RULE)
            for k in range(0, 24, 6):
                text(tick(base+k)+6, y+27, f"{k:02d}", 13, SOFT, "middle")

    text(32, 37, "How close did the wind paths come to Chumildén?", 26, INK, weight=700)
    text(32, 66, "Minimum horizontal separation aloft by release height, descent rate and Chilean launch hour (UTC−4) in May 2008.", 17, SOFT)
    for j, caption in enumerate(("≤1 km", "1–2 km", "2–5 km", ">5 km")):
        x = 33+125*j
        box(x, 87, 19, 17, BINS[j])
        text(x+28, 101, caption)
    box(545, 84, 13, 23, BINS[3])
    mark(545, 84)
    text(566, 101, "Track stopped early. A later approach remains unresolved.")
    clock(142)
    text(31, 168, "m", 14, SOFT)
    text(100, 168, "m/s ↓", 14, SOFT)
    text(1271, 168, "≤2 km", 14, SOFT, "middle")
    for i, (height, rate) in enumerate(motion.INITIAL):
        y = 181+25*i+9*(i//4)
        text(31, y+17, int(height), 15, INK)
        text(101, y+17, f"{rate:.2f}" if rate else "fixed", 15, SOFT)
        times = 0
        for h in range(72):
            d, early = data["hourly", i, h]
            times += d <= 2
            b = sum(d > limit for limit in (1., 2., 5.))
            label = f"{27+h//24} May {h%24:02d} h, {int(height)} m, {rate:.2f} m/s, " + f"{d:.2f} km"
            box(tick(h), y, 13, 23, BINS[b], label+(", truncated" if early else ""))
            if early:
                mark(tick(h), y)
        text(1271, y+17, times, 15, INK, "middle", 700)
    text(32, 538, "Launch-hour sensitivity", 21, INK, weight=700)
    text(320, 538, "A number gives the paths within 2 km among the 12 trials in that hour. Blank means none.", 15, SOFT)
    clock(571)
    text(1271, 598, "Total", 14, SOFT, "middle")
    for j, (method, caption) in enumerate(METHODS.items()):
        y = 610+26*j
        text(31, y+17, caption, 15)
        total = 0
        for h in range(72):
            n = sum(data[method, i, h][0] <= 2 for i in range(12))
            box(tick(h), y, 13, 23, BINS[0] if n else BINS[3])
            if n:
                text(tick(h)+6.5, y+17, n, 14, "white", "middle", 700)
            total += n
        text(1271, y+17, total, 15, INK, "middle", 700)
    box(32, 756, 1270, 1, RULE)
    text(32, 783, "ERA5 horizontal advection from Chaitén for at most 6 h. The upper grid uses hourly bilinear winds and 60 s steps.", 15, SOFT)
    text(32, 808, "A retained trajectory ends at or above 1,500 m. Approach counts do not show ash concentration or ground deposition.", 15, INK)
    return ("\n".join(buf)+"\n</g></svg>\n").encode()


def run(verify=True):
    body = render(rows())
    if not verify:
        OUTPUT.write_bytes(body)
    elif OUTPUT.read_bytes() != body:
        raise ValueError("Approach graphic changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
