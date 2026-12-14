"""St Vincent phase evidence. Separate seismic clocks, plume detections and collections."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image

from benchmarks.st_vincent_sources import AUDIT, ROOT, SRC, csv_rows, manifest


OUT = AUDIT / "timing"
GSL = "https://ueaeprints.uea.ac.uk/id/eprint/91984/1/SP539_2022_286.pdf"
ACP = "https://acp.copernicus.org/articles/23/15209/2023/acp-23-15209-2023"
EXTRA = {
    "abi-t4.xlsx": (ACP + "-t04.xlsx", 9475, "39e476e4514cf7c4c739808dbe73762e9ae14929ead4c5c8dc909947915be58d"),
    "flux-s2.xls": ("https://ndownloader.figshare.com/files/40014915", 81920,
                    "b492d8b8f2449f906b7b9e824783341c314b20147d2759b237bd24d992813ff1"),
    "flux21-1.pdf": (GSL, 2330064, "e4eb01c4000b53919065386096ee26353ca7ede02e3ab346b75610f55b14d4d8"),
}
MANUAL = {
    "cole-table6.csv": "054b69a8e77eb5296ac5ef7dd249b7d9b48f2dc3e32f431d5066eb494c1b64ee",
    "table4-volumes.csv": "7ac75b248a07dd5e0f53f1deb1ad98b6e355efdb5ab22c7f83498fb064b1d900",
}
SECTIONS = {
    "cole-figure11.jpeg": ("seq21-uea.pdf", 4033568, 218682,
                            "5f7c23634b7fd1ae4ba0a017f9c6c0d939efa0b21cbd0956329300ae5eafa3b9"),
    "joseph-figure4.jpeg": ("joseph2022.pdf", 824235, 179369,
                             "2d9dc84045b042a4bc2f12b32ad3a03469f916e6b58b234cd82e5c4f0114fb01"),
}
LOCAL = "dcbbf23d073071e3881b4039a5c6a07048b8973be7875cbeb4af2a3384d7b869"
EDITION = {
    "sparks-s2.csv": "59a4f7b1e2f1093c8ad32a064c9090351f470b5d2608e505b09bb0bd8ea8681d",
    "taylor-t4.csv": "36d38c38f5fdd1566e63d62af9874f5126580477743f2ef178bff98afd636d6c",
    **{k: r[-1] for k, r in SECTIONS.items()},
}
STAMP = "%Y-%m-%dT%H:%MZ"


def read(name, digest):
    d = name.read_bytes()
    if sha256(d).hexdigest() != digest:
        raise ValueError(f"Timing evidence changed: {name}")
    return d


def rows(payload):
    return list(csv.DictReader(StringIO(payload.decode())))


def collect(cache, fetch):
    """Retrieve public articles and two small tables. No credentials or macros."""
    cache = cache.expanduser().resolve()
    if cache.is_relative_to(ROOT):
        raise ValueError("Keep originals outside the repository")
    sources = {r["file"]: (r["url"], int(r["bytes"]), r["sha256"])
               for r in manifest() if r["file"] in ("seq21-uea.pdf", "joseph2022.pdf", "dust21-3.pdf", "g2019.pdf")}
    result = {}
    for name, (url, n, digest) in (sources | EXTRA).items():
        path = (cache / name).resolve()
        if path.parent != cache:
            raise ValueError("Unexpected cache path")
        if fetch and not path.exists():
            with urlopen(url, timeout=90) as response:
                d = response.read(n + 1)
            if len(d) != n or sha256(d).hexdigest() != digest:
                raise ValueError(f"Unverified download for {name}")
            cache.mkdir(parents=True, exist_ok=True)
            path.write_bytes(d)
        result[name] = read(path, digest)
    return result


def pulses(payload):
    """Read time text and Excel dates in A2:D41, all 40 populated rows in Sparks S2."""
    import xlrd
    book = xlrd.open_workbook(file_contents=payload)
    sheet = book.sheet_by_index(0)
    if (book.datemode != 0 or sheet.name != "Explosions results indep K,n"
            or sheet.row_values(0)[:4] != ["Event_Id", "RSAM pulse onset\nT-o-D [UTC]",
                                            "Total event duration (min)", "Spike baseline dur [min]"]):
        raise ValueError("Unexpected Sparks S2 structure or date handling")
    result = []
    for i in range(1, sheet.nrows):
        event, value, duration, spike = sheet.row_values(i)[:4]
        if not any((event, value, duration, spike)):
            continue
        date = sheet.cell_type(i, 1) == xlrd.XL_CELL_DATE
        if date:
            t = xlrd.xldate_as_datetime(value, 0)
        else:
            t = datetime.strptime(value, "%d/%m/%Y %H:%M")
        if t.microsecond:
            raise ValueError("Check sub-second precision")
        result.append(dict(xls_row=i+1, event=format(event, "g") if isinstance(event, float) else event,
                           cell="date" if date else "text", raw_value=value,
                           utc=t.strftime("%Y-%m-%dT%H:%M:%SZ" if date else STAMP),
                           total_duration_min=duration, spike_baseline_min=spike))
    if len(result) != 40:
        raise ValueError("Unexpected pulse count")
    return csv_rows(result)


def dates(start, end):
    """Resolve same-day end ranges, one midnight crossing and one short year."""
    start = datetime.strptime(start, "%d/%m/%Y %H:%M")
    early, *tail = end.split("–")
    clock = "%d/%m/%y %H:%M" if len(early) == 14 else "%d/%m/%Y %H:%M"
    early = datetime.strptime(early, clock)
    late = early
    if tail:
        s, = tail
        s = early.strftime("%d/%m/%Y ") + s if len(s) == 5 else s
        late = datetime.strptime(s, "%d/%m/%Y %H:%M")
    if not start <= early <= late:
        raise ValueError("Check range boundary or midnight")
    return start, early, late


def abi(payload):
    """Extract original event number and clocks in Taylor et al. Table 4."""
    with ZipFile(BytesIO(payload)) as z:
        strings = ["".join(t.text or "" for t in node.iterfind(".//{*}t"))
                   for node in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        cells = {}
        for c in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iterfind(".//{*}c"):
            value = c.findtext("{*}v")
            if value is not None:
                cells[c.attrib["r"]] = strings[int(value)] if c.get("t") == "s" else value
    if cells["C2"] != "yyyy hh:mm UTC)" or cells["D2"] != "yyyy hh:mm UTC)":
        raise ValueError("Expected UTC dates")
    result = []
    for i in range(3, 39):
        if i == 17:  # row contains only the latest end of event 14
            continue
        if f"A{i}" in cells:
            phase = cells[f"A{i}"]
        event = cells[f"B{i}"]
        start, end = cells[f"C{i}"], cells[f"D{i}"]
        if i == 16:
            end += cells["D17"]
        t, a, b = dates(start, end)
        result.append(dict(xlsx_row="16+17" if i == 16 else i, phase=phase, event=event,
                           start_printed=start, end_printed=end, utc=t.strftime(STAMP),
                           earliest_end_utc=a.strftime(STAMP), latest_end_utc=b.strftime(STAMP)))
    if [int(r["event"]) for r in result] != list(range(1, 36)):
        raise ValueError("Unexpected ABI event numbering")
    return csv_rows(result)


def extract(data):
    tables = {"sparks-s2.csv": pulses(data["flux-s2.xls"]), "taylor-t4.csv": abi(data["abi-t4.xlsx"])}
    for name, (article, offset, size, digest) in SECTIONS.items():
        d = data[article][offset:offset+size]
        if sha256(d).hexdigest() != digest:
            raise ValueError("Unexpected JPEG stream")
        tables[name] = d
    return tables


def instant(s):
    return datetime.fromisoformat(s[:-1]) if s.endswith("Z") else datetime.fromisoformat(s)


def minutes(a, b):
    seconds = (a - b).total_seconds()
    if seconds % 60:
        raise ValueError("Sub-minute time supplied to minute comparison")
    return int(seconds/60)


def clock(row, key):
    # Dots in the printed time stand for clock separators, not decimal hours.
    s = row[key]
    if not s:
        return None
    if key == "plume_clock" and row["event"] == "2,3,4":
        s = s.split()[0]
    return datetime.strptime(f"2021-04-{row['day_April_2021']} {s.replace('.', ':')}", "%Y-%m-%d %H:%M")


def align(cole, sparks, taylor):
    """Compare only homologous identified spikes. Plume pairings are nearest times."""
    key = {r["event"]: r for r in sparks}
    out = []
    for r in cole:
        event = r["event"]
        reference = key[event.split(",")[0]]
        onset = clock(r, "rsam_clock")
        plume = clock(r, "plume_clock")
        seismic = instant(reference["utc"])
        link = dict(event=event, unit=r["unit"], cole_spike_utc=onset.strftime(STAMP),
                    cole_spike_minutes=r["duration_min"], sparks_s2_event=reference["event"],
                    sparks_s2_utc=reference["utc"], s2_spike_minutes=reference["spike_baseline_min"],
                    sparks_minus_cole_min=minutes(seismic, onset),
                    cole_plume_utc=plume.strftime(STAMP) if plume else "",
                    cole_plume_end_utc="2021-04-10T04:30Z" if event == "2,3,4" else "",
                    reference_for_nearest="plume" if plume else "spike")
        times = sorted(taylor, key=lambda x: abs(instant(x["utc"]) - (plume or onset)))
        a = instant(times[0]["utc"])
        out.append(dict(**link, nearest_abi=times[0]["event"], abi_utc=times[0]["utc"],
                        abi_minus_cole_spike_min=minutes(a, onset),
                        abi_minus_sparks_min=minutes(a, seismic),
                        abi_minus_cole_plume_min=minutes(a, plume) if plume else "",
                        next_abi=times[1]["event"], next_signed_minutes=minutes(
                            instant(times[1]["utc"]), plume or onset)))
    return out


def volumes(raw):
    """Check a published bulk to DRE conversion, allowing symmetric print rounding."""
    comparisons = []
    for row in raw:
        for key in ("mean", "5", "50", "95"):
            x = Decimal(row["Cole_" + key])
            y = Decimal(row["Sparks_maps_" + key])
            c = Decimal("0.6")
            diff = y - c * x
            tol = (Decimal(10) ** y.as_tuple().exponent + c * Decimal(10) ** x.as_tuple().exponent) / 2
            comparisons.append(dict(unit=row["unit"], statistic=key, cole_bulk_Mm3=x,
                                    ratio=c, implied_DRE_Mm3=c*x, sparks_isopach_DRE_Mm3=y,
                                    residual_Mm3=diff, max_rounding_Mm3=tol,
                                    exceeds_rounding=abs(diff) > tol))
    return comparisons


def catches(ground, alignments, windows):
    """Calendar overlap is neither eruption-source attribution nor deposition timing."""
    checks = []
    for station, day, start, end, offset in (("SV_13", 10, None, "05:40", 4),
                                              ("SV_14", 10, "05:40", "12:00", 4),
                                              ("SV_15", 10, "12:00", "14:00", 4),
                                              ("BB_02", 12, "06:00", "11:00", 4),
                                              ("BB_02", 12, "06:00", "11:00", 0)):
        row, = [r for r in ground if r["sample"] == station]
        text = row["deposit_note"]
        if (end not in text or start and start not in text
                or row["collected"] != f"2021-04-{day}"):
            raise ValueError("Check timing of dry samples")
        def t(s):
            return datetime.fromisoformat(row["collected"] + "T" + s) + timedelta(hours=offset)
        a, b = t(start) if start else None, t(end)

        def eligible(x):
            return (a is None or x >= a) and x < b
        # For the open interval initial catch consider the entire listed sequence.
        spikes = [r["event"] for r in alignments if eligible(instant(r["cole_spike_utc"]))]
        new = [r["event"] for r in windows if eligible(instant(r["utc"]))]
        overlap = [r["event"] for r in windows if instant(r["utc"]) < b
                   and (a is None or instant(r["latest_end_utc"]) > a)]
        checks.append(dict(station=station, source=text, hours_added_to_clock=offset,
                           from_utc=a.strftime(STAMP) if a else "", until_utc=b.strftime(STAMP),
                           cole_rsams="|".join(spikes), abi_starts="|".join(new),
                           possible_abi_window_overlap="|".join(overlap)))
    return checks


# Native JPEG pixels, zero-based centres. Midpoints of Cole's date bins are
# midday. Confirm the implied half-day ticks using all of the unlabelled marks.
AXES = {
    "cole-figure11.jpeg": (9, .5, 800, [163, 292.5, 422, 552, 681.5,
                                         811, 941, 1071, 1200.5], 440, 595),
    "joseph-figure4.jpeg": (8, 1, 485, [83.5, 373.5, 663.5, 953.5], 201, 333),
}


def amplitudes(images, aligned):
    """Read pixel profiles in the two printed traces, keeping raw clock alternatives."""
    result = []
    for name, (day, step, y, ticks, top, bottom) in AXES.items():
        m = np.array(Image.open(BytesIO(images[name])).convert("L"))
        if max(min(m[y, int(x):int(x)+2]) for x in ticks) > 140:
            raise ValueError("Unexpected time axis in RSAM panel")
        slope, left = np.polyfit(np.arange(len(ticks)) * step * 1440, ticks, 1)
        epoch = datetime(2021, 4, day)
        for r in aligned:
            c, s = [instant(r[k]) for k in ("cole_spike_utc", "sparks_s2_utc")]
            if c > epoch + timedelta(days=step * (len(ticks) - 1)):
                continue
            start = left + slope * minutes(c, epoch)
            stop = left + slope * minutes(s, epoch)
            for x in range(round(min(start, stop))-6, round(max(start, stop))+7):
                yy = m[top:bottom, x]
                def above(threshold):
                    ink = np.flatnonzero(yy < threshold)
                    return bottom - top - int(ink[0]) if ink.size else 0
                result.append(dict(figure=name, event=r["event"], x_px=x,
                                   min_per_pixel=f"{1/slope:.3f}",
                                   cole_x=f"{start:.1f}", sparks_x=f"{stop:.1f}",
                                   minutes_from_cole=f"{(x-start)/slope:.1f}",
                                   ink_60_px=above(60), ink_90_px=above(90), ink_120_px=above(120)))
    return result


def figure(links, windows, catches, columns):
    """10 April UTC comparison. One minute per horizontal unit in upper panel."""
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1460 825" width="1460" height="825">',
        '<title>Plume, ground and seismic clocks on 10 April 2021</title>',
        '<rect width="1460" height="825" fill="white"/><g font-family="DejaVu Sans,sans-serif">',
    ]
    navy, gray, blue, green, red = "#173045", "#506478", "#0065a4", "#007e62", "#ac4527"

    def label(x, y, txt, size=16, color=navy, anchor="start"):
        items.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{txt}</text>')

    def bar(a, y, b, col, h=10):
        items.append(f'<rect x="{a:.1f}" y="{y-h/2:g}" width="{b-a:.1f}" height="{h}" fill="{col}"/>')

    def line(x, a, b, col):
        items.append(f'<path d="M{x:.1f} {a} V{b}" stroke="{col}" stroke-width="1.3"/>')

    def dot(x, y, col):
        items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="{col}"/>')

    def minute(s):
        return (instant(s) - datetime(2021, 4, 10, 4)).total_seconds()/60 + 210

    label(30, 43, "St Vincent   /   10 April 2021   /   UTC", 27)
    label(30, 74, "Each row uses its own clock. Ground collections can contain material from earlier emissions.", 18, gray)
    for h in range(0, 21, 2):
        x = 210 + h * 60
        line(x, 114, 387, "#c3d1dd")
        label(x, 106, f"{h+4:02d}:00", 15, gray, "middle")
    for y, desc in [(149, "Cole spike"), (210, "Sparks onset"), (259, "Cole plume"),
                    (317, "Taylor ABI"), (376, "Ratho Mill")]:
        label(30, y, desc, 18)
    for r in links:
        a = minute(r["cole_spike_utc"])
        if not 210 <= a < 1410:
            continue
        col = dict(U1=navy, U2=blue, U3=red, U4=gray)[r["unit"]]
        bar(a, 144, a+float(r["cole_spike_minutes"]), col)
        dot(a, 144, col)
        label(a, 131, r["event"], 14, col, "middle")
        label(a, 169, r["unit"], 14, col, "middle")
        b = minute(r["sparks_s2_utc"])
        dot(b, 205, navy if b == a else red)
        if b != a:
            label(b, 194, "18:50", 14, red, "middle")
        if r["cole_plume_utc"]:
            dot(minute(r["cole_plume_utc"]), 254, gray)
    for r in windows:
        a, b, c = (minute(r[k]) for k in ("utc", "earliest_end_utc", "latest_end_utc"))
        if c <= 210 or a >= 1410:
            continue
        bar(max(210, a), 311, min(1410, c), "#b2dace", 15)
        if b > 210:
            bar(max(210, a), 311, min(1410, b), green, 15)
        if a >= 210:
            line(a, 298, 324, navy)
        label(max(216, a), 291, r["event"], 14, green, "middle")
    # The first catch is left-open. The plotted segment stops at the axis limit.
    for r, col in zip(catches[:3], [navy, gray, navy], strict=True):
        a = minute(r["from_utc"]) if r["from_utc"] else 210
        b = minute(r["until_utc"])
        bar(a, 369, b, col, 27)
        label((a+b)/2, 375, r["station"], 16, "white", "middle")
    for x, t in [(550, "09:40"), (930, "16:00"), (1050, "18:00")]:
        label(x, 405, t, 15, navy, "middle")
    label(30, 438, "Cole bars show spike duration. Green bars end at the earliest visible plume end, pale green at the latest.", 16, gray)
    label(30, 461, "Numbers are source event IDs. Taylor 2 and 14 cross the plot limits. SV_13 began before the plotted interval.", 16, gray)
    label(30, 510, "Event 13   /   printed seismic profiles", 23)
    label(30, 542, "An early rise and a broad crest", 18)
    label(30, 570, "can put different times on a single", 18)
    label(30, 598, "signal. Both likely represent SVV.", 18)
    label(30, 650, "Ink height is relative within each", 16, gray)
    label(30, 674, "panel. All times read from printed", 16, gray)
    label(30, 698, "axes are approximate.", 16, gray)
    for i, (name, desc) in enumerate((("cole", "Cole, Fig. 11"), ("joseph", "Joseph, Fig. 4a"))):
        x0 = 620 + i*520
        label(x0-180, 505, desc, 18)
        for dt, text, col in [(-20, "18:10", gray), (0, "18:30", blue), (20, "18:50", red), (40, "19:10", gray)]:
            x = x0 + dt*5.25
            line(x, 527, 700, col if dt in (0, 20) else "#c3d1dd")
            label(x, 722, text, 15, col, "middle")
        data = [r for r in columns if r["event"] == "13" and r["figure"].startswith(name)]
        top = max(r["ink_90_px"] for r in data)
        series = [(x0 + float(r["minutes_from_cole"]) * 5.25, 695 - 144*r["ink_90_px"]/top) for r in data]
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in series)
        items.append(f'<polyline points="{points}" stroke="{navy}" stroke-width="2" fill="none"/>')
        for x, y in series:
            dot(x, y, navy)
    label(30, 765, "Timing data adapted from Cole, Sparks, Taylor, Horwell and Joseph et al. (CC BY 4.0).", 15, gray)
    label(30, 790, "Source editions, uncertainty and calculation details accompany the figure in timing/README.md.", 15, gray)
    return ("\n".join(items) + "\n</g></svg>\n").encode()


def products(excerpts):
    for name, digest in EDITION.items():
        if sha256(excerpts[name]).hexdigest() != digest:
            raise ValueError(f"Timing excerpt changed: {name}")
    raw = {k: rows(read(OUT / k, digest)) for k, digest in MANUAL.items()}
    tables = rows(excerpts["taylor-t4.csv"])
    links = align(raw["cole-table6.csv"], rows(excerpts["sparks-s2.csv"]), tables)
    samples = rows(read(SRC / "horwell-table1.csv", LOCAL))
    overlaps = catches(samples, links, tables)
    profiles = amplitudes(excerpts, links)
    return {
        "event-comparison.csv": csv_rows(links),
        "collection-overlap.csv": csv_rows(overlaps),
        "volume-check.csv": csv_rows(volumes(raw["table4-volumes.csv"])),
        "rsam-columns.csv": csv_rows(profiles),
        "comparison.svg": figure(links, tables, overlaps, profiles),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Use external sources, including both original workbooks")
    p.add_argument("--fetch", action="store_true", help="Fetch missing cache entries by public URL")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.fetch and not args.cache:
        p.error("--fetch needs --cache")
    excerpts = (extract(collect(args.cache, args.fetch)) if args.cache
                else {k: read(OUT / k, v) for k, v in EDITION.items()})
    for name, data in (excerpts | products(excerpts)).items():
        path = OUT / name
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"Changed product: {path}")
    print("Verified 40 pulses, 35 ABI windows, 30 reported stratigraphic timing rows")


if __name__ == "__main__":
    main()
