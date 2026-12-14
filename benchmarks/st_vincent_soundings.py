"""Regional IGRA 2.2 wind observations during the St Vincent explosive phase.

Independent contextual observations only. This comparison estimates neither
ash trajectories nor the contribution of a particular pulse to a ground site.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
from math import sin, cos, radians
from pathlib import Path
from statistics import median
from urllib.request import urlopen
from zipfile import ZipFile

from benchmarks.st_vincent_evidence import GEOD, ORIGIN
from benchmarks.st_vincent_sources import AUDIT, ROOT, SRC, csv_rows
from benchmarks.st_vincent_timing import LOCAL, STAMP, instant, read, rows


OUT = AUDIT / "soundings"
BASE = "https://www.ncei.noaa.gov/pub/data/igra/"
# Station ID, station-list position, downloaded archive SHA-256, 8–23 April
# nominal UTC selection SHA-256. Validate the latter across daily reissues.
ARCHIVES = {
    "BBM00078954": ((-59.4922, 13.0716),
                    "a8b18a5ffe13b439e0ef87ba0899ab8af072ee1e777279e0114593c7622c5b96",
                    "bcf557599063ad1dbcc5f9a407e7b5c833c894426f226b008c3771b6aef4052c"),
    "GPM00078897": ((-61.5164, 16.2639),
                    "191fab0f6ea0179b592cb707a349bcfc4fe79c89b61435633e202f21fba9195d",
                    "e9fa776e066cd94e4e108f33b9966e7cb3ce563aac3bfd19581b8a3c31baa9a2"),
    "TDM00078970": ((-61.3432, 10.5917),
                    "be3d8ebdca196105de5c88c37bb47c42fd6aa0cce15f5197bbe035964dad08a3",
                    "712f50f8a76b620adab01fa145be61c351537f3aa054ed77d96bb5b52353b61b"),
}
EDITION = {
    "profiles.csv": "5b6cbf2354dcd09b91270d49054cac911b50268abe2ff7287267cebc56632324",
    "standard-levels.csv": "968e799d7c5587f6147789d2a82a87de1ed4eea0ebe9ff1d61513adf7099cd16",
}
AIRPORT = "dc8d35ca0720c79e28a23dcae7a6a9d4046d5fb4da7cb25bba9199bde1bcecd7"
WINDOWS = "3d7d844062fb0ce1ae1787563c4a7ee39fc973c3eb137f3a2dc707064abf0312"
MISSING = {-8888, -9999}


def file(cache, name, url, fetch, limit):
    path = (cache / name).resolve()
    if path.parent != cache:
        raise ValueError("Unexpected cache file")
    if not path.exists() and fetch:
        with urlopen(url, timeout=120) as f:
            data = f.read(limit+1)
        if len(data) > limit:
            raise ValueError("Unexpected response size")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if path.stat().st_size > limit:
        raise ValueError("Unexpected file size")
    return path


def check_stations(path):
    selected = {}
    for s in path.read_text(encoding="utf-8").splitlines():
        if not s[:11].strip():  # one row of years and counts alone
            continue
        lon, lat = float(s[21:30]), float(s[12:20])
        if (-64 < lon < -58 and 9 < lat < 17
                and int(s[72:76]) <= 2021 <= int(s[77:81])):
            selected[s[:11]] = (lon, lat)
    if selected != {k: v[0] for k, v in ARCHIVES.items()}:
        raise ValueError("Review station history and 2021 station selection")


def select(path, station):
    """Retain complete reports for the nominal date range, including blank fields."""
    archive = sha256(path.read_bytes()).hexdigest()
    if archive != ARCHIVES[station][1]:
        print(station, "archive changed, checking event records", archive)
    with ZipFile(path) as z:
        info, = z.infolist()
        if info.filename != station+"-data.txt" or info.file_size > 300_000_000:
            raise ValueError("Unexpected IGRA station archive")
        with z.open(info) as stream:
            # Records outside the target month need only a header test.
            prefix = f"#{station} 2021 04 ".encode()
            carry, selected, keep = b"", [], False
            while chunk := stream.read(1 << 20):
                text = carry + chunk
                end = text.rfind(b"\n")
                carry = text[end+1:]
                if end == -1:
                    raise ValueError("No complete lines in IGRA block")
                if not keep and prefix not in text:
                    continue
                for line in text[:end+1].splitlines():
                    if line.startswith(b"#"):
                        keep = line.startswith(prefix) and 8 <= int(line[21:23]) <= 23
                    if keep:
                        selected.append(line + b"\n")
    data = b"".join(selected)
    if sha256(data).hexdigest() != ARCHIVES[station][2]:
        raise ValueError(f"Review revised IGRA observations for {station}")
    return data


def reports(data, station):
    """Decode pressure-level records, retaining raw integer units and missing codes."""
    lines = data.decode("ascii").splitlines()
    i = 0
    while i < len(lines):
        h = lines[i]
        n = int(h[32:36])
        if len(h) != 71 or h[:12] != "#"+station or i+n >= len(lines):
            raise ValueError("Invalid station report")
        nominal = datetime.strptime(h[13:26], "%Y %m %d %H")
        hhmm = h[27:31]
        origin = (int(h[63:71])/10000, int(h[55:62])/10000)
        if origin != ARCHIVES[station][0] or h[37:45].strip() != "ncdc-gts":
            raise ValueError("Check source or station position")
        # Nominal hours and release hours are distinct. For reports at midnight
        # RELTIME commonly points to the preceding day, absent an explicit date.
        tm = datetime.strptime(hhmm, "%H%M")
        launch = nominal.replace(hour=tm.hour, minute=tm.minute)
        if launch > nominal:
            launch -= timedelta(days=1)
        if not 0 <= (nominal-launch).total_seconds() <= 7200:
            raise ValueError("Check release date")
        labels = dict(station=station, nominal_utc=nominal.strftime(STAMP), release_hhmm=hhmm,
                      launch_utc_assumed=launch.strftime(STAMP))
        block = lines[i+1:i+1+n]
        levels = []
        for j, r in enumerate(block, 1):
            if len(r) != 52 or r[0] not in "123":
                raise ValueError("Unexpected IGRA level")
            if r[0] != "1":
                continue
            levels.append(dict(**labels, index=j, minor=r[1], elapsed_mmmss=r[3:8].strip(),
                               pressure_pa=int(r[9:15]), pflag=r[15].strip(), gph_m=int(r[16:21]),
                               zflag=r[21].strip(), wind_from_deg=int(r[40:45]),
                               speed_tenths_m_s=int(r[46:51])))
        yield dict(**labels, lat=f"{origin[1]:.4f}", lon=f"{origin[0]:.4f}",
                   p_source=h[37:45].strip(), np_source=h[46:54].strip(), report_levels=n,
                   standard=len(levels), other_pressure=sum(v[0] == "2" for v in block),
                   non_pressure=sum(v[0] == "3" for v in block)), levels
        i += 1+n


def recover(cache, fetch=False):
    cache = cache.expanduser().resolve()
    if cache.is_relative_to(ROOT):
        raise ValueError("Keep original IGRA archives outside the repository")
    check_stations(file(cache, "igra-station-list.txt", BASE+"igra2-station-list.txt", fetch, 500_000))
    profiles, levels = [], []
    for station in ARCHIVES:
        name = f"{station}-data.txt.zip"
        p = file(cache, name, BASE+"data/data-por/"+name, fetch, 80_000_000)
        for row, data in reports(select(p, station), station):
            profiles.append(row)
            levels.extend(data)
    return {"profiles.csv": csv_rows(profiles), "standard-levels.csv": csv_rows(levels)}


def directions():
    """WGS84 geodesics from the frozen origin to source-distinct locations."""
    ground = rows(read(SRC / "horwell-table1.csv", LOCAL))
    points = {k: a[0] for k, a in ARCHIVES.items()}
    points.update({r["sample"]: (float(r["W_deg_signed"]), float(r["N_deg"])) for r in ground
                   if r["sample"] in ("SV_12", "SV_13", "BB_01", "BB_02")})
    table = []
    for name, (lon, lat) in points.items():
        angle, _, m = GEOD.inv(*ORIGIN, lon, lat)
        table.append(dict(site=name, lon=f"{lon:.7f}", lat=f"{lat:.7f}", km=f"{m/1000:.3f}",
                          azimuth_deg=f"{angle%360:.3f}"))
    return table


def components(speed, azimuth):
    """Input is a meteorological direction FROM, output is an EN vector towards."""
    if speed < 0 or not 0 <= azimuth <= 360:
        raise ValueError("Invalid reported wind")
    t = radians(azimuth)
    east, north = -speed*sin(t), -speed*cos(t)
    return tuple(0. if abs(x) < 1e-10 else x for x in (east, north))


def vectors(levels, places):
    for r in levels:
        era = int(r["elapsed_mmmss"])
        utc = ""
        if era not in MISSING:
            m, s = divmod(era, 100)
            if m < 0 or s > 59:
                raise ValueError("Check elapsed clock")
            utc = (instant(r["launch_utc_assumed"]) + timedelta(minutes=m, seconds=s)).isoformat()+"Z"
        speed, azimuth = int(r["speed_tenths_m_s"]), int(r["wind_from_deg"])
        pressure, height = int(r["pressure_pa"]), int(r["gph_m"])
        if pressure <= 0 or pressure % 100:
            raise ValueError("Check pressure scale")
        row = dict(station=r["station"], nominal_utc=r["nominal_utc"], index=r["index"],
                   launch_utc_assumed=r["launch_utc_assumed"],
                   level_utc_if_timed=utc, hPa=pressure//100, gph_m=height if height not in MISSING else "")
        ok = speed not in MISSING and azimuth not in MISSING
        if ok:
            u, v = components(speed/10, azimuth)
        row.update(east_m_s=f"{u:.3f}" if ok else "", north_m_s=f"{v:.3f}" if ok else "",
                   toward_deg=(azimuth+180)%360 if ok and speed else "")
        for site in places:
            # Spatial diagnostics only. The air between stations is unmeasured.
            if site["site"].startswith(("GPM", "TDM")):
                continue
            az = radians(float(site["azimuth_deg"]))
            value = u*sin(az) + v*cos(az) if ok else None
            row["along_"+site["site"]+"_m_s"] = f"{value:.3f}" if ok else ""
        yield row


def summaries(profiles, data):
    """Use levels present with wind at every station and time for a common comparison."""
    counter = Counter((r["station"], r["nominal_utc"], r["hPa"]) for r in data)
    if not all(v == 1 for v in counter.values()):
        raise ValueError("Repeated standard pressure")
    output = []
    for profile in profiles:
        key = {k: profile[k] for k in ("station", "nominal_utc", "launch_utc_assumed")}
        reported = [r for r in data if all(r[k] == v for k,v in key.items())]
        if len(reported) != int(profile["standard"]):
            raise ValueError("Profile does not match reported standard levels")
        for name, desired in (("1000_925", [1000,925]), ("850_700_500", [850,700,500]),
                              ("400_300_250_200_150_100", [400,300,250,200,150,100])):
            group = [r for r in reported if r["hPa"] in desired]
            if len(group) != len(desired) or any(r["east_m_s"] == "" for r in group):
                raise ValueError("Missing wind in common comparison")
            u = [float(r["east_m_s"]) for r in group]
            v = [float(r["north_m_s"]) for r in group]
            output.append(dict(**key, levels_hPa=name, n=len(group),
                               toward_east=sum(x > 0 for x in u), toward_west=sum(x < 0 for x in u),
                               east_median_m_s=f"{median(u):.3f}", north_median_m_s=f"{median(v):.3f}"))
    return output


def timeline(places):
    """Straight-line mean speed required for a hypothetical arrival by a given clock."""
    from benchmarks.st_vincent_timing import MANUAL, OUT as CLOCKS, clock

    km = {r["site"]: float(r["km"]) for r in places}
    stations = rows(read(AUDIT / "airport-weather.csv", AIRPORT))
    weather = min(r["UTC"] for r in stations if r["station"] == "TBPB" and r["ash_code"] == "VA")
    limits = [("BBM00078954", "first_TBPB_VA", datetime.fromisoformat(weather))]
    for r in rows(read(CLOCKS / "collection-overlap.csv", WINDOWS)):
        name = r["station"]
        place = "SV_13" if name.startswith("SV_") else name
        for key in ("from_utc", "until_utc"):
            if r[key]:
                limits.append((place, name+"_plus_"+r["hours_added_to_clock"]+"_"+key, instant(r[key])))
    cole = rows(read(CLOCKS / "cole-table6.csv", MANUAL["cole-table6.csv"]))
    out = []
    for station, label, stop in limits:
        for r in cole:
            t = clock(r, "rsam_clock")
            if t >= stop:
                continue
            sec = (stop - t).total_seconds()
            out.append(dict(reference=label, clock_utc=stop.strftime(STAMP), site=station, km=km[station],
                            event=r["event"], unit=r["unit"], spike_utc=t.strftime(STAMP),
                            elapsed_minutes=int(sec/60), displacement_over_time_m_s=f"{km[station]*1000/sec:.3f}"))
    return out


def chart(winds):
    """Compare the same pressure levels and nominal hours at all three stations."""
    levels = (100, 150, 200, 250, 300, 400, 500, 700, 850, 925, 1000)
    d = {(r["station"], r["nominal_utc"], r["hPa"]): r for r in winds}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1430 1190" width="1430" height="1190">',
           '<title>Regional radiosonde winds, 8–23 April 2021, 100–1000 hPa</title>',
           '<rect width="1430" height="1190" fill="white"/><g font-family="DejaVu Sans,sans-serif">']

    def label(x, y, text, size=16, anchor="start", color="#183142"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}">{text}</text>')

    def rect(x, y, w, h, colour):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{colour}"/>')

    def shade(u):
        colors = ("#ba5f2e", "#ecaa6c", "#f8dcb1", "#eff1ed", "#b5d8e9", "#70b0d1", "#2c6890")
        return colors[sum(u >= t for t in (-20, -10, -2, 2, 10, 20))]

    label(35, 39, "Which way did regional winds blow during the St Vincent eruption?", 26)
    label(35, 71, "Arrows point downwind. North is up. Colour shows the eastward component in m/s.", 18)
    label(35, 103, "West", 17)
    for i, (u, txt) in enumerate(zip((-25,-15,-5,0,5,15,25),
                                 ("< −20", "−20 to −10", "−10 to −2", "−2 to 2", "2 to 10", "10 to 20", "≥ 20"))):
        x = 106 + 132*i
        rect(x, 82, 129, 30, shade(u))
        label(x+64, 103, txt.replace("<", "&lt;"), 16, "middle", "white" if abs(u)>20 else "#183142")
    label(1042, 103, "East", 17)
    rect(1122, 82, 34, 30, "#f2f3f5")
    label(1166, 103, "No sounding", 17)
    epoch = datetime(2021, 4, 8)
    names = ("Grantley Adams · Barbados", "Le Raizet · Guadeloupe", "Piarco · Trinidad")
    for i, (station, name) in enumerate(zip(ARCHIVES, names, strict=True)):
        top = 190 + i*320
        label(35, top-46, name, 21)
        label(1390, top-46, station, 16, "end")
        label(91, top-9, "hPa", 15, "end")
        for j, level in enumerate(levels):
            label(91, top+23*j+17, level, 15, "end")
        for column in range(32):
            nominal = epoch + timedelta(hours=12*column)
            x = 107 + 40*column
            if column % 2 == 0:
                label(x+39, top-9, f"{nominal.day} Apr", 14, "middle")
            for j, level in enumerate(levels):
                y = top+23*j
                row = d.get((station, nominal.strftime(STAMP), level))
                if not row:
                    rect(x, y, 39, 22, "#f2f3f5")
                    continue
                u = float(row["east_m_s"])
                rect(x, y, 39, 22, shade(u))
                if row["toward_deg"] == "":
                    svg.append(f'<circle cx="{x+19}" cy="{y+11}" r="2" fill="#183142"/>')
                    continue
                col = "white" if u < -20 or u >= 20 else "#183142"
                svg.append(f'<path d="M0 8 V-8 M-4 -3 L0 -8 L4 -3" stroke="{col}" stroke-width="1.7" '
                           f'transform="translate({x+19} {y+11}) rotate({row["toward_deg"]})" fill="none"/>')
    label(35, 1120, "Each date has two columns, 00 and 12 UTC. Launch and observation times differ. Empty cells give no wind information.", 17)
    label(35, 1148, "Rows are pressure levels at equal graphic spacing. Arrow length is fixed. A dot indicates calm.", 16)
    label(35, 1175, "Derived from Durre et al. (2016), NOAA NCEI IGRA 2.2, doi.org/10.7289/V5X63K0Q. Stations are 185–326 km from the adopted origin.", 15)
    return ("\n".join(svg)+"\n</g></svg>\n").encode()


def products(payload):
    for name, digest in EDITION.items():
        if sha256(payload[name]).hexdigest() != digest:
            raise ValueError(f"Changed sounding edition: {name}")
    profiles = rows(payload["profiles.csv"])
    levels = rows(payload["standard-levels.csv"])
    places = directions()
    winds = list(vectors(levels, places))
    return {
        "directions.csv": csv_rows(places),
        "wind-vectors.csv": csv_rows(winds),
        "pressure-groups.csv": csv_rows(summaries(profiles, winds)),
        "displacement-clocks.csv": csv_rows(timeline(places)),
        "winds.svg": chart(winds),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="External IGRA archives")
    p.add_argument("--fetch", action="store_true", help="Retrieve missing files, about 102 MB")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.fetch and not args.cache:
        p.error("--fetch needs --cache")
    payload = (recover(args.cache, args.fetch) if args.cache
               else {k: read(OUT/k, v) for k, v in EDITION.items()})
    for name, data in (payload | products(payload)).items():
        path = OUT / name
        if args.write:
            OUT.mkdir(exist_ok=True)
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"Check {path}")
    print("Checked regional soundings and chronology comparisons")


if __name__ == "__main__":
    main()
