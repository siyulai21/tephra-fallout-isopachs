"""Recover CPC gauge analyses and CR2MET daily fields for the western Chaitén check."""
import argparse
from datetime import date, timedelta
import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZIP_DEFLATED
import zlib

import numpy as np
from scipy.io import netcdf_file

from benchmarks import andes_chaiten_weather as weather
from benchmarks.andes_chaiten import GEOD, VENT
from benchmarks.european_airfall import json_bytes, read_csv

OUT = weather.OUT.parent / "rain"
SOURCE = weather.SOURCE.parent / "rain"
PLAN = "928ba90d2a4acfae8fcb3592f755895e5d378fbd80fd33fc62adcd59dc7e4ffb"
GAUGES = "420f0631a7ca115eef0a47074f44b5969eeacec4c822cc47bfe8c72d5632c9cb"
STATIONS = "87e281e834a944b30cd21088344121d2fa8c9c1b09c1657e93855c49e5f69b4b"
CPC = "https://ftp.cpc.ncep.noaa.gov/precip/CPC_UNI_PRCP/GAUGE_GLB/"
CR2 = "https://zenodo.org/records/7529682/files/CR2MET_pr_v2.5.zip?download=1"
ARCHIVE = 2542740551
CENTRAL = 2542653209
DIRECTORY = "feb400bbd2a76ca3a6ba7c89a468dd28943926a1cc6998420efe16ea7b48dc26"
POINTS = {"village": weather.VILLAGE, "vent": VENT}
DATES = weather.DAYS


def check_plan():
    if sha256((OUT/"PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed precipitation design")
    if (DATES[0], DATES[-1], len(DATES)) != (date(2008, 5, 1), date(2008, 6, 5), 36):
        raise ValueError("Unexpected daily sequence")
    if sha256((OUT/"GAUGES.md").read_bytes()).hexdigest() != GAUGES:
        raise ValueError("Changed station comparison")


def stations():
    """Five actual gauge locations in Pierson et al. (2013), Table 1."""
    path = SOURCE/"gauges.csv"
    if sha256(path.read_bytes()).hexdigest() != STATIONS:
        raise ValueError("Changed gauge transcription")

    def angle(text):
        d, m, s = map(float, text.split())
        return -d-m/60-s/3600

    return {r["site"]: (angle(r["longitude_W"]), angle(r["latitude_S"])) for r in read_csv(path)}


def request(root, name, url, observations, online, span=None, maximum=4_000_000):
    """Select immutable byte ranges and keep original bytes only in the researcher's cache."""
    path = root/name
    start, stop = span or (0, 0)
    if not path.exists():
        if not online:
            raise FileNotFoundError(path)
        headers = {"Range": f"bytes={start}-{stop-1}"} if span else {}
        with urlopen(Request(url, headers=headers), timeout=90) as response:
            if span and (response.status != 206 or response.headers["Content-Range"] !=
                         f"bytes {start}-{stop-1}/{ARCHIVE}"):
                raise ValueError("ZIP archive or range support changed")
            data = response.read(maximum+1)
        if len(data) > maximum or (span and len(data) != stop-start):
            raise ValueError("Unexpected download length")
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    raw = path.read_bytes()
    if span and len(raw) != stop-start:
        raise ValueError("Truncated CR2MET range")
    observations.append(dict(name=name, url=url, start_inclusive=start if span else "",
                             stop_exclusive=stop if span else "", bytes=len(raw),
                             sha256=sha256(raw).hexdigest()))
    return raw


def grids(x, y, *, additional=None):
    """Two complete geographic boxes and one nearest point per gauge. Both axes increase."""
    if not (np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)):
        raise ValueError("Unexpected axis orientation")
    fixed = POINTS | stations()
    if additional and fixed.keys() & additional.keys():
        raise ValueError("Duplicate station identifier")
    for site, (lon, lat) in (fixed | (additional or {})).items():
        delta = (x-lon+180) % 360-180
        i, j = np.argmin(abs(delta)), np.argmin(abs(y-lat))
        if not (0 < i < len(x)-1 and 0 < j < len(y)-1):
            raise ValueError("Incomplete geographic window")
        offsets = (-1, 0, 1) if site in POINTS else (0,)
        for dn in offsets:
            for de in offsets:
                u, v = i+de, j+dn
                lx = float(np.round((x[u]+180.) % 360.-180., 8))
                ly = float(np.round(y[v], 8))
                metres = GEOD.inv(lon, lat, lx, ly)[2]
                yield int(u), int(v), dict(site=site, east=de, north=dn, lon=lx, lat=ly,
                                          distance_m=round(metres, 3))


def record(tag, product, day, amount, *, gauges="", eod="", mask="", sd=""):
    if amount != "" and not 0 <= amount <= 1000:
        raise ValueError("Inspect extreme or unsupported precipitation")
    return dict(product=product, day=day, **tag, rain_mm=amount, gauge_count=gauges,
                end_hour_utc=eod, chile_mask=mask, published_sd_mm=sd)


def gauge(root, observations, online, *, additional=None):
    control = request(root, "cpc-eod", CPC+"DOCU/PRCP_CU_GAUGE_V1.0GLB_0.50deg_EOD.lnx",
                      observations, online)
    eod = np.frombuffer(control, dtype="<f4").reshape(360, 720)
    grid = list(grids(np.arange(.25, 360., .5), np.arange(-89.75, 90., .5), additional=additional))
    for day in DATES:
        url = CPC+"RT/2008/PRCP_CU_GAUGE_V1.0GLB_0.50deg.lnx."+day.strftime("%Y%m%d")+".RT.gz"
        compressed = request(root, "cpc-"+str(day), url, observations, online)
        field = np.frombuffer(gzip.decompress(compressed), dtype="<f4").reshape(2, 360, 720)
        for i, j, cell in grid:
            precip, count = field[:, j, i]
            if count != -999 and (not 0 <= count < 1000 or count != int(count)):
                raise ValueError("Check CPC station counts")
            if eod[j, i] != -999 and not 0 <= eod[j, i] <= 48:
                raise ValueError("Review CPC day boundaries")
            amount = "" if precip == -999 else float(precip)/10.
            yield record(cell, "CPC", day, amount, gauges="" if count == -999 else int(count),
                         eod="" if eod[j, i] == -999 else float(eod[j, i]))


def members(directory):
    if sha256(directory).hexdigest() != DIRECTORY:
        raise ValueError("Different CR2MET central directory")
    # The directory itself has a non-zero absolute offset in the full archive.
    # zipfile reports offsets relative to the beginning of the supplied tail.
    with ZipFile(BytesIO(directory)) as z:
        entries = z.infolist()
        for month in (5, 6):
            member = f"pr/CR2MET_pr_v2.5_day_2008_{month:02d}_005deg.nc"
            k, = [i for i, info in enumerate(entries) if info.filename == member]
            info = entries[k]
            if info.compress_type != ZIP_DEFLATED or info.file_size > 25_000_000:
                raise ValueError("Changed ZIP member")
            yield info, (CENTRAL+info.header_offset, CENTRAL+entries[k+1].header_offset), month


def unzip(raw, member):
    if raw[:4] != b"PK\x03\x04" or struct.unpack_from("<H", raw, 8)[0] != ZIP_DEFLATED:
        raise ValueError("Expected a local deflate ZIP member")
    name, extra = struct.unpack_from("<HH", raw, 26)
    if raw[30:30+name].decode("ascii") != member.filename:
        raise ValueError("Wrong CR2MET month")
    k = 30+name+extra
    z = zlib.decompressobj(-15)
    output = z.decompress(raw[k:k+member.compress_size], max_length=member.file_size+1)
    if (not z.eof or z.unused_data or len(output) != member.file_size
            or zlib.crc32(output) != member.CRC):
        raise ValueError("Failed CR2MET integrity check")
    return output


def scale_cr2(series):
    raw = series[:]
    if (series.dimensions != ("time", "lat", "lon") or series.units != b"mm/day"
            or series.scale_factor != .01 or series.add_offset != 300 or series.missing_value != -32768
            or raw.dtype.str != ">i2"):
        raise ValueError("Changed CR2MET packing")
    return raw


def chile(root, observations, online, *, additional=None):
    directory = request(root, "cr2-directory", CR2, observations, online, (CENTRAL, ARCHIVE))
    for info, span, month in members(directory):
        raw = request(root, ("cr2-may" if month == 5 else "cr2-jun"), CR2, observations, online, span)
        body = unzip(raw, info)
        with netcdf_file(BytesIO(body), mmap=False) as src:
            v = src.variables
            first = date(2008, month, 1)
            n = 31 if month == 5 else 30
            if (v["time"].units != f"days since {first-timedelta(days=1)}".encode()
                    or not np.array_equal(v["time"][:], np.arange(1, n+1))):
                raise ValueError("Unexpected date convention")
            x, y = v["lon"][:], v["lat"][:]
            np.testing.assert_allclose(x, -76.975+np.arange(220)*.05, atol=1.e-10, rtol=0)
            np.testing.assert_allclose(y, -56.975+np.arange(800)*.05, atol=1.e-10, rtol=0)
            rain, sd = scale_cr2(v["pr"]), scale_cr2(v["pr_sd"])
            mask = v["cl_mask"][:]
            if set(np.unique(mask)) != {0, 1}:
                raise ValueError("Unexpected Chile mask")
            grid = list(grids(x, y, additional=additional))
            for t in range(n):
                day = first+timedelta(days=t)
                if day not in DATES:
                    continue
                for i, j, cell in grid:
                    def mm(field):
                        raw = int(field[t, j, i])
                        return "" if raw == -32768 else (raw+30000)/100.
                    yield record(cell, "CR2MET", day, mm(rain), mask=int(mask[j, i]), sd=mm(sd))


def generate(root, online=False):
    observations = []
    rows = list(gauge(root, observations, online))+list(chile(root, observations, online))
    if len(observations) != 40 or len(rows) != 2*36*23:
        raise ValueError("Incomplete gauge or Chile inventory")
    return {"inputs.csv": weather.csv_data(observations),
            "regional.csv.gz": weather.csv_data(rows, compressed=True)}


def run(root=None, *, online=False, verify=True, folder=SOURCE):
    check_plan()
    if root is None and (online or not verify):
        raise ValueError("Pass an original input directory")
    fields = generate(root, online) if root else {
        k: (folder/k).read_bytes() for k in ("inputs.csv", "regional.csv.gz")}
    detail = dict(plan_sha256=PLAN, gauges_plan_sha256=GAUGES, station_sha256=STATIONS,
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  sha256={k:sha256(v).hexdigest() for k, v in fields.items()})
    fields["regional.json"] = json_bytes(detail)
    for key, body in fields.items():
        path = folder/key
        if verify:
            if path.read_bytes() != body:
                raise ValueError(f"Changed precipitation source {key}")
        else:
            folder.mkdir(exist_ok=True, parents=True)
            path.write_bytes(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=SOURCE)
    args = parser.parse_args()
    run(args.originals, online=args.fetch, verify=args.verify, folder=args.output)
