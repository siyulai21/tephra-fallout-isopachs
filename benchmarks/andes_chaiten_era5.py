"""Read small ERA5 pressure-wind subsets from the public hourly WeatherBench2 archive.

Optional, opt-in retrieval. For exact extraction use numcodecs and lz4. Plain
verification needs only the project dependencies and the retained numeric subset.
"""
import argparse
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen

import numpy as np

from benchmarks import andes_chaiten_weather as weather
from benchmarks.andes_chaiten import FOLDER
from benchmarks.european_airfall import json_bytes

SOURCE = FOLDER / "era5"
OUT = weather.OUT.parent / "era5"
PLAN = "06783134b6551138d64ea7305c0799d74a3463d2b8ef6e2d886c25bf643bb7ce"
BASE = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
        "1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr/")
FULL = "f088b82d8e09aa612c2a06f1da2c24c71d89b270ca9d8b00663a06ceec121531"
SURFACE = "d73883f478a9e3122f884c2b428570f293510cc065c5868a4c9db7d18625fc46"
CONTROL = 433092  # 2008-05-28 12 UTC
EPOCH = datetime(1959, 1, 1)
FIELDS = {"u": "u_component_of_wind", "v": "v_component_of_wind", "z": "geopotential"}
LEVELS = (850, 700, 650, 600)
LAT = np.arange(528, 535)  # 42–43.5°S
LON = np.arange(1146, 1153)  # 73.5–72°W
BLOCK = 524288
SHAPE = (37, 721, 1440)
SIZE = int(np.prod(SHAPE))*4


def schedule():
    """34 days at noon UTC. Add 06, 18 and next-day 00 UTC on 11 Chilean days."""
    slots = {}
    for i in range(34):
        day = datetime(2008, 5, 2)+timedelta(days=i)
        focus = day == datetime(2008, 5, 15) or day >= datetime(2008, 5, 26)
        for hour in ([6, 12, 18, 24] if focus else [12]):
            t = day+timedelta(hours=hour)
            n = (t-EPOCH)//timedelta(hours=1)
            slots[n] = ("u", "v", "z") if focus and hour == 12 else ("u", "v")
    return slots


class Storage:
    """One bounded HTTP read at a time. Cache complete responses and check range headers."""

    def __init__(self, root, download=False):
        self.root, self.download = root, download
        self.records = []

    def read(self, key, interval=None):
        part = "full" if interval is None else f"{interval[0]}-{interval[1]-1}"
        path = self.root / (key.replace("/", "__")+"."+part)
        limit = 131072 if interval is None else interval[1]-interval[0]
        if interval is None and key == FIELDS["u"]+f"/{CONTROL}.0.0.0":
            limit = 117318020
        if interval is None and key == f"surface_pressure/{CONTROL}.0.0":
            limit = 4*721*1440+16
        if self.download and not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            headers = {"Range": "bytes="+part} if interval else {}
            with urlopen(Request(BASE+key, headers=headers), timeout=180) as stream:
                if interval:
                    response = stream.headers.get("Content-Range", "")
                    if stream.status != 206 or not response.startswith("bytes "+part+"/"):
                        raise ValueError("Range retrieval failed")
                elif stream.status != 200:
                    raise ValueError("Expected complete object")
                raw = stream.read(limit+1)
            if len(raw) > limit or (interval and len(raw) != limit) or not raw:
                raise ValueError(f"Incomplete or oversized response for {path.name}")
            tmp = path.with_suffix(path.suffix+".partial")
            tmp.write_bytes(raw)
            tmp.replace(path)
        raw = path.read_bytes()
        if len(raw) > limit or (interval and len(raw) != limit) or not raw:
            raise ValueError(f"Wrong stored range length in {path.name}")
        self.records.append(dict(object=key, bytes_inclusive=part, size=len(raw), sha256=sha256(raw).hexdigest()))
        return raw


def axes(store):
    from numcodecs.blosc import decompress
    result = {}
    for dim, shape, length, chunk, kind in [
            ("level", 37, 37, 0, "<i8"), ("latitude", 721, 721, 0, "<f4"),
            ("longitude", 1440, 1440, 0, "<f4"), ("time", 561264, 70158, 6, "<i8")]:
        attrs = json.loads(store.read(dim+"/.zattrs"))
        meta = json.loads(store.read(dim+"/.zarray"))
        if (attrs["_ARRAY_DIMENSIONS"] != [dim] or meta["shape"] != [shape]
                or meta["chunks"] != [length] or meta["dtype"] != kind):
            raise ValueError("Changed ERA5 coordinate storage")
        if dim == "time" and (attrs["units"] != "hours since 1959-01-01 00:00:00"
                              or attrs["calendar"] != "proleptic_gregorian"):
            raise ValueError("Unexpected ERA5 time reference")
        result[dim] = np.frombuffer(decompress(store.read(dim+"/"+str(chunk))), dtype=kind)
    np.testing.assert_array_equal(result["time"], np.arange(6*70158, 7*70158))
    np.testing.assert_array_equal(result["latitude"], 90-.25*np.arange(721))
    np.testing.assert_array_equal(result["longitude"], .25*np.arange(1440))
    if not (np.diff(result["level"]) > 0).all() or not set(LEVELS) <= set(result["level"]):
        raise ValueError("Unexpected ERA5 pressure axis")
    for var, name in FIELDS.items():
        attrs = json.loads(store.read(name+"/.zattrs"))
        meta = json.loads(store.read(name+"/.zarray"))
        comp = meta["compressor"]
        if (attrs["_ARRAY_DIMENSIONS"] != ["time", "level", "latitude", "longitude"]
                or attrs["units"] != ("m**2 s**-2" if var == "z" else "m s**-1")
                or attrs["short_name"] != var or meta["dtype"] != "<f4"
                or meta["chunks"] != [1, *SHAPE] or meta["shape"] != [561264, *SHAPE]
                or meta["order"] != "C" or meta["filters"] is not None or meta["zarr_format"] != 2
                or [comp["id"], comp["cname"], comp["shuffle"]] != ["blosc", "lz4", 1]):
            raise ValueError("Different hourly ERA5 array or codec")
    attrs = json.loads(store.read("surface_pressure/.zattrs"))
    meta = json.loads(store.read("surface_pressure/.zarray"))
    comp = meta["compressor"]
    if (attrs["_ARRAY_DIMENSIONS"] != ["time", "latitude", "longitude"]
            or attrs["units"] != "Pa" or attrs["short_name"] != "sp" or meta["dtype"] != "<f4"
            or meta["chunks"] != [1, *SHAPE[1:]] or meta["shape"] != [561264, *SHAPE[1:]]
            or meta["order"] != "C" or meta["filters"] is not None or meta["zarr_format"] != 2
            or [comp["id"], comp["cname"], comp["shuffle"]] != ["blosc", "lz4", 1]):
        raise ValueError("Different ERA5 surface array")
    return result


def block_spans(header, uncompressed=SIZE):
    """Byte slices of C-Blosc v1 blocks. Offsets may be in storage order."""
    ver, codec, flags, size, total, block, compressed = struct.unpack_from("<4B3I", header)
    if (ver, codec, flags, size, total, block) != (2, 1, 33, 4, uncompressed, BLOCK):
        raise ValueError("Unsupported ERA5 packing")
    count = (total+block-1)//block
    starts = struct.unpack_from(f"<{count}I", header, 16)
    ordered = sorted(starts)
    if (len(set(starts)) != count or ordered[0] != 16+count*4
            or ordered[-1] >= compressed or compressed > total+16):
        raise ValueError("Invalid compressed block offsets")
    end = dict(zip(ordered, ordered[1:]+[compressed], strict=True))
    return [(i, end[i]) for i in starts]


def decode(block):
    """Full blocks only, four shuffled byte lanes in the LZ4 stream."""
    from lz4.block import decompress
    size = BLOCK//4
    offset, plain = 0, bytearray(BLOCK)
    for i in range(4):
        length, = struct.unpack_from("<I", block, offset)
        offset += 4
        if not 0 < length <= size or offset+length > len(block):
            raise ValueError("Invalid compressed split length")
        src = block[offset:offset+length]
        lane = src if length == size else decompress(src, uncompressed_size=size)
        if len(lane) != size:
            raise ValueError("Invalid decompressed split length")
        plain[i::4] = lane
        offset += length
    if offset != len(block):
        raise ValueError("Unconsumed compressed bytes")
    return np.frombuffer(plain, dtype="<f4")


def extract_grid(store, n, var, indexes):
    """Read only blocks intersecting the requested pressure levels, latitudes and longitudes."""
    if var == "sp":
        shape = SHAPE[1:]
        key = f"surface_pressure/{n}.0.0"
        select = np.ix_(LAT, LON)
    else:
        shape = SHAPE
        key = FIELDS[var]+f"/{n}.0.0.0"
        select = np.ix_(indexes, LAT, LON)
    spans = block_spans(store.read(key, (0, 4096)), 4*int(np.prod(shape)))
    positions = np.ravel_multi_index(select, shape)
    index, offset = np.divmod(positions, BLOCK//4)
    result = np.empty_like(positions, dtype="<f4")
    for i in np.unique(index):
        left, right = spans[i]
        if right-left > BLOCK+16 or i == len(spans)-1:
            raise ValueError("Unexpected block size or partial final block")
        values = decode(store.read(key, (left, right)))
        result[index == i] = values[offset[index == i]]
    if not np.isfinite(result).all():
        raise ValueError("Missing ERA5 data")
    if var in ("u", "sp") and n == CONTROL:
        # The independent full-object decoder does not use any range offsets,
        # byte shuffle, split handling or array flattening from our reader.
        from numcodecs.blosc import decompress
        chunk = store.read(key)
        if sha256(chunk).hexdigest() != (FULL if var == "u" else SURFACE):
            raise ValueError("Control object changed")
        original = np.frombuffer(decompress(chunk), dtype="<f4").reshape(shape)
        expected = (original[528:535, 1146:1153] if var == "sp" else
                    np.stack([original[level, 528:535, 1146:1153] for level in indexes]))
        if result.tobytes() != expected.tobytes():
            raise ValueError("ERA5 independent full-object decode failed")
    return result


def extract(store):
    axes_read = axes(store)
    levels = np.array([list(axes_read["level"]).index(k) for k in LEVELS], int)
    columns = {}
    # Validate the control before collecting the rest of the series.
    control = extract_grid(store, CONTROL, "u", levels)
    ground = extract_grid(store, CONTROL, "sp", None)
    for n, fields in schedule().items():
        utc = EPOCH+timedelta(hours=n)
        if n != axes_read["time"][n-6*70158]:
            raise ValueError("Wrong hour in the retained array")
        values = {k: (control if n == CONTROL and k == "u" else extract_grid(store, n, k, levels))
                  for k in fields}
        values["sp"] = ground if n == CONTROL else extract_grid(store, n, "sp", None)
        columns[utc.isoformat(timespec="minutes")+"Z"] = values
        print(utc, *fields, "sp", len(store.records), flush=True)
    return columns


def rows(data):
    for utc, block in data.items():
        for k, level in enumerate(LEVELS):
            for i, a in enumerate(LAT):
                for j, b in enumerate(LON):
                    yield dict(utc=utc, hpa=level, lat=90.-.25*a, lon=.25*b-360.,
                               **{v: str(block[v][k, i, j]) if v in block else "" for v in FIELDS},
                               surface_pa=str(block["sp"][i, j]))


def build(root, download=False):
    if sha256((OUT / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed exploratory design")
    store = Storage(root, download)
    data = extract(store)
    files = {"era5.csv.gz": weather.csv_data(rows(data), compressed=True),
             "retrieval.csv": weather.csv_data(store.records)}
    evidence = dict(root=BASE, plan_sha256=PLAN, times=len(data), levels_hpa=list(LEVELS),
                    latitude_degrees=[-42., -43.5], longitude_degrees=[-73.5, -72.],
                    requests=len(store.records), bytes=sum(x["size"] for x in store.records),
                    independent_comparison=dict(utc="2008-05-28T12:00Z", variable="u", checked=196,
                                                reference_sha256=FULL, byte_identical=True),
                    independent_mask=dict(utc="2008-05-28T12:00Z", variable="sp", checked=49,
                                          reference_sha256=SURFACE, byte_identical=True),
                    sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    return {**files, "archive.json": json_bytes(evidence)}


def verify(root=SOURCE):
    evidence = json.loads((root / "archive.json").read_bytes())
    if (evidence["root"] != BASE or evidence["plan_sha256"] != PLAN
            or sha256((OUT / "PLAN.md").read_bytes()).hexdigest() != PLAN
            or evidence["levels_hpa"] != list(LEVELS) or evidence["times"] != len(schedule())
            or evidence["independent_mask"]["reference_sha256"] != SURFACE
            or evidence["independent_comparison"]["reference_sha256"] != FULL):
        raise ValueError("Changed fine-grid experiment")
    for name in ("retrieval.csv", "era5.csv.gz"):
        if sha256((root / name).read_bytes()).hexdigest() != evidence["sha256"][name]:
            raise ValueError(f"Changed ERA5 artifact {name}")
    with (root / "retrieval.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    controls = {f"{FIELDS['u']}/{CONTROL}.0.0.0": FULL, f"surface_pressure/{CONTROL}.0.0": SURFACE}
    complete = {r["object"]: r["sha256"] for r in records if r["bytes_inclusive"] == "full"}
    if (len(records) != evidence["requests"] or sum(int(r["size"]) for r in records) != evidence["bytes"]
            or any(complete.get(k) != v for k, v in controls.items())
            or not evidence["independent_comparison"]["byte_identical"]
            or not evidence["independent_mask"]["byte_identical"]):
        raise ValueError("Incomplete control objects or inventory")
    for record in records:
        if record["bytes_inclusive"] != "full":
            a, b = map(int, record["bytes_inclusive"].split("-"))
            if not 0 <= a <= b or b-a+1 != int(record["size"]):
                raise ValueError("Incorrect byte count in ERA5 inventory")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Directory for public Zarr objects and byte ranges")
    parser.add_argument("--output", type=Path, default=SOURCE)
    parser.add_argument("--retrieve", action="store_true", help="Fetch missing public data into the cache")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.cache and (args.retrieve or not args.verify):
        parser.error("Specify --cache for a fresh extraction, or --verify for an offline inventory check")
    if args.cache:
        for name, payload in build(args.cache, args.retrieve).items():
            target = args.output / name
            if args.verify:
                if target.read_bytes() != payload:
                    raise ValueError(f"Re-extraction differs for {target.name}")
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
    print(json.dumps(verify(args.output), indent=2))
