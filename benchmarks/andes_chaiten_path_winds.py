"""Read the preregistered hourly winds for the Chumildén transport experiment."""
import argparse
import csv
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks import andes_chaiten_era5 as arc
from benchmarks import andes_chaiten_era5_compare as angles
from benchmarks import andes_chaiten_weather as weather
from benchmarks.european_airfall import json_bytes

SOURCE = arc.SOURCE.parent / "kinematics"
OUT = arc.OUT.parent / "kinematics"
PLAN = "3eeeb4d64bd71cadcf8fa096047c0b9354974a8d93ef7b1cc1633820216563c0"
START = datetime(2008, 5, 27)
END = datetime(2008, 5, 30, 12)
HOURS = np.arange((START-arc.EPOCH)//timedelta(hours=1), (END-arc.EPOCH)//timedelta(hours=1)+1,
                  dtype="<i8")
LEVELS = np.array([900, 850, 800, 750, 700, 650, 600, 550], dtype="<i4")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


class ShortLivedRanges(arc.Storage):
    """Reuse cached archive blocks. New compressed blocks live only for one hourly read."""

    def __init__(self, root, scratch, fetch):
        super().__init__(scratch, fetch)
        self.cached = arc.Storage(root, False)

    def read(self, key, interval=None):
        try:
            raw = self.cached.read(key, interval)
        except FileNotFoundError:
            return super().read(key, interval)
        self.records.append(self.cached.records.pop())
        return raw


def pack(**columns):
    stream = BytesIO()
    np.savez_compressed(stream, **columns)
    return stream.getvalue()


def hour(root, n, indexes, fetch):
    """One data file and a matching provenance receipt make a complete checkpoint."""
    cache = root / "hours-v1"
    npz = cache / f"{n}.npz"
    meta = cache / f"{n}.json"
    receipt = dict(archive=arc.BASE, plan=PLAN, n=n, indexes=indexes.tolist(),
                   reader_sha256=digest(Path(arc.__file__)), extractor_sha256=digest(Path(__file__)))
    if not meta.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as tmp:
            store = ShortLivedRanges(root, Path(tmp), fetch)
            data = {key: arc.extract_grid(store, n, key, indexes) for key in ("u", "v", "z", "sp")}
        block = pack(**data)
        npz.write_bytes(block)
        identity = dict(receipt=receipt, sha256=sha256(block).hexdigest(), objects=store.records)
        checkpoint = meta.with_suffix(".partial")
        checkpoint.write_bytes(json_bytes(identity))
        checkpoint.replace(meta)
    record = json.loads(meta.read_bytes())
    if record["receipt"] != receipt or digest(npz) != record["sha256"]:
        raise ValueError(f"Changed ERA5 checkpoint at {n}")
    with np.load(npz, allow_pickle=False) as bundle:
        return {k: bundle[k] for k in bundle.files}, record["objects"]


def overlap(data):
    """Require all earlier pressure, surface and available height values, including the control."""
    times, old = angles.extracts()
    indexes = [list(LEVELS).index(h) for h in arc.LEVELS]
    count = noons = 0
    for i, n in enumerate(HOURS):
        key = (arc.EPOCH+timedelta(hours=int(n))).isoformat(timespec="minutes")+"Z"
        if key not in times:
            continue
        j = times.index(key)
        for k in ("u", "v", "z"):
            if k == "z":
                if np.isnan(old["z"][j]).all():
                    continue
                noons += 1
            expected = old[k][j].astype("<f4")
            np.testing.assert_array_equal(data[k][i, indexes].reshape(4, 49), expected)
        np.testing.assert_array_equal(data["sp"][i].ravel(), old["surface_pa"][j, 0].astype("<f4"))
        count += 1
    if (count, noons) != (15, 4):
        raise ValueError("Changed overlap with prior measurements")
    return dict(hours=count, height_hours=noons, matched_values=count*(2*4+1)*49+noons*4*49)


def build(root, fetch=False):
    if digest(OUT / "PLAN.md") != PLAN:
        raise ValueError("Design changed")
    header = arc.Storage(root, fetch)
    axis = arc.axes(header)
    levels = np.asarray([list(axis["level"]).index(h) for h in LEVELS], dtype=int)
    columns = {k: [] for k in ("u", "v", "z", "sp")}
    records = list(header.records)
    # Decode the independent 3-D and mask controls before collecting the remaining hours.
    hours = [arc.CONTROL]+[int(k) for k in HOURS if k != arc.CONTROL]
    result = {}
    for n in hours:
        if axis["time"][n-6*70158] != n:
            raise ValueError("Changed hourly axis")
        fields, rows = hour(root, n, levels, fetch)
        result[n] = fields
        records.extend(rows)
        print(arc.EPOCH+timedelta(hours=n), len(records), flush=True)
    for key in columns:
        columns[key] = np.stack([result[int(n)][key] for n in HOURS])
    details = overlap(columns)
    files = {"wind.npz": pack(utc_hours=HOURS, hpa=LEVELS, lon=angles.X, lat=angles.Y, **columns),
             "ranges.csv.gz": weather.csv_data(records, compressed=True)}
    summary = dict(archive=arc.BASE, plan_sha256=PLAN, time_origin=arc.EPOCH.isoformat(),
                   start_utc=START.isoformat(), end_utc=END.isoformat(), hours=len(HOURS),
                   overlap=details, references={"u": arc.FULL, "sp": arc.SURFACE}, requests=len(records),
                   bytes=sum(r["size"] for r in records), sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    return {**files, "wind.json": json_bytes(summary)}


def read(folder=SOURCE):
    summary = json.loads((folder / "wind.json").read_bytes())
    if (digest(OUT / "PLAN.md") != PLAN or summary["plan_sha256"] != PLAN or summary["archive"] != arc.BASE
            or summary["references"] != {"u": arc.FULL, "sp": arc.SURFACE}
            or summary["time_origin"] != arc.EPOCH.isoformat() or summary["hours"] != 85):
        raise ValueError("Changed path design, controls or archive")
    for key in ("wind.npz", "ranges.csv.gz"):
        if digest(folder / key) != summary["sha256"][key]:
            raise ValueError("Changed hourly data or manifest")
    with gzip.open(folder / "ranges.csv.gz", mode="rt", newline="") as stream:
        records = list(csv.DictReader(stream))
    controls = {r["object"]: r["sha256"] for r in records if r["bytes_inclusive"] == "full"}
    if (len(records) != summary["requests"] or sum(int(r["size"]) for r in records) != summary["bytes"]
            or controls.get(f"u_component_of_wind/{arc.CONTROL}.0.0.0") != arc.FULL
            or controls.get(f"surface_pressure/{arc.CONTROL}.0.0") != arc.SURFACE):
        raise ValueError("Incomplete meteorological inventory")
    with np.load(folder / "wind.npz", allow_pickle=False) as raw:
        for k, expected in (("utc_hours", HOURS), ("hpa", LEVELS), ("lat", angles.Y), ("lon", angles.X)):
            np.testing.assert_array_equal(raw[k], expected)
        fields = {k: raw[k] for k in ("u", "v", "z", "sp")}
    for k, values in fields.items():
        shape = (85, 7, 7) if k == "sp" else (85, 8, 7, 7)
        if values.dtype != np.dtype("<f4") or values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Unexpected values of {k}")
    if not np.all(np.diff(fields["z"], axis=1) > 0):
        raise ValueError("Non-monotone pressure heights")
    if overlap(fields) != summary["overlap"]:
        raise ValueError("Changed overlap")
    return fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--retrieve", action="store_true")
    parser.add_argument("--output", type=Path, default=SOURCE)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.cache:
        for key, content in build(args.cache, fetch=args.retrieve).items():
            path = args.output / key
            if args.verify:
                if path.read_bytes() != content:
                    raise ValueError(f"Changed path-wind artifact {key}")
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
    elif args.retrieve or not args.verify:
        parser.error("Supply --cache or --verify")
    read(args.output)
    print((args.output / "wind.json").read_text())
