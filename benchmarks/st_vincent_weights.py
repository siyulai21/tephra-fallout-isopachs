"""Archive the realized St Vincent interpolation neighbourhoods and recheck them.

Distances and control estimates are derived quantities. The observed thicknesses,
locations and train/test IDs always come from the signed study.
"""

import argparse
from hashlib import sha256
import json
from math import exp, fsum, isclose, log
from pathlib import Path

import numpy as np

from benchmarks.st_vincent_geographic_sources import OUT, path, verify
from benchmarks.wrapped_angular import idw_control as idw

ARCHIVE = OUT / "neighbours.jsonl"
EXPECTED = "3bbf5a356a2683f14432153b435502347fd76af3f2455d98d786cca7a4468137"
KEYS = ("effective_k", "arithmetic_cm", "geometric_cm")


def selected(station, training):
    """Ordered distances to every retained ID, with all boundary ties."""
    order = sorted(training, key=lambda s: (s.lon, s.lat))
    points = np.array([(s.lon, s.lat) for s in order])
    distances = idw.distances((station.lon, station.lat), points)
    if (
        len(set(map(tuple, points))) != len(order)
        or len(points) < 15
        or not np.isfinite(distances).all()
        or not distances.min() > 0.0
    ):
        raise ValueError("Expected at least 15 distinct training positions and no leakage")
    cut = sorted(distances)[14] + 1e-6
    return {s.code: float(d) for s, d in zip(order, distances, strict=True) if d <= cut}


def reproduce():
    """Use this only to make a second copy for comparison."""
    rows = []
    for unit, case in verify().items():
        sites, _ = idw.parse_sites(path(unit).read_bytes())
        origin = case["vent_lonlat"]
        projection = idw.make_laea_transform(*origin)[0]
        for slot in case["slots"]:
            if slot["status"] == "absent":
                continue
            training = [sites[i] for i in slot["train"]]
            targets = [sites[r[0]] for r in slot["forecasts"]]
            controls = idw.support_rows(training, targets, origin, projection)
            for station, row in zip(targets, controls, strict=True):
                data = dict(
                    design=slot["design"],
                    fold=slot["fold"],
                    target=station.code,
                    metres=selected(station, training),
                    **{k: row[k] for k in KEYS},
                )
                rows.append(json.dumps(data, separators=(",", ":"), allow_nan=False))
    return ("\n".join(rows) + "\n").encode()


def load():
    raw = ARCHIVE.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Changed reference neighbourhoods")
    rows = [json.loads(s) for s in raw.splitlines()]
    lookup = {(r["design"], r["fold"], r["target"]): r for r in rows}
    if len(rows) != 293 or len(lookup) != len(rows):
        raise ValueError("Incomplete or duplicated target IDs")
    return lookup


def replay(station, training, local, saved):
    """Check distances and neighbours directly, then independently sum the control."""
    actual = selected(station, training)
    metres = saved["metres"]
    if station.code != saved["target"] or list(actual) != list(metres):
        raise ValueError("Changed target or neighbour identities")
    if not all(abs(actual[k] - v) <= 1e-6 for k, v in metres.items()):
        raise ValueError("A neighbour moved by more than a micrometre")
    if local["neighbours"] != len(metres) or local["zero_distance"]:
        raise ValueError("Changed interpolation membership")
    readings = {s.code: s.depth for s in training}
    weights = {k: 1.0 / d**2 for k, d in metres.items()}
    scale = fsum(weights.values())
    direct = dict(
        effective_k=scale**2 / fsum(w * w for w in weights.values()),
        arithmetic_cm=fsum(w * readings[k] for k, w in weights.items()) / scale,
        geometric_cm=exp(fsum(w * log(readings[k]) for k, w in weights.items()) / scale),
    )
    for k in KEYS:
        if not isclose(direct[k], saved[k], rel_tol=1e-13):
            raise ValueError("Failed original weight calculation: " + k)
        if not isclose(local[k], saved[k], rel_tol=1e-10):
            raise ValueError("Different inverse-distance control: " + k)
    return {**local, **{k: saved[k] for k in KEYS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    raw = reproduce()
    with options.output.open("xb") as stream:
        stream.write(raw)
    print(len(raw.splitlines()), sha256(raw).hexdigest())
