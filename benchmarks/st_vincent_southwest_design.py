"""The 22 fixed masks and geographic support for the southwest St Vincent diagnosis."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import math

from benchmarks.st_vincent_geographic_sources import OUT as BASE, path, verify
from benchmarks.st_vincent_geography import (
    angular_support, encode, identifiers, location, original_geometry, sample_num, scenario_flags,
)
from benchmarks.wrapped_angular import idw_control as idw

OUT = BASE / "southwest"
PLAN = OUT / "DESIGN.md"
ROSTERS = OUT / "rosters.csv"
SUPPORT = OUT / "support.csv"
O, D, P = {10, 62}, {48}, {74, 75}
T = {3, 4, 36, 37, 42, 49, 66, 67, 71, 72, 76, 77}
ADDITIONS = {4, 48, 67, 72, 74, 75, 76, 77}
UNITS = ("U1", "U2")


@dataclass(frozen=True)
class Job:
    unit: str
    key: str
    train: tuple[int, ...]
    test: tuple[int, ...]
    matched: tuple[int, ...]
    replay: str = ""

    @property
    def name(self):
        return f"{self.unit}-{self.key}"


@lru_cache(maxsize=2)
def index(unit):
    # contexts() or tables() checks the source fingerprints before using this lookup.
    sites, skipped = idw.parse_sites(path(unit).read_bytes())
    by_number = {sample_num(s): s for s in sites.values()}
    if skipped or len(by_number) != len(sites):
        raise ValueError("Missing or duplicated Table S1 number")
    return by_number


def roster(case, unit):
    records = index(unit)
    to_sample = {r.row_id: i for i, r in records.items()}
    geo, = [s for s in case["slots"] if s["design"] == "geographic" and s["fold"] == 0]
    quad, = [s for s in case["slots"] if s["design"] == "quadrants" and s["fold"] == 2]
    def map_slot(s):
        return ({to_sample[i] for i in s["train"]}, {to_sample[t[0]] for t in s["forecasts"]})
    g, gt = map_slot(geo)
    q, qt = map_slot(quad)
    # Use actual WGS84 azimuths to check the southwest classification for both units.
    southwest = {i for i, s in records.items()
                 if 180 <= idw.GEOD.inv(*case["vent_lonlat"], *location(s))[0] % 360 < 270}
    if qt != southwest or q != records.keys()-southwest:
        raise ValueError("Unexpected southwest quadrant or training deletion")
    if unit == "U1" and (g-q != D | P or q-g != O or len(g & q) != 42 or gt & qt != T):
        raise ValueError("Unexpected U1 contrast")
    if unit == "U2" and (g-q != ADDITIONS or q-g or len(g & q) != 45 or gt-qt or
                        len(gt & qt) != 17 or records.keys()-g-gt != {71}):
        raise ValueError("Unexpected U2 contrast")
    return g, gt, q, qt


def jobs(cases):
    rosters = {unit: roster(cases[unit], unit) for unit in UNITS}
    by_unit = [index(k) for k in UNITS]
    s1, s2 = by_unit
    if any(location(s1[i]) != location(s2[i]) for i in s1.keys() & s2.keys()):
        raise ValueError("Different positions at a shared sample")
    q1, q2 = [rosters[k][2] for k in UNITS]
    if (q1-q2, q2-q1, len(q1 & q2), (q1 & q2) & O) != ({69}, {23, 70}, 43, O):
        raise ValueError("Different non-southwest overlap")
    controls = (q1 & q2)-O

    def job(unit, key, train, test, matched, replay=""):
        records = index(unit)
        def order(values):
            return tuple(i for i in records if i in values)
        if (train & test or (train | test)-records.keys() or matched-test or
                {location(records[i]) for i in train} & {location(records[i]) for i in test}):
            raise ValueError("Unrecognised, missing or leaked site")
        return Job(unit, key, order(train), order(test), order(matched), replay)

    ans = []
    for unit in UNITS:
        g, gt, q, qt = rosters[unit]
        ans.append(job(unit, "geographic", g, gt, gt & qt, "geographic-0"))
        ans.append(job(unit, "quadrant", q, qt, gt & qt, "quadrants-2"))
    g, _, q, _ = rosters["U1"]
    ans.append(job("U1", "neither", g & q, T, T))
    ans.append(job("U1", "both", g | q, T, T))
    for o, d, p in product((0, 1), repeat=3):
        train = set(controls)
        for enabled, extra in ((o, O), (d, D), (p, P)):
            if enabled:
                train.update(extra)
        for unit in UNITS:
            ans.append(job(unit, f"O{o}D{d}P{p}", train, T, T))
    if len(ans) != len({j.name for j in ans}) or len(ans) != 22:
        raise ValueError("Unexpected number of masks")
    return ans


def geometry(job, vent):
    """Compute WGS84 bearing, distance and training support without any model prediction."""
    stations = index(job.unit)
    # Only the geometry part of the paired control is needed. Feed a constant to
    # its interpolation step so these checks cannot depend on thickness contrasts.
    train, target = [[replace(stations[i], depth=1.) for i in ids] for ids in (job.train, job.test)]
    support = idw.support_rows(train, target, vent, idw.make_laea_transform(*vent)[0])
    def polar(s):
        az, _, d = idw.GEOD.inv(*vent, *location(s))
        return az % 360, d
    bearings, radii = zip(*(polar(s) for s in train), strict=True)
    for s, local in zip(target, support, strict=True):
        i = sample_num(s)
        a, distance = polar(s)
        ds = sorted((idw.GEOD.inv(*location(s), *location(other))[2], sample_num(other))
                    for other in train)
        if not math.isclose(ds[0][0], local["nearest_m"], abs_tol=1e-6) or ds[0][0] <= 0:
            raise ValueError("Invalid geographic separation")
        yield dict(job=job.name, unit=job.unit, sample=i, in_contrast=int(i in job.matched),
                   decision_test=scenario_flags(job.unit, i), lon=s.lon, lat=s.lat,
                   radius_m=distance, bearing_deg=a, nearest_training=ds[0][1], nearest_m=ds[0][0],
                   training_min_m=min(radii), training_max_m=max(radii),
                   within250=sum(d <= 250 for d, _ in ds),
                   hull=local["hull"], radial=local["radial"], **angular_support(a, bearings))


def tables():
    cases = verify()
    rows, support = [], []
    for job in jobs(cases):
        base = index(job.unit)
        rows.append(dict(
            job=job.name, unit=job.unit, replay=job.replay, n_train=len(job.train), n_test=len(job.test),
            n_contrast=len(job.matched), train=identifiers(job.train), test=identifiers(job.test),
            contrast=identifiers(job.matched), excluded=identifiers(base.keys()-set(job.train)-set(job.test)),
            input_sha256=cases[job.unit]["input_sha256"],
        ))
        support.extend(geometry(job, cases[job.unit]["vent_lonlat"]))
    return {ROSTERS: encode(rows), SUPPORT: original_geometry(SUPPORT, encode(support))}


def run(write=False):
    for key, payload in tables().items():
        if write:
            key.write_bytes(payload)
        elif key.read_bytes() != payload:
            raise ValueError(f"Changed southwest study geometry in {key.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild the two mask exports")
    args = parser.parse_args()
    run(args.write)


if __name__ == "__main__":
    main()
