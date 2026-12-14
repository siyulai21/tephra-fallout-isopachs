"""Declare paired geographic and source holdouts for the 1707 opening-pumice audit."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import COLUMNS, ROOT, csv_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_hoei_candidate import RELEASE, by, ll, mark, station, table
from benchmarks.pacific_hoei_miyaji import BASE, require
from benchmarks.pacific_hoei_registration import apply, controls, grid, ll as lonlat, pairs, solve
from benchmarks.pacific_hoei_variants import (
    BROAD, OUT, digest, inputs, render, specifications,
)

RELEASED = BASE/"opening-study/released-folds.json"
RELEASE_SHA = "5564899a54195674afb7a57ecf79d713678579e0316d98de7a187ba3c25cefda"
PANELS = ("release", "release-at-opening", "revised-kml", "core", "candidate",
          "core-without-map", "core-without-gsj")
CHANGED = {station(n) for n in (28, 40, 60, 61, 62, 72)}
CLOSE_M = 350
LOCAL_M = 1500
REGIONAL_M = 6000
RAW_GUARD_M = 750


def point(row):
    return (float(row["Lon"]), float(row["Lat"])) if "Lon" in row else ll(row)


def decoded(payload):
    return by(list(csv.DictReader(StringIO(payload.decode("utf-8-sig")))), "EvidenceID")


@lru_cache(maxsize=65536)
def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def keys(ids):
    return " ".join(sorted(ids))


def exposure_groups(coordinates):
    """Connected components of the release, using positions alone."""
    links = {k: {j for j, v in coordinates.items() if distance(v, location) <= CLOSE_M}
             for k, location in coordinates.items()}
    groups = {}
    for k in sorted(links):
        if k in groups:
            continue
        members, remaining = set(), {k}
        while remaining:
            v = remaining.pop()
            members.add(v)
            remaining.update(links[v]-members)
        groups.update({j: min(members) for j in members})
    return groups


class Survey:
    def __init__(self, ledger, plans, blobs):
        require(digest(RELEASED) == RELEASE_SHA, "Review reference survey")
        source = json.loads(RELEASED.read_bytes())
        require(source["input_sha256"] == digest(RELEASE), "Changed reference input")
        self.regions = source["outer_geographic"]
        self.ledger, self.plans = ledger, plans
        self.surveys = {name: decoded(blobs[name]) for name in (*PANELS, "split-only")}
        self.ref = self.surveys["release"]
        self.main = self.surveys["candidate"]
        self.match = set(self.ref)-CHANGED
        self.fields = {k for k in self.main if k.startswith("GS732")}
        self.split = set(self.surveys["split-only"]) & self.match
        self.opening = tuple(self.plans["candidate"]["vent_lonlat"])
        self.coord = {k: point(r) for k, r in self.ref.items()}
        self.groups = exposure_groups(self.coord)
        self.marks = {r["mark"]: r for r in table("miyaji-review/marks") if r["mark"].startswith("B")}
        self.p = {k: grid(ll(r)) for k, r in self.marks.items()}
        self.kml = {station(r["loc_id"]): r for r in read_csv(ROOT/"data/audits/fuji-1707/layer-table.csv")}
        self.q = {i: grid(ll(r)) for i, r in self.kml.items()}
        self.raw = {k: ll(r) for k, r in self.marks.items()}
        require(len(self.match) == 63 and len(self.fields) == 8 and len(self.split) == 33, "Comparison sets")
        require(Counter(k for f in self.regions for k in f["test"]) == Counter(self.ref.keys()),
                "Each release position belongs to one geographic holdout")
        for f in self.regions:
            require(Counter(f["train"]+f["test"]+f["excluded"]) == Counter(self.ref.keys()),
                    "Reference split membership")
        for k in self.match:
            for survey in self.surveys.values():
                if k in survey:
                    require(point(survey[k]) == self.coord[k] and
                            survey[k]["Thickness"] == self.ref[k]["Thickness"],
                            f"Not an unchanged target {k}")

    def folds(self):
        for f in self.regions:
            yield f["design"], set(f["test"]) & self.match, set(f["train"]), set(f["test"])
        # The survey-out block leaves all eight GSJ locations out together.
        yield "gsj", self.fields, set(self.ref), self.fields
        # A distance stress test keeps the same two unaltered distal targets.
        far = {k for k, r in self.ref.items() if distance(self.opening, point(r)) >= 50000}
        require(far == {station(k) for k in (70, 72, 76)}, "Check distal release set")
        yield "distal", far & self.match, set(self.ref)-far, far

    def original_pool(self, allowed, withheld, where, panel):
        blocked = {self.groups[k] for k in withheld if k in self.groups}
        keep = set()
        for k in sorted(allowed & set(self.surveys[panel])):
            if self.groups[k] in blocked or k in withheld:
                continue
            threshold = LOCAL_M if k in CHANGED or self.fields & withheld else CLOSE_M
            if min(distance(q, t) for q in [self.coord[k], ll(self.ledger[k])] for t in where) > threshold:
                keep.add(k)
        return keep

    def allowed_addition(self, k, points, pool, where, design):
        """Use the original location, then the training-only registration."""
        if design == "gsj" and k in self.fields:
            return False
        threshold = REGIONAL_M if k.startswith("MY84-R") else LOCAL_M
        if any(distance(q, t) <= threshold for q in points for t in where):
            return False
        if design == "distal" and any(distance(self.opening, q) >= 50000 for q in points):
            return False
        comparison = self.ledger[k]["compare"]
        if comparison in self.ref and comparison not in pool:
            return False
        if design.startswith("geographic"):
            for p in points:
                nearest = min(self.coord, key=lambda s: (distance(p, self.coord[s]), s))
                if nearest not in pool:
                    return False
        return True

    def registered(self, pool, where, design):
        # Never form numerical matches with held or buffered KML values.
        # Restrict the map marks before constructing one-to-one ties.
        permitted = {}
        for label, src in self.marks.items():
            k = mark(label)
            # A fixed extra margin exceeds all nominal B-mark corrections (<500 m).
            # Never pass the full-survey fitted positions to this decision.
            if (min(distance(self.raw[label], q) for q in where) > LOCAL_M+RAW_GUARD_M and
                    self.allowed_addition(k, [self.raw[label]], pool, where, design)):
                permitted[label] = src
        layers = {k: self.kml[k] for k in self.kml if k in pool}
        ties = controls(pairs(permitted, layers))
        coords, failed = {}, set()
        for m in permitted:
            if mark(m) not in self.main:
                continue
            # A mark in the training set never fixes its own position.
            training = {k: v for k, v in ties.items() if k != m}
            if len(training) < 3 or np.linalg.matrix_rank(
                    [[1., *self.p[k]] for k in training]) < 3:
                failed.add(mark(m))
                continue
            xy = apply(solve(self.p, self.q, training), self.p[m])
            new = tuple(round(float(v), 7) for v in lonlat(xy))
            if self.allowed_addition(mark(m), [new], pool, where, design):
                coords[mark(m)] = new
        return coords, ties, failed

    def prepare(self, design, target, allowed, withheld, panel):
        survey = self.surveys[panel]
        where = [self.coord[k] if k in self.ref else ll(self.ledger[k]) for k in sorted(withheld)]
        # Position change at 72 cannot move the exclusion window away from the old locality.
        if station(72) in withheld:
            where.append(ll(self.ledger[station(72)]))
        pool = self.original_pool(allowed, withheld, where, panel)
        map_training = any(k.startswith("MY84-B") for k in survey)
        coords, ties, failed = self.registered(pool, where, design) if map_training else ({}, {}, set())
        selected = {}
        for k, r in survey.items():
            if k in self.ref:
                if k in pool:
                    selected[k] = r.copy()
            elif k.startswith("MY84-B"):
                if k in coords:
                    selected[k] = dict(r, Lon=coords[k][0], Lat=coords[k][1])
            elif self.allowed_addition(k, [point(r)], pool, where, design):
                selected[k] = r.copy()
        vent = self.plans[panel]["vent_lonlat"]
        test = {}
        for key in sorted(target):
            r = self.main[key].copy()
            r["Vent Lon"], r["Vent Lat"] = [f"{v:.9f}" for v in vent]
            test[key] = r
        require(not set(selected) & withheld and not target & set(ties.values()), "Training leakage")
        require(all(not k.startswith("GS732") for k in selected) or design != "gsj", "Held survey")
        require(all(distance(self.opening, point(r)) < 50000 for r in selected.values())
                or design != "distal", "Distal leakage")
        xy = np.array([point(r) for r in selected.values()])
        require(len(np.unique(xy, axis=0)) == len(selected) and len(selected) >= 6
                and np.linalg.matrix_rank(xy-xy.mean(0)) == 2, f"Insufficient support {design}, {panel}")
        fingerprint = csv_bytes(COLUMNS, list(selected.values()))
        test_blob = csv_bytes(COLUMNS, list(test.values()))
        nearest = {k: min(distance(point(r), point(v)) for v in selected.values()) for k, r in test.items()}
        require(min(nearest.values()) > CLOSE_M, "Exposure overlap")
        targets = [dict(design=design, panel=panel, target=k, group=self.groups.get(k, k),
                        direct_split=k in self.split, broad=k in BROAD,
                        nearest_train_m=round(nearest[k], 2)) for k in test]
        audit = dict(design=design, panel=panel, n_train=len(selected), n_test=len(test),
                     closest_m=round(min(nearest.values()), 2), training_sha256=sha256(fingerprint).hexdigest(),
                     test_sha256=sha256(test_blob).hexdigest(), training=keys(selected), test=keys(test),
                     excluded=keys(set(survey)-set(selected)-target), failed_registration=keys(failed),
                     registration_ties=" ".join(f"{k}={v}" for k, v in sorted(ties.items())),
                     additions=keys(set(selected)-set(self.ref)))
        return audit, targets, fingerprint, test_blob


def build():
    ledger, symbols = inputs()
    plans = specifications(ledger, symbols)
    study = Survey(ledger, plans, render(plans, ledger, symbols))
    files, splits, held = {}, [], []
    for name, test, allowed, withheld in study.folds():
        for panel in PANELS:
            if name == "gsj" and panel in ("core-without-map", "core-without-gsj"):
                continue
            rec, tags, train_blob, test_blob = study.prepare(name, test, allowed, withheld, panel)
            splits.append(rec)
            held.extend(tags)
            files[(name, panel)] = train_blob, test_blob
    metadata = {OUT/"folds.csv": csv_bytes(list(splits[0]), splits),
                OUT/"targets.csv": csv_bytes(list(held[0]), held)}
    return metadata, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    metadata, blobs = build()
    for path, data in metadata.items():
        if args.verify:
            require(data == path.read_bytes(), f"Review {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if args.work:
        args.work.mkdir(exist_ok=True, parents=True)
        for (design, panel), (train, test) in blobs.items():
            (args.work/f"{design}-{panel}-train.csv").write_bytes(train)
            (args.work/f"{design}-{panel}-test.csv").write_bytes(test)
    print(f"{len(blobs)} paired training/test inputs. No models fitted.")


if __name__ == "__main__":
    main()
