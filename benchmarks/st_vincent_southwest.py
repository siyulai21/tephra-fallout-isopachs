"""Evaluate every registered southwest mask, paired addition and cross-unit comparison."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import product
import math
from statistics import fmean

from benchmarks.st_vincent_geography import encode
from benchmarks.st_vincent_southwest_design import OUT, SUPPORT, index, run as verify_rosters
from benchmarks.st_vincent_southwest_fit import (
    ARCHIVE, COMMIT, bundle, contexts, file_hash, idw, validate,
)


SCORES = (
    "bed_log_abs", "bed_log_bias", "primary_log_abs", "primary_log_bias",
    "negative_log_score", "covered95", "width95", "score95",
)
GEOMETRY = ("nearest_m", "nearest_deg", "within15", "within45", "within250")


def interval(obs, lo, hi):
    if not lo <= hi:
        raise ValueError("Regressed endpoints")
    width = hi-lo
    return width, width+40*max(lo-obs, obs-hi, 0.)


def evaluate(job, result, support, status):
    sites = index(job.unit)
    out = []
    for i, log_score, cdf, primary, bed, lo, mid, hi in result["predictions"]:
        covariates = support[job.name, i]
        measured = sites[i].depth
        obs = math.log(measured)
        width, score = interval(obs, lo, hi)
        primary_error = math.log(primary)-obs
        out.append(dict(
            job=job.name, unit=job.unit, replay=job.replay, sample=i, status=status,
            in_contrast=int(i in job.matched), decision_test=covariates["decision_test"],
            **{k: float(covariates[k]) for k in GEOMETRY},
            observed_cm=measured, lower_cm=math.exp(lo), upper_cm=math.exp(hi),
            bed_cm=bed, primary_cm=primary, cdf=cdf, bed_log_abs=abs(mid-obs),
            bed_log_bias=mid-obs, primary_log_abs=abs(primary_error), primary_log_bias=primary_error,
            negative_log_score=-log_score, covered95=int(.025 <= cdf <= .975),
            width95=width, score95=score,
        ))
    return out


def states(rows, checks):
    grouped = defaultdict(list)
    for r in rows:
        if r["in_contrast"]:
            grouped[r["job"], "matched"].append(r)
        if r["replay"]:
            grouped[r["job"], "full"].append(r)
    for (job, group), records in grouped.items():
        yield dict(job=job, targets=group, n=len(records),
                   **checks[job], **{k: fmean(r[k] for r in records) for k in SCORES+GEOMETRY})


def add_tests():
    """Label before looking at any scores. The after-minus-before convention applies throughout."""
    for before, after in (("neither", "geographic"), ("quadrant", "both")):
        yield "U1-original", "SW3", "U1-"+before, "U1-"+after
    for before, after in (("neither", "quadrant"), ("geographic", "both")):
        yield "U1-original", "O", "U1-"+before, "U1-"+after
    yield "U2-original", "SW8", "U2-quadrant", "U2-geographic"
    for o, d, p in product((0, 1), repeat=3):
        label = f"O{o}D{d}P{p}"
        for unit in ("U1", "U2"):
            for component in "ODP":
                flag = component+"0"
                if flag in label:
                    new = label.replace(flag, component+"1")
                    yield unit+"-matched", component, unit+"-"+label, unit+"-"+new
        yield "same-mask", "U2-U1", "U1-"+label, "U2-"+label


def changes(rows):
    selected = defaultdict(dict)
    for r in rows:
        if not r["in_contrast"]:
            continue
        group = selected[r["job"]]
        if r["sample"] in group:
            raise ValueError("Repeated sample in a paired contrast")
        group[r["sample"]] = r
    for study, added, start, end in add_tests():
        a, b = selected[start], selected[end]
        if not a or a.keys() != b.keys():
            raise ValueError("Mismatched target sets")
        for i in sorted(a):
            if added != "U2-U1" and a[i]["observed_cm"] != b[i]["observed_cm"]:
                raise ValueError("Different observation within a location and unit")
            if added == "U2-U1" and any(a[i][k] != b[i][k] for k in GEOMETRY):
                raise ValueError("Different geometry in a common training mask")
            yield dict(study=study, addition=added, before=start, after=end, sample=i,
                       both_passed=a[i]["status"] == b[i]["status"] == "passed",
                       **{k: b[i][k]-a[i][k] for k in SCORES+GEOMETRY})


def effects(records):
    specific, pooled = defaultdict(list), defaultdict(list)
    for r in records:
        k = (r["study"], r["addition"])
        specific[k+(r["before"], r["after"])].append(r)
        pooled[k+("", "")].append(r)
    for block in (specific, pooled):
        for (study, add, start, end), rows in block.items():
            settings = {(r["before"], r["after"]) for r in rows}
            n = len({r["sample"] for r in rows})
            if len(rows) != n*len(settings):
                raise ValueError("Unequal target counts across settings")
            yield dict(study=study, addition=add, before=start, after=end, sites=n,
                       settings=len(settings), all_passed=all(r["both_passed"] for r in rows),
                       **{k: fmean(r[k] for r in rows) for k in SCORES+GEOMETRY})


def build():
    verify_rosters()
    cases, roster = contexts()
    evidence = bundle(None)
    with SUPPORT.open(encoding="utf-8") as f:
        geography = {(r["job"], int(r["sample"])): r for r in csv.DictReader(f)}
    rows, checks = [], {}
    for job, rec in zip(roster, evidence["refits"], strict=True):
        status = validate(job, cases[job.unit], rec)
        checks[job.name] = dict(n_train=len(job.train), status=status,
                                protocol=rec["protocol"], **rec["checks"])
        rows.extend(evaluate(job, rec, geography, status))
    if len(rows) != len(geography):
        raise ValueError("Incomplete station coverage")
    deltas = list(changes(rows))
    raw = {"predictions.csv": encode(rows), "states.csv": encode(list(states(rows, checks))),
           "paired.csv": encode(deltas), "effects.csv": encode(list(effects(deltas)))}
    report = dict(
        commit=COMMIT, fits_sha256=file_hash(ARCHIVE),
        rows={k: v.count(b"\n")-1 for k, v in raw.items()},
        result_sha256={k: idw.digest(v) for k, v in raw.items()},
    )
    return {**raw, "checks.json": idw.serialize(report)}


def run(write=False):
    for name, data in build().items():
        if write:
            (OUT / name).write_bytes(data)
        elif (OUT / name).read_bytes() != data:
            raise ValueError(f"Changed southwest comparison in {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
