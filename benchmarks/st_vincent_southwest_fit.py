"""Condition the registered St Vincent southwest masks with the original release engine."""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from benchmarks.st_vincent_geographic_sources import ENGINE, SOURCE_HASH, file_hash, path, verify
from benchmarks.st_vincent_southwest_design import OUT, PLAN, ROSTERS, SUPPORT, index, jobs
from benchmarks.wrapped_angular import idw_control as idw
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, protocol
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks


COMMIT = "5fbc488264876d03c3670bce2b3eefb5ace0f960"
LOCK = {PLAN: "f1a928419db9e4b21fbcf4d5a59e5404530c477c98a0df7e2511d4d32064fae7",
        ROSTERS: "854862069e544ff36ca219197e89abe03e48131be2292ce6551557f9cef331c9",
        SUPPORT: "f9bb84c4447031aba5e41d3af7dd7878a83d02738fd6f88ee1e462f82f9d0699"}
QUANTILES = (.025, .5, .975)
FIELDS = ("sample", "log_score", "cdf", "primary_median_cm", "bed_median_cm",
          "log_bed_025", "log_bed_50", "log_bed_975")
ARCHIVE = OUT / "fits.json"
ARCHIVE_HASH = "03ac362f59bb9f210b52f13aa21958283678f54a885616ee77da5e601e63f618"
TOL = 1e-8


def contexts():
    for path_, expected in LOCK.items():
        if file_hash(path_) != expected:
            raise ValueError(f"Changed registered design at {path_.name}")
    cases = verify()
    return cases, jobs(cases)


def addresses(job):
    lookup = index(job.unit)
    return tuple([lookup[i].row_id for i in group] for group in (job.train, job.test))


@lru_cache(maxsize=2)
def intake(unit, digest):
    data, meta = read_observations(path(unit))
    if meta["input_sha256"] != digest:
        raise ValueError("Original source bytes differ")
    return data, meta


def arrays(job, case):
    data, meta = intake(job.unit, case["input_sha256"])
    if list(meta["vent_lonlat"]) != case["vent_lonlat"]:
        raise ValueError("Original survey differs")
    tr, te = [data.subset(np.isin(data.row_ids, keys)) for keys in addresses(job)]
    # The engine sorts observations by its own canonical coordinates. Preserve that order
    # through the subset, then check archived order separately for full release controls.
    for subset, wanted in zip((tr, te), addresses(job), strict=True):
        if sorted(subset.row_ids) != sorted(wanted):
            raise ValueError("Changed membership of the numeric mask")
    latitude = meta["vent_lonlat"][1]
    mode = effective_mode(tr.xy, latitude)
    return tr, te, latitude, mode


def fit_one(job, case):
    train, test, lat, mode = arrays(job, case)
    with using_numerics(case["backend"]):
        post, posterior, pred, detail = fit(train, lat, target=test, continuation=mode)
        if (post.numerical_backend != case["backend"] or post.regional.continuation.mode != mode or
                detail.get("continuation", "original") != mode or
                not np.array_equal(pred["row_id"], test.row_ids) or
                not np.all(pred["kind"] == "point")):
            raise ValueError("Changed engine, support mode or observations")
        bed = posterior.distribution(test.xy, True, test.log_sd)
        logs = [bed.quantile(p) for p in QUANTILES]
    tags = {record.row_id: n for n, record in index(job.unit).items()}
    values = [[tags[row_id], *(float(pred[k][i]) for k in FIELDS[1:5]), *(float(a[i]) for a in logs)]
              for i, row_id in enumerate(test.row_ids)]
    return dict(job=job.name, engine=ENGINE, backend=case["backend"], protocol=protocol(mode),
                intake=case["input_sha256"], source=SOURCE_HASH, design_commit=COMMIT,
                detail=detail, checks=numerical_checks(detail), predictions=values)


def validate(job, case, result):
    train, test, _, mode = arrays(job, case)
    if (result["job"] != job.name or result["engine"] != ENGINE or
            result["intake"] != case["input_sha256"] or result["source"] != SOURCE_HASH or
            result["design_commit"] != COMMIT or result["protocol"] != protocol(mode) or
            result["backend"] != case["backend"] or result["detail"]["training_rows"] != list(train.row_ids)
            or result["detail"].get("continuation", "original") != mode):
        raise ValueError("Unexpected historical model, mask or source record")
    status, reason, _ = idw.numerical_status(result["detail"], result["checks"])
    if status == "unverified":
        raise ValueError(f"Unverified numerical diagnostics at {job.name}: {reason}")
    archive = None
    if job.replay:
        slot, = (r for r in case["slots"] if f"{r['design']}-{r['fold']}" == job.replay)
        archive = slot["forecasts"]
        if (list(test.row_ids) != [r[0] for r in archive] or list(train.row_ids) != slot["train"] or
                case["protocol"] != result["protocol"] or slot["status"] != status):
            raise ValueError(f"Different registered fold in {job.name}")
    tags = {record.row_id: n for n, record in index(job.unit).items()}
    for i, (row_id, row) in enumerate(zip(test.row_ids, result["predictions"], strict=True)):
        target = tags[row_id]
        sample, log_score, cdf, primary, bed, lo, mid, hi = row
        if (sample != target or not all(map(math.isfinite, row)) or not lo <= mid <= hi or
                not (0 <= cdf <= 1 and min(primary, bed) > 0) or
                not math.isclose(math.log(bed), mid, rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError(f"Malformed observation prediction in {job.name}")
        obs = test.log_value[i]
        if not (math.isclose(obs, lo, abs_tol=TOL) or math.isclose(obs, hi, abs_tol=TOL) or
                (lo <= obs <= hi) == (.025 <= cdf <= .975)):
            raise ValueError(f"Interval and CDF disagree in {job.name}")
        if archive is not None:
            for measured, expected in zip(row[1:5], archive[i][1:], strict=True):
                if not math.isclose(measured, expected, rel_tol=TOL, abs_tol=TOL):
                    raise ValueError(f"Replay changed in {job.name} at sample {sample}")
    return status


def checkpoint(path_, value):
    payload = idw.serialize(value)
    envelope = dict(payload=value, sha256=sha256(payload).hexdigest())
    temporary = path_.with_suffix(".tmp")
    temporary.write_bytes(idw.serialize(envelope))
    temporary.replace(path_)


def read_one(path_):
    envelope = json.loads(path_.read_bytes())
    if sha256(idw.serialize(envelope["payload"])).hexdigest() != envelope["sha256"]:
        raise ValueError(f"Damaged local checkpoint {path_.name}")
    return envelope["payload"]


def execute(folder: Path, pilot=False):
    if engine_sha256() != ENGINE:
        raise ValueError(f"Refits require the exact engine {ENGINE}")
    cases, roster = contexts()
    folder.mkdir(exist_ok=True, parents=True)
    for job in roster[:1] if pilot else roster:
        dest = folder / f"{job.name}.json"
        started = time.process_time()
        if dest.exists():
            verb = "verified"
        else:
            verb = "computed"
            print("fitting", job.name, len(job.train), len(job.test), flush=True)
            snapshot = fit_one(job, cases[job.unit])
            checkpoint(dest, snapshot)
        record = read_one(dest)
        status = validate(job, cases[job.unit], record)
        print(verb, job.name, status, "CPU seconds", round(time.process_time()-started, 3),
              "receipt", file_hash(dest), flush=True)


def bundle(folder):
    cases, roster = contexts()
    if folder is None:
        if file_hash(ARCHIVE) != ARCHIVE_HASH:
            raise ValueError("Unexpected registered fit bytes")
        archived = json.loads(ARCHIVE.read_bytes())
    results = []
    for i, job in enumerate(roster):
        result = (read_one(folder / f"{job.name}.json") if folder is not None
                  else archived["refits"][i])
        validate(job, cases[job.unit], result)
        results.append(result)
    blob = dict(commit=COMMIT, design={k.name: v for k, v in LOCK.items()},
                columns=list(FIELDS), refits=results)
    if folder is None and ARCHIVE.read_bytes() != idw.serialize(blob):
        raise ValueError("Unexpected southwest archive")
    return blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Read prior checkpoints and evaluate missing jobs here")
    parser.add_argument("--pilot", action="store_true", help="Evaluate only the first release control")
    parser.add_argument("--write", action="store_true", help="Assemble all completed records into the archive")
    args = parser.parse_args()
    if args.pilot and args.write or (args.write or args.pilot) and not args.work:
        parser.error("Use --work for a pilot or complete refit. --write requires all 22 jobs.")
    if args.work:
        execute(args.work, args.pilot)
    if not args.pilot:
        blob = idw.serialize(bundle(args.work))
        if args.write:
            if sha256(blob).hexdigest() != ARCHIVE_HASH:
                raise ValueError("Recomputed results differ from the archived fit bytes")
            ARCHIVE.write_bytes(blob)
        elif blob != ARCHIVE.read_bytes():
            raise ValueError("Historical engine replay differs from the assembly")


if __name__ == "__main__":
    main()
