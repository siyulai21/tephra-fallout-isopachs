"""Compute one or many reporting blocks, or audit the complete public archive.

Compute always in a separate scratch directory. Each immutable unit records
the complete input identity, checks and survey decisions. A different
implementation or environment starts a separate series.
"""

import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from .volume_diffuse_calc import HERE as PARENT, SOURCE, check, inputs
from .volume_diffuse_study import atomic_new, canonical, identity as previous
from .volume_reporting import (
    BATCH,
    BATCHES,
    ERROR,
    KEYS,
    MASKS,
    MODELS,
    REPORTS,
    SEEDS,
    choices,
    draws,
    geometry,
    lattice_bound,
    surveys,
)
from .volume_reporting_proof import collapse, restore, tables

HERE = PARENT / "reporting"
PLAN = "dfe7597dce214fb0e8b87bdebf218b77ef0b49ff3852e13b3ca21b3db9871f67"
EARLIER = "b5d9513c614d914c40bfb8b2b30b4154c65b95be177605b5872441f84209702e"
BLOCKS = tuple(product(SEEDS, range(BATCHES)))
CONTROL_KEYS = ("analytic", "direct", "log_tail", "mesh")


def digest(data):
    return sha256(data).hexdigest()


def array_digest(x):
    return digest(np.asarray(x, dtype="<f8").tobytes(order="C"))


def design():
    inputs()
    check(digest((HERE / "PLAN.md").read_bytes()) == PLAN, "Modified plan")
    old = (PARENT / "receipt.json").read_bytes()
    check(digest(old) == EARLIER, "Changed baseline")
    receipt = json.loads(old)
    check(receipt["identity"] == previous(), "Different analytical inputs")
    for name in ("risks.csv", "profiles.csv"):
        check(digest((PARENT / name).read_bytes()) == receipt["sha256"][name], "Different " + name)
    return dict(
        protocol="b7f1e34a98e1b7cadbc2c8b1df701743acbde51b",
        plan=PLAN,
        analytical_receipt=EARLIER,
        scripts={
            p.name: digest(p.read_bytes())
            for p in [SOURCE / f"volume_reporting{suffix}.py" for suffix in ("", "_proof", "_study")]
        },
        conditions=[list(k) for k in KEYS],
        fields={str(s): array_digest(geometry(s)) for s in SEEDS},
    )


def software():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def baseline(table):
    with (PARENT / f"{table}.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (
                row["scale_km"] == "2500"
                and row["mask"] in MASKS
                and row["model"] in MODELS
                and row["prior"] in ("none", "reference")
            ):
                yield row


def old_risks():
    probs = {
        (int(r["layout"]), t, (r["mask"], "exact", r["model"])): float(r[f"error_{t}"])
        for r in baseline("risks")
        for t in (0, 1)
    }
    check(len(probs) == 36, "Incomplete analytical risks")
    return probs


def check_profiles():
    wanted = {
        (int(r["layout"]), int(r["truth"]), (r["mask"], r["report"], r["model"])): float(r["log_odds"])
        for r in baseline("profiles")
    }
    check(len(wanted) == 108, "Wrong profile count")
    worst = 0.0
    for s, t in product(SEEDS, (0, 1)):
        results, _, _ = surveys(geometry(s), np.zeros((1, 96)), t, choices())
        for key, value in results.items():
            worst = max(worst, abs(float(value[0]) - wanted.pop((s, t, key))))
    check(worst <= ERROR and not wanted, "Profile replay failed")
    return worst


def new_unit(layout, batch, identity):
    fields = geometry(layout)
    e = draws(layout, batch)
    records = []
    for truth in (0, 1):
        scores, reports, controls = surveys(fields, e, truth, choices(), crosscheck=batch == 0)
        records.append(
            dict(
                truth=truth,
                decisions=collapse(scores, truth),
                reports={"/".join(k): v for k, v in reports.items()},
                checks=controls,
            )
        )
    return dict(layout=layout, batch=batch, identity=identity, noise=array_digest(e), truths=records)


def validate(data, layout, batch, identity, repeat_draws=False):
    check(
        (data["layout"], data["batch"], data["identity"]) == (layout, batch, identity),
        "Unit identity mismatch",
    )
    check(len(bytes.fromhex(data["noise"])) == 32, "Missing noise hash")
    if repeat_draws:
        check(array_digest(draws(layout, batch)) == data["noise"], "Different noise block")
    check([r["truth"] for r in data["truths"]] == [0, 1], "Invalid truth roster")
    for truth, record in enumerate(data["truths"]):
        restore(record["decisions"], truth)
        checks = record["checks"]
        required = set(CONTROL_KEYS) if batch == 0 else set(CONTROL_KEYS) - {"direct"}
        check(set(checks) == required, "Missing comparisons")
        check(
            np.isfinite(list(checks.values())).all() and checks["log_tail"] <= np.log(1e-10),
            "Numerical checks",
        )
        check(all(0 <= checks[k] <= ERROR for k in required if k != "log_tail"), "Failed comparison")
        c = record["reports"]
        check(len(c) == len(MASKS) * len(REPORTS), "Report roster")
        for mask, n in MASKS.items():
            for mode in REPORTS:
                stats = c[f"{mask}/{mode}"]
                check(
                    set(stats) == {"upper", "points", "lower"}
                    and all(type(x) is int and x >= 0 for x in stats.values())
                    and sum(stats.values()) == n * BATCH,
                    "Inconsistent reports",
                )
            a, b, d = (c[f"{mask}/{mode}"] for mode in REPORTS)
            check(
                a["points"] == n * BATCH and b["lower"] == 0 and b["upper"] == d["upper"], "Limit directions"
            )
        for mode in REPORTS:
            check(all(c[f"truncated/{mode}"][k] <= c[f"uncensored/{mode}"][k] for k in a), "Sites not nested")
    return data


def unit_id(trial):
    return digest(canonical(trial))


def put_once(path, raw):
    if path.exists():
        check(path.read_bytes() == raw, "Existing data differ at " + str(path))
    else:
        atomic_new(path, raw)


def pack(data):
    return canonical(dict(block=data, sha256=unit_id(data)))


def unpack(raw):
    data = json.loads(raw)["block"]
    check(pack(data) == raw, "Checkpoint integrity failure")
    return data


def compute(root, limit):
    """Limit the number of *new* units without skipping damaged files."""
    check(0 <= limit <= len(BLOCKS), "Invalid block limit")
    context = dict(design=design(), software=software())
    root.mkdir(parents=True, exist_ok=True)
    put_once(root / "inputs.json", canonical(context))
    identity = unit_id(context)
    verified = 0
    found = []
    for layout, batch in BLOCKS:
        name = root / f"{layout}-{batch:02d}.json"
        if not name.exists():
            if limit == 0:
                continue
            print("Computing", layout, batch, flush=True)
            data = new_unit(layout, batch, identity)
            validate(data, layout, batch, identity)
            put_once(name, pack(data))
            limit -= 1
        data = validate(unpack(name.read_bytes()), layout, batch, identity, True)
        found.append(data)
        verified += 1
    check(len({d["noise"] for d in found}) == verified, "Reused noise")
    check(len(list(root.glob("*.json"))) == verified + 1, "Unexpected extra file")
    print("Verified", verified, "of", len(BLOCKS), "blocks", flush=True)
    return found, context


def encode(rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".13g") if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue().encode()


def products(archive, context):
    check([(d["layout"], d["batch"]) for d in archive] == list(BLOCKS), "Need every ordered block")
    check(len({d["noise"] for d in archive}) == len(BLOCKS), "Duplicate noise")
    for data, (layout, batch) in zip(archive, BLOCKS, strict=True):
        validate(data, layout, batch, unit_id(context))
    readings = []
    checks = []
    for layout in SEEDS:
        for truth in (0, 1):
            rows = [u["truths"][truth] for u in archive if u["layout"] == layout]
            for mask, report in product(MASKS, REPORTS):
                key = f"{mask}/{report}"
                totals = {k: sum(r["reports"][key][k] for r in rows) for k in ("points", "upper", "lower")}
                readings.append(dict(layout=layout, truth=truth, mask=mask, report=report, **totals))
            maxima = {k: max(r["checks"][k] for r in rows if k in r["checks"]) for k in CONTROL_KEYS}
            checks.append(
                dict(
                    layout=layout,
                    truth=truth,
                    **maxima,
                    min_abs_odds=min(row["decisions"]["min_abs_odds"] for row in rows),
                )
            )
    study = tables(archive, old_risks())
    study.update(readings=readings, checks=checks)
    outputs = {f"{name}.csv": encode(table) for name, table in study.items()}
    outputs["blocks.jsonl"] = b"".join(pack(item) for item in archive)
    receipt = dict(
        **context,
        units=len(BLOCKS),
        rows={k: len(v) for k, v in study.items()},
        lattice={
            str(n): {str(h): format(lattice_bound(n, h), ".12g") for h in (0.02, 0.04)}
            for n in MASKS.values()
        },
        analytical_outside=sum(r["contains"] is False for r in study["risks"]),
        sha256={k: digest(v) for k, v in outputs.items()},
    )
    outputs["receipt.json"] = canonical(receipt)
    return outputs


def save(destination, archive, context):
    destination.mkdir(parents=True, exist_ok=True)
    check(destination.resolve() != HERE.resolve(), "Publish first to separate scratch space")
    for filename, raw in products(archive, context).items():
        put_once(destination / filename, raw)


def verify(directory=HERE):
    receipt = json.loads((directory / "receipt.json").read_bytes())
    check(design() == receipt["design"], "Changed analysis files")
    context = {k: receipt[k] for k in ("design", "software")}
    archive = [unpack(line) for line in (directory / "blocks.jsonl").read_bytes().splitlines(keepends=True)]
    for unit in archive:
        validate(unit, unit["layout"], unit["batch"], unit_id(context), True)
    for filename, raw in products(archive, context).items():
        check(raw == (directory / filename).read_bytes(), "Different " + filename)
    print("Verified", len(archive), "blocks, all directional counts and simultaneous intervals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--work", type=Path, help="New or resumed block directory")
    action.add_argument("--verify", nargs="?", const=HERE, type=Path, help="Audit decisions without fitting")
    action.add_argument("--profiles", action="store_true", help="Noise-free check without simulation")
    parser.add_argument("--limit", type=int, default=1, help="New blocks per call, default one")
    parser.add_argument("--output", type=Path, help="Separate archive only after all 192 blocks")
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.verify)
    elif args.profiles:
        design()
        print("Maximum deviation across 108 noiseless profiles", check_profiles())
    else:
        check(args.work.resolve() != HERE.resolve(), "Never run into the public archive")
        design()
        print("Maximum deviation across 108 noiseless profiles", check_profiles(), flush=True)
        archive, context = compute(args.work, args.limit)
        if args.output:
            save(args.output, archive, context)
            verify(args.output)


if __name__ == "__main__":
    main()
