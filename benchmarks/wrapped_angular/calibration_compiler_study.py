"""Fixed Calbuco split comparisons. No forecast fields, fits or third-party software."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
from io import BytesIO, StringIO
import json
from pathlib import Path

import numpy as np

from .calibration_compiler_order import (
    LARGE, PERCENT, TOLERANCES, affinity, cartesian, certify, distance_bounds, haversine,
    manufactured, ranges, replace_row, scores, sizes, verify_edge,
)
from .calibration_compiler_source import (
    DESIGN, FROZEN, OUT, PRIOR, ROOT, Sites, check, digest, sites,
)

PRIMARY = 50
SHIFTS = ("half", "double", "floor", "high")
SEED = 7259531


def matrices(data: Sites, distance):
    base = affinity(distance, data.value)
    yield "original", None, base, data.value
    yield "positions", None, affinity(distance), None
    for i, y in enumerate(data.value):
        for method, value in zip(SHIFTS, (y / 2, y * 2, .1, 58.)):
            revised = data.value.copy()
            revised[i] = value
            yield method, i, replace_row(base, distance, data.value, i, value), revised


def sparse(scenario, score, bands, original):
    rows = []
    for i, values in enumerate(zip(score, bands[0].lo, bands[0].hi, bands[1].lo, bands[1].hi)):
        if not scenario:
            original.append(values)
        elif values == original[i]:
            continue
        rows.append(dict(scenario=scenario, site=i, maximum=format(values[0], ".17g"),
                         lo_12=values[1], hi_12=values[2], lo_9=values[3], hi_9=values[4]))
    return rows


def run(data: Sites):
    n = len(data.key)
    cuts = sizes(n)
    d = cartesian(data.lat, data.lon)
    scalar = haversine(data.lat, data.lon)
    ids = np.arange(n)
    rng = np.random.Generator(np.random.PCG64(SEED))
    orders = [ids, ids[::-1]] + [rng.permutation(ids) for _ in range(16)]
    base_states, original = None, []
    bands_table, cases, masks, witnesses = [], [], [], []
    for number, (method, i, matrix, y) in enumerate(matrices(data, d)):
        # Independent angular distance and scalar direct log ratios.
        gap = verify_edge(scalar, y, matrix, i)
        m = scores(matrix)
        ranks = ranges(m)
        bands_table.extend(sparse(number, m, ranks, original))
        states = [b.state(cuts) for b in ranks]
        if base_states is None:
            base_states = states
        required = 18 if i is None else 0
        label = data.key[i] if i is not None else ""
        earlier = None
        for eps, origin, current in zip(TOLERANCES, base_states, states):
            changes = distance_bounds(origin, current, cuts)
            if earlier is not None:
                check(np.all((current == 0) | (current == states[0])) and
                      np.all(earlier[:, :3] >= changes[:, :3]) and
                      np.all(earlier[:, 3] <= changes[:, 3]), "Nonnested decisions")
            earlier = changes
            for j, p in enumerate(PERCENT):
                x, z = origin[j], current[j]
                out, add, minimum, maximum = changes[j]
                held = i is not None and x[i] == z[i] == -1
                witness = bool(held and minimum > 0)
                row = dict(
                    scenario=number, method=method, focal=label, epsilon=eps,
                    percent=int(p), k=int(cuts[j]),
                    before=int(x[i]) if i is not None else "",
                    after=int(z[i]) if i is not None else "",
                    train=int(np.sum(z == 1)), test=int(np.sum(z == -1)),
                    open=int(np.sum(z == 0)), forced_out=int(out), forced_in=int(add),
                    changes_lower=int(minimum), changes_upper=int(maximum), witness=int(witness))
                masks.append(row)
                if witness and method in SHIFTS[:2] and p == PRIMARY:
                    required = 2
                    if eps == LARGE:
                        def changed(sign):
                            return "|".join(data.key[q] for q in np.flatnonzero(
                                (x == sign) & (z == -sign)))

                        witnesses.append({**row, "lose": changed(1), "gain": changed(-1)})
        for order in orders[:required]:
            certify(matrix, order, ranks)
        cases.append(dict(scenario=number, method=method, focal=label,
                          greedy_orders=required, max_affinity=f"{m.max():.17g}",
                          scalar_gap=f"{gap:.17g}"))
    check(len(cases) == 2 + len(SHIFTS) * n and len(masks) == 38 * len(cases), "Study size")
    tables = dict(cases=cases, ranks=bands_table, masks=masks, primary=witnesses,
                  summary=aggregate(masks))
    return tables, float(np.max(np.abs(d - scalar)))


def aggregate(masks):
    groups = defaultdict(list)
    for x in masks:
        groups[x["method"], x["epsilon"], x["percent"]].append(x)
    out = []
    for (method, eps, p), rows in groups.items():
        focus = [x for x in rows if x["focal"]]
        out.append(dict(
            method=method, epsilon=eps, percent=p, k=rows[0]["k"], cases=len(rows),
            test_before=sum(x["before"] == -1 for x in focus),
            test_both=sum(x["before"] == x["after"] == -1 for x in focus),
            test_to_train=sum(x["before"] == -1 and x["after"] == 1 for x in focus),
            train_to_test=sum(x["before"] == 1 and x["after"] == -1 for x in focus),
            witnesses=sum(x["witness"] for x in rows),
            changed=sum(x["changes_lower"] > 0 for x in rows),
            min_open=min(x["open"] for x in rows),
            max_open=max(x["open"] for x in rows),
            max_lower=max(x["changes_lower"] for x in rows),
            max_upper=max(x["changes_upper"] for x in rows)))
    return out


def as_csv(rows, fields=None):
    out = StringIO(newline="")
    cols = fields if fields is not None else tuple(rows[0])
    writer = csv.DictWriter(out, cols, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def encode(data: Sites, result_pair, controls: dict):
    experiment, distance_error = result_pair
    tables = {**experiment, "roster": data.records}
    result = {}
    receipt = {}
    for name, rows in tables.items():
        primary = (*tables["masks"][0], "lose", "gain") if name == "primary" else None
        csv_bytes = as_csv(rows, primary)
        suffix = ".csv.gz" if name in ("ranks", "masks") else ".csv"
        path = name + suffix
        result[path] = csv_bytes
        receipt[path] = dict(rows=len(rows), csv_sha256=digest(csv_bytes))
    cases = experiment["cases"]
    report = dict(
        method_revision=DESIGN, input_revision=PRIOR, registration=FROZEN,
        manufactured=controls, tables=receipt, permutations_seed=SEED,
        greedy_sequences=sum(c["greedy_orders"] for c in cases),
        largest_distance_error_km=distance_error,
        largest_scalar_error=max(float(c["scalar_gap"]) for c in cases),
        largest_affinity=max(float(c["max_affinity"]) for c in cases),
        primary=dict(percent=PRIMARY, epsilon=LARGE, witnesses=len(experiment["primary"]),
                     unique_stations=len({x["focal"] for x in experiment["primary"]}),
                     status="witness" if experiment["primary"] else "unresolved"))
    result["checks.json"] = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    return result


def compressed(data: bytes):
    output = BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as file:
        file.write(data)
    return output.getvalue()


def compare(folder: Path, files):
    for name, data in files.items():
        raw = (folder / name).read_bytes()
        body = gzip.decompress(raw) if name.endswith(".gz") else raw
        check(data == body, f"Replay discrepancy in {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--controls", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--output", type=Path)
    parser.add_argument("--prior-root", type=Path, default=ROOT)
    parser.add_argument("--v2", type=Path, help="Authorized external v2 ZIP for optional fingerprint check")
    args = parser.parse_args(argv)
    controls = manufactured()
    if args.controls:
        print(json.dumps(controls, sort_keys=True))
        return
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("--output must name a new directory")
    data = sites(args.prior_root, args.v2)
    print("External v2 fingerprints checked." if args.v2 else
          "Used v1 bytes and recorded v2 fingerprints. External v2 not checked.")
    files = encode(data, run(data), controls)
    if args.verify:
        compare(OUT, files)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, body in files.items():
            with (args.output / name).open("xb") as stream:
                stream.write(compressed(body) if name.endswith(".gz") else body)
        compare(args.output, files)
    print("Calbuco selection replay", digest(files["checks.json"]))


if __name__ == "__main__":
    main()
