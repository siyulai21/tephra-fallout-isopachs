"""Regional paired survival and dependence for the full and stored historical laws."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
import pandas as pd

from . import enco_joint_checks as checks, enco_joint_data as data
from . import enco_joint_gaussian as gaussian, enco_joint_limits as limits, enco_joint_mixture as mix
from .enco_joint_limits import Band, CUTS, ROLES, SURVEYS, TOL
from .enco_overlap_data import GROUPS, SHAPES, SLUG
from .enco_overlap_study import fingerprint
from .enco_tail import cases


def scalar(values, i, k):
    return Band(float(values.low[i, k]), float(values.high[i, k])).probability()


def joint(values, s, t, u, k, points):
    a, b = scalar(values["m"], s, k), scalar(values["m"], t, k)
    j, h, l = (scalar(values[key], u, k) for key in ("j", "h", "l"))
    if points:
        if max(abs(h.low-l.low), abs(h.high-l.high)) > TOL:
            raise ArithmeticError("Point-only law changed with an empty completion")
        h = l = h.intersect(l)
    law = limits.law(a, b, j, h, l)
    if points:
        law["completion"] = limits.point(0.)
    return law, a, b


def local_table(slug, p, q, registered):
    records, sites = registered
    rows = []
    for j, site in enumerate(records):
        for k, threshold in enumerate(CUTS):
            ref, old_p, old_q = sites[site["role"], threshold]
            a, b = scalar(p["m"], j, k), scalar(q["m"], j, k)
            delta = a-b
            overlap = min(a.high, old_p.high)-max(a.low, old_p.low)
            agreement = min(b.high, old_q.high)-max(b.low, old_q.low)
            row = dict(slug=slug, role=site["role"], threshold=threshold, kind=ref["kind"],
                       log_threshold_cm=float(ref["log_threshold_cm"]), **old_p.tag("old_p"),
                       **old_q.tag("old_q"), **a.tag("p"), **b.tag("q"), **delta.tag("delta"),
                       **delta.absolute().tag("abs"), sign=delta.sign(), p_overlap=overlap,
                       q_overlap=agreement, disjoint=bool(min(overlap, agreement) < 0.))
            row.update({"size_"+key: delta.size(t) for key, t in limits.THRESHOLDS})
            rows.append(row)
    return rows


def paired_table(slug, p, q):
    pairs, fresh = [], []
    for u, (s, t) in enumerate(mix.PAIRS):
        for k, threshold in enumerate(CUTS):
            tag = limits.stamp(slug, ROLES[s], ROLES[t], threshold)
            P, pa, pb = joint(p, s, t, u, k, slug == SLUG)
            Q, qa, qb = joint(q, s, t, u, k, slug == SLUG)
            x = limits.pair(P, Q, pa, pb, qa, qb)
            for law in ("p", "q", "delta"):
                for key in ("j", "d"):
                    x["wide_"+law+"_"+key] = x[law+"_"+key+"_high"]-x[law+"_"+key+"_low"] >= 1.e-4
            pairs.append(dict(**tag, **x))
            fresh.append(dict(**tag, **limits.pair(limits.law(pa, pb), limits.law(qa, qb),
                                                   pa, pb, qa, qb)))
    return pairs, fresh


def run_case(record, previous, version, tables, archive):
    start = process_time()
    slug = record["slug"]
    objects, diagnostics, audit = data.prepare(record, previous, version, tables, archive)
    q, stored = mix.packet(objects["field"], objects["assigned"], objects["xy"],
                           objects["cuts"], objects["observed"])
    p, orders, direct, allocation = mix.full(objects, audit)
    local = local_table(slug, p, q, archive)
    pairs, fresh = paired_table(slug, p, q)
    disjoint = sum(row["disjoint"] for row in local)
    for row, counts in zip(diagnostics, allocation, strict=True):
        if row["group"] != counts["group"]:
            raise ValueError("Inconsistent allocation order")
        row.update(counts)
    for row in [*orders, *direct]:
        row.update(slug=slug)
    audit.update(**stored, disjoint=disjoint, cpu_s=process_time()-start)
    tables = dict(surveys=[audit], groups=diagnostics, orders=orders, independent=direct,
                  marginals=local, pairs=pairs, fresh=fresh)
    return tables, objects["ranks"]


def identity(record, version, sources, root):
    block = root/"blocks"/(record["slug"]+".npz")
    checksum = sha256(block.read_bytes()).hexdigest()
    if block.with_suffix(".sha256").read_text().strip() != checksum:
        raise ValueError("Changed preceding checkpoint")
    for entry in sources:
        if sha256((limits.ROOT/entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Changed implementation or evidence input")
    return sha256(json.dumps([fingerprint(record, version), sources, checksum],
                             sort_keys=True).encode()).hexdigest()


def block(path, record, previous, version, tables, archive, sources, resume):
    stamp = identity(record, version, sources, previous)
    note = path.with_suffix(".sha256")
    if path.exists() or note.exists():
        if (not resume or not path.is_file() or not note.is_file()
                or note.read_text().strip() != sha256(path.read_bytes()).hexdigest()):
            raise ValueError("Unverified paired checkpoint or missing --resume")
    else:
        rows, ranks = run_case(record, previous, version, tables, archive)
        if identity(record, version, sources, previous) != stamp:
            raise ValueError("Input changed while computing the survey")
        rows["surveys"][0]["paired_checkpoint"] = stamp
        metadata = json.dumps(rows, allow_nan=False, default=lambda x: x.item())
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, metadata=metadata, ranks=ranks.astype("<i4"))
        tmp.replace(path)
        note.write_text(sha256(path.read_bytes()).hexdigest()+"\n")
    with np.load(path, allow_pickle=False) as stored:
        rows = json.loads(stored["metadata"].item())
        ranks = stored["ranks"]
    summary, = rows["surveys"]
    order = np.argsort(ranks.ravel()).astype("<i8")
    if (summary["paired_checkpoint"] != stamp or summary["slug"] != record["slug"]
            or ranks.shape != (GROUPS, SHAPES) or len(rows["marginals"]) != 35
            or len(rows["pairs"]) != 70 or len(rows["fresh"]) != 70
            or not np.array_equal(ranks.ravel()[order], np.arange(1, GROUPS*SHAPES+1))
            or summary["ranking_sha256"] != sha256(order.tobytes()).hexdigest()):
        raise ValueError("Incomplete paired checkpoint")
    return rows, ranks


def run(root, previous, earlier, output, resume):
    def inventory():
        return data.inputs(earlier, (gaussian, checks, mix, sys.modules[__name__]))

    sources, version, tables, archive = inventory()
    records = cases(root)
    collection = dict(sources=sources, **checks.controls())
    catalogue = {}
    for slug in SURVEYS:
        path = output/"blocks"/(slug+".npz")
        items, rank = block(path, records[slug], previous, version, tables, archive[slug], sources, resume)
        if sources != inventory()[0]:
            raise ValueError("Code or inputs changed while computing the survey")
        for key, values in items.items():
            collection.setdefault(key, []).extend(values)
        catalogue[slug] = rank
        print(slug, "checked, CPU s", items["surveys"][0]["cpu_s"], flush=True)
    for key in ("fresh", "pairs"):
        collection[key+"-summary"] = limits.summary(collection[key])
    for key, values in collection.items():
        frame = pd.DataFrame(values)
        if key == "orders":
            frame.to_csv(output/"orders.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        else:
            frame.to_csv(output/(key+".csv"), index=False)
    np.savez_compressed(output/"ranks.npz", **catalogue)
    if any(row["disjoint"] for row in collection["surveys"]):
        raise ArithmeticError("Disjoint historical and new marginal intervals. Inspect before interpretation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "earlier", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(p.name != "blocks" for p in args.output.iterdir()):
        raise ValueError("Use a fresh output folder or a checkpoint-only recovery directory")
    start = process_time()
    run(args.root, args.previous, args.earlier, args.output, args.resume)
    print("CPU s", process_time()-start, flush=True)


if __name__ == "__main__":
    main()
