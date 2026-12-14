"""Checkpoint one fixed, independent common-fraction node at a time."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import process_time
import warnings

import numpy as np

from . import calibration_component_gaussian as gaussian
from . import calibration_component_inputs as inputs
from . import calibration_component_interpolation as interpolation
from . import calibration_component_models as models
from . import calibration_component_precision as precision
from . import calibration_component_sampling as sampling
from . import calibration_component_validate as checks
from .calibration_receipts import require
from .calibration_runs import digest, write_json

INPUTS = ("fit.json", "groups.csv", "nodes.json", "moments.npz")


def protocol():
    helpers = (gaussian, inputs, interpolation, models, precision, sampling, checks)
    files = [Path(__file__), *(Path(module.__file__) for module in helpers)]
    return dict(study=inputs.protocol(), implementation={p.name: digest(p) for p in files})


def install(path, data):
    """Preserve earlier complete bytes, including checkpoints from interrupted operations."""
    if not path.exists():
        tmp = path.with_suffix(path.suffix+".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    require(data == path.read_bytes(), "Changed checkpoint or proposal table")


def checkpoint(out, identity, group_sha, key, thresholds, members):
    """The JSON receipt commits a complete block. A missing receipt requires identical recomputation."""
    route, i = key
    stem = f"node-{route}-{i:02d}"
    packet, receipt = out/(stem+".npz"), out/(stem+".json")
    if not receipt.exists():
        require(members is not None, "Missing model for new integration")
        moments, info, count = sampling.sample(members, thresholds, route, i)
        checks.packet(route, i, info, moments, count)
        temp = packet.with_suffix(".part")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, moments=moments.astype("<f8"), counts=count.astype("<i4"))
        if packet.exists():
            require(digest(packet) == digest(temp), "Interrupted checkpoint changed")
        else:
            temp.replace(packet)
        write_json(receipt, dict(identity=identity, groups=group_sha, digest=digest(packet), info=info))
    recorded = json.loads(receipt.read_text())
    require(recorded["identity"] == identity and recorded["groups"] == group_sha
            and recorded["digest"] == digest(packet), "Different checkpoint provenance or bytes")
    with np.load(packet, allow_pickle=False) as arrays:
        require(sorted(arrays.files) == ["counts", "moments"], "Missing checkpoint arrays")
        moments, count = arrays["moments"], arrays["counts"]
    info = recorded["info"]
    checks.packet(route, i, info, moments, count)
    return moments, info, count


def produce(training, sites, record, out, identity):
    thresholds = np.asarray([a["log_threshold"] for a in record["targets"]])
    ordered, metadata, moments, count = [], [], [[], []], []
    common = None
    for name, node in checks.PROPOSALS.items():
        route = int(node is not None)
        keys = [(r, i) for r, i in checks.ROUTES if r == route and (not route or i == node)]
        table = out/(name+".csv")
        complete = all((out/f"node-{r}-{i:02d}.json").exists() for r, i in keys)
        members = None
        if not complete:
            members, rows = [], []
            for model, row in models.catalogue(training, sites, record, node):
                require(model.conditional.point.shape == (882,), "Incomplete shape vector")
                members.append(model)
                rows.append(dict(family=name, **row))
            install(table, inputs.original.encode(rows))
        data = inputs.rows(table)
        event = checks.group_checks(name, data)
        require(common is None or common == event, "Changed event labels across routes")
        common = event
        ordered.extend(data)
        group_sha = digest(table)
        for key in keys:
            part, info, n = checkpoint(out, identity, group_sha, key, thresholds, members)
            moments[route].append(part)
            metadata.append(info)
            count.append(n)
        del members
    require([(a["route"], a["node"]) for a in metadata] == checks.ROUTES, "Missing registered node")
    return ordered, metadata, dict(main=np.stack(moments[0]), direct=np.stack(moments[1]), count=np.stack(count))


def load(root):
    require(not (root/"failure.json").exists(), "Unresolved historical archive")
    path, table, nodes, packet = (root/f for f in INPUTS)
    record = json.loads(path.read_text())
    require(record["protocol"] == protocol() and record["status"] == "complete"
            and record["files"] == {p.name: digest(p) for p in (table, nodes, packet)},
            "Incomplete receipt, changed implementation or damaged arrays")
    checks.history(record["history"])
    groups = inputs.rows(table)
    require(len(groups) == 4*256, "Missing archived covariance group")
    common = None
    for k, name in enumerate(checks.TYPES):
        event = checks.group_checks(name, groups[256*k:256*k+256])
        require(common is None or event == common, "Different bounded rows on replay")
        common = event
    details = json.loads(nodes.read_text())
    with np.load(packet, allow_pickle=False) as arrays:
        require(sorted(arrays.files) == ["count", "direct", "main"], "Incomplete table")
        a, b, counts = arrays["main"], arrays["direct"], arrays["count"]
    require(a.shape == (65, 5, 8, 22) and b.shape == (3, 5, 16, 22) and counts.shape == (68, checks.LABELS),
            "Different archive dimensions")
    adjusted = {}
    for (route, i), info, values, n in zip(checks.ROUTES, details, list(a)+list(b), counts, strict=True):
        adjusted[route, i] = checks.packet(route, i, info, values, n)
    return record, groups, details, adjusted


def run(root, preflight, out, resume):
    if resume:
        require((out/"identity.json").is_file() and not (out/"failure.json").exists()
                and not (out/"fit.json").exists(), "Resume only an interrupted archive")
    else:
        out.mkdir(parents=True, exist_ok=False)
    started = process_time()
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always")
        try:
            require(all(os.environ.get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                          "MKL_NUM_THREADS")), "Use one BLAS thread")
            study = protocol()
            train, sites, history = inputs.historical(root, preflight)
            checks.history(history)
            identity = dict(protocol=study, history=history)
            key = out/"identity.json"
            if not resume:
                write_json(key, identity)
            require(json.loads(key.read_text()) == identity, "Changed history or engine on resume")
            group, info, data = produce(train, sites, history, out, digest(key))
            require(protocol() == study, "Changed source during generation")
            path, table, metadata, packet = (out/f for f in INPUTS)
            install(table, inputs.original.encode(group))
            write_json(metadata, info)
            with packet.open("wb") as stream:
                np.savez_compressed(stream, **data)
            active = [dict(category=w.category.__name__, message=str(w.message)) for w in alerts]
            record = dict(**identity, status="complete", resumed=resume, warnings=active,
                          files={p.name: digest(p) for p in (table, metadata, packet)},
                          final_process_cpu_s=process_time()-started)
            write_json(path, record)
            load(out)
        except Exception as exc:
            write_json(out/"failure.json", dict(status="unresolved", error=f"{type(exc).__name__}: {exc}",
                       warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in alerts]))
            raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.root, args.preflight, args.output, args.resume)
