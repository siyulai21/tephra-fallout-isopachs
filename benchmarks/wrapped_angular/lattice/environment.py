"""Load only the historical, hash-checked implementation for a requested re-fit."""

import os
import sys
from pathlib import Path

import numpy as np

import fields
import gate
import packet
from packet import encode as encoded, file_hash as read_hash, hash_blob as digest


def install(base, reference, driver, calibration, metadata):
    global BASE, META, design, inputs, instrument, rules, run, receipts, snapshots
    BASE = Path(base)
    META = metadata
    relative = "benchmarks/wrapped_angular/"
    members = ["benchmarks/__init__.py", relative+"__init__.py"]
    members.extend(relative+"calibration_"+s+".py" for s in (
        "design", "inputs", "instrument", "metrics", "quadrature",
        "receipts", "resolution", "runs", "snapshots"))
    members.extend(gate.PATH+"/"+name for name in ("DESIGN.md", "design.json", "synthetic/inputs.npz"))
    engine = sorted(p.relative_to(reference).as_posix() for p in (reference/"src").rglob("*.py"))
    packet.check(len(engine) == 51, "Supply the exact registered 51-file engine")
    records = {}
    # Empty, caller-owned staging folder. Never import either repository root directly.
    for parent, names in ((reference, engine), (driver, members)):
        for name in names:
            source = parent/name
            packet.check(source.is_file() and not source.is_symlink())
            target = BASE/name
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with target.open("xb") as fp:
                fp.write(source.read_bytes())
            records[name] = read_hash(target)
    packet.check(digest(encoded(records)) == META["source_records_sha256"],
                 "Wrong engine, frozen driver or synthetic inputs")
    manifest = "".join(f"{records[name]}  {name}\n" for name in engine)
    packet.check(digest(manifest.encode()) == gate.SNAP, "Wrong source manifest")
    # The frozen network builder records the digest of its own relative filename.
    with (BASE/"networks.py").open("xb") as stream:
        stream.write((Path(__file__).resolve().parent/"networks.py").read_bytes())
    os.environ["MPLCONFIGDIR"] = str(BASE/"mpl")
    os.environ["XDG_CACHE_HOME"] = str(BASE/"cache")
    sys.path.insert(0, str(BASE))
    from benchmarks.wrapped_angular import calibration_design as design
    from benchmarks.wrapped_angular import calibration_inputs as inputs
    from benchmarks.wrapped_angular import calibration_instrument as instrument
    from benchmarks.wrapped_angular import calibration_quadrature as rules
    from benchmarks.wrapped_angular import calibration_receipts as receipts
    from benchmarks.wrapped_angular import calibration_runs as run
    from benchmarks.wrapped_angular import calibration_snapshots as snapshots
    packet.check(snapshots.check_loaded(gate.ENGINE) == (51, gate.SNAP))
    packet.check(digest(encoded(run.version_record(instrument.MODE))) == gate.ENGINE_JSON,
                 "Wrong model versions or numerical environment")
    gate.configure(BASE, calibration)

    def check():
        for key, module in list(sys.modules.items()):
            if key.split(".")[0] in ("src", "benchmarks"):
                path = Path(module.__file__).resolve()
                packet.check(path.is_relative_to(BASE) and path.relative_to(BASE).as_posix() in records)
        for name, value in records.items():
            packet.require_hash(BASE/name, value)
        packet.check(design.LATITUDE == 47 and instrument.MODE == "local-direction")
    check()
    return check
