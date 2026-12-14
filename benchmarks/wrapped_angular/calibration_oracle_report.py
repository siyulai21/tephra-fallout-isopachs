"""Publish and independently rerank the archived coherent-field oracle, retaining failed checks."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd

from src.empirical_isopach.models.wrapped_angular.geometry import SCALES, SHAPES
from .calibration_design import MODES
from .calibration_oracle import ORDERS, SIZES
from .calibration_oracle_rank import floors, refinement
from .calibration_receipts import require
from .calibration_representation import POWERS, identity, jobs, load, task_id
from .calibration_runs import STUDY, digest, write_json

ARCHIVE = "components.zip"
COUNTS = dict(grids=24, angular=192, coupled=576, floors=72, refinement=36)


def constants():
    """Check the semantic ordering used to decode shape indices in the historical model."""
    require(SCALES == (3., 12., 48., 192.) and POWERS == (1., 2.) and ORDERS == (3, 8)
            and MODES == ("local-direction", "normalized-transport", "tapered-advection")
            and SIZES == (24, 48), "Changed ordering of the registered designs")
    triples = [(reach, e, angle*2.*np.pi/16.)
               for reach in (30., 100., 300., 1000., 3000., 10000.)
               for e in (0., .6, .9, .98) for angle in range(16 if e else 1)]
    np.testing.assert_allclose(SHAPES, triples, atol=1.e-14, rtol=0.)


def package(source, output, inputs):
    require(not list(source.glob("*.failure.json")), "Review any failed cases before packaging")
    output.mkdir(parents=True, exist_ok=True)
    engine = identity()
    with NamedTemporaryFile(dir=output, delete=False) as handle:
        temp = Path(handle.name)
        with ZipFile(handle, "w") as z:
            for label, shape, seed, size, data in jobs(inputs):
                path = source / f"{label}.npz"
                marker = json.loads((source / f"{label}.json").read_text())
                raw = path.read_bytes()
                require(marker["identity"] == task_id(engine, shape, seed, size, data)
                        and marker["sha256"] == sha256(raw).hexdigest(), f"Damaged source at {label}")
                z.writestr(ZipInfo(path.name), raw)
    temp.replace(output / ARCHIVE)


def tables(output, inputs):
    """No mean field, SVD, QR or posterior predictions are evaluated during this replay."""
    constants()
    engine = identity()
    signatures = {}
    results = defaultdict(list)
    with ZipFile(output / ARCHIVE) as store:
        for label, shape, seed, size, data in jobs(inputs):
            name = label+".npz"
            raw = store.read(name)
            signatures[name] = sha256(raw).hexdigest()
            trace, record = load(BytesIO(raw))
            require(record["identity"] == task_id(engine, shape, seed, size, data), f"Wrong oracle {label}")
            for key, records in floors(trace, record).items():
                results[key].extend(records)
        require(sorted(store.namelist()) == sorted(signatures), "Unexpected archive members")
    results["refinement"] = list(refinement(results["floors"]))
    require({k: len(v) for k, v in results.items()} == COUNTS, "Incomplete score tables")
    return signatures, {k: pd.DataFrame(rows) for k, rows in results.items()}


def report(output, inputs, source=None):
    if source is not None:
        package(source, output, inputs)
    members, results = tables(output, inputs)
    hashes = {ARCHIVE: digest(output / ARCHIVE)}
    for key, frame in results.items():
        file = output / (key+".csv")
        if source is None:
            pd.testing.assert_frame_equal(frame, pd.read_csv(file), rtol=1.e-10, atol=1.e-12, check_dtype=False)
        else:
            frame.to_csv(file, index=False, float_format="%.16g", lineterminator="\n")
        hashes[file.name] = digest(file)
    manifest = dict(identity=identity(), members=members, files=hashes, rows=COUNTS,
                    scales_km=list(SCALES), powers=list(POWERS), modes=list(MODES), ring_orders=list(ORDERS))
    path = output / "receipt.json"
    if source is None:
        require(json.loads(path.read_text()) == manifest, "Changed oracle receipt")
    else:
        write_json(path, manifest)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=STUDY / "synthetic/inputs.npz")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    study = report(args.output, args.inputs, args.bundle)
    print("Reconstructed", len(study["coupled"]), "component rankings.")
    print("Checks passed for", int(study["floors"].passed.sum()), "of", len(study["floors"]), "model minima.")
