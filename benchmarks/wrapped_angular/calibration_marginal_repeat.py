"""Numerical control on the six signed cases with potentially different training bases."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import calibration_marginal_stored as stored
from . import calibration_marginals as initial
from . import calibration_occupancy as original
from .calibration_checkpoint import check_engine
from .calibration_envelopes import MODE
from .calibration_marginal_compare import bounded, cdf_check
from .calibration_marginal_sites import locations, packet_cdf
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, setup_run, write_json
from .calibration_snapshots import CANDIDATE, check_loaded


PLAN = "f019d7ee864c42650996947a9129ee2362717ad3f3a8d15a36203070e96fb65f"
BASE = STUDY / "screen"
INPUTS = {
    "geometry/receipt.json": "2f5596536523783ec3415a3d00b9d04590ac10468ba08566c31b6f51fd5254de",
    "geometry/bounds.csv": "75c3bddb87092d767176a7498751a021c2fd712d62449769c89cf818d681859d",
    "continuation/continuations.json": "874593a78ca1c7dee31e6722ec4c689db9c8a20409df8c81cf0d1d256e5282ff",
    "marginals/receipt.json": "79d75e71998f4772bdba3576e002d4a6724ac5f6d93114874bda149490a8733c",
    "marginals/thresholds.csv": "6711c41e76624a3bf52cb247e27ccf2a326ed36a3836106adb949a0444f70687",
}
NAMES = ("aira-osumi", "askja-1875", "aso-4", "hudson-1991", "shikotsu-1", "toya")
PARENT = BASE / "marginals" / "marginals.zip"


def signature():
    require(digest(BASE/"MARGINAL-GEOMETRY.md") == PLAN, "Changed amendment")
    files = (Path(__file__), Path(stored.__file__))
    return dict(amendment=PLAN, inputs=INPUTS, original=initial.protocol(),
                scripts={f.name: digest(f) for f in files})


def references():
    """Check fixed receipt identities and all earlier table digests before use."""
    for name, expected in INPUTS.items():
        require(digest(BASE/name) == expected, "Changed amendment input")
    for folder in ("marginals", "geometry"):
        metadata = json.loads((BASE/folder/"receipt.json").read_text())
        require(metadata["failures"] == [] and metadata.get("withheld", []) == [], "Earlier check failed")
        for name, checksum in metadata["files"].items():
            require(digest(BASE/folder/name) == checksum, "Changed source artifact")
    geometry = pd.read_csv(BASE/"geometry"/"bounds.csv",
                           converters={k: float for k in ("basis", "norm_radius", "state_tv")})
    controls = pd.read_csv(BASE/"marginals"/"checks.csv")
    initial_values = json.loads((BASE/"continuation"/"continuations.json").read_text())["records"]
    names = [item["survey"] for item in initial_values]
    require(len(names) == len(set(names)) == 29 and list(controls.survey) == list(geometry.survey) == names,
            "Wrong survey identities")
    require(tuple(geometry.loc[geometry.basis != 0., "survey"]) == NAMES and
            np.array_equal(geometry.bounded > 0, controls.bounded) and
            np.array_equal(geometry.bounded, controls.bounds), "Wrong geometric or event classes")
    for key in ("input_sha256", "posterior_sha256", "effective", "status"):
        require(np.array_equal(geometry[key], controls[key]), f"Different original field {key}")
    require(set(geometry.status) == {"complete"}, "Geometry control missing")
    for r, entry in zip(geometry.itertuples(), initial_values, strict=True):
        require(all(entry[k] == getattr(r, k) for k in ("input_sha256", "posterior_sha256", "metadata_sha256"))
                and entry["saved"]["mode"] == r.effective, "Wrong historical identity")
    return geometry, controls, {r["survey"]: r["saved"] for r in initial_values}


def prior_record(archive, name):
    record = json.loads(archive.read(name + ".json"))
    raw = archive.read(name + ".npz")
    require(record["archive"] == sha256(raw).hexdigest() and "failure" not in record,
            "Changed original survey")
    with np.load(BytesIO(raw), allow_pickle=False) as bundle:
        return record, dict(bundle)


def checks(name, status, arrays):
    require(status["details"]["groups"] == stored.GROUPS
            and 0 <= status["details"]["direct_mean_error"] <= 1.e-8
            and 0 <= status["details"]["direct_variance_error"] <= 1.e-8,
            "Lost completed-reading or group check")
    cdfs, diagnostics = bounded(name, status, arrays)
    cdf_check(cdfs[0], arrays["cuts"])
    require(max(diagnostics.get("final_change", 0.), diagnostics.get("outside", 0.)) <= 1.e-7,
            "One-event control disagrees")
    return cdfs, diagnostics


def run(root, packets, work, selection):
    check_loaded(CANDIDATE)
    _, _, saved = references()
    require(len(set(selection)) == len(selection) > 0 and set(selection) <= set(NAMES), "Unexpected cases")
    config = signature()
    engine = setup_run(work, MODE)
    check_engine((work/"engine.json").read_bytes(), MODE)
    inputs, _ = original.source_checks()
    entries, paths = original.registry(root, inputs)
    with ZipFile(PARENT) as parent:
        require(parent.read("engine.json") == (work/"engine.json").read_bytes(), "Changed numerical engine")
        for index, (name, expected) in enumerate(inputs.items()):
            if name not in selection:
                continue
            key = original.identity(index, name, expected, engine, config)
            marker, raw = work/(name+".json"), work/(name+".npz")
            if marker.exists():
                previous = json.loads(marker.read_text())
                require(previous["identity"] == key and previous["archive"] == digest(raw)
                        and "failure" not in previous, "Invalid or failed earlier control")
                continue
            started = process_time()
            print(f"{index+1}/29 {name} starting", flush=True)
            status = dict(identity=key)
            arrays = {}
            try:
                directory, metadata = paths[name]
                data, latitude, _, field, ref = original.original(root, packets, entries[name], expected, directory)
                record, prior = prior_record(parent, name)
                require(record["identity"] == original.identity(index, name, expected, engine, config["original"])
                        and record["reference"] == dict(**ref, metadata_sha256=metadata)
                        and record["latitude"] == float(latitude), "Different archived input")
                stored.geometry(field, saved[name])
                xy, sites = locations(data, latitude)
                cuts, cdfs, info = packet_cdf(field, xy)
                require(sites == record["sites"] and info == record["packet"], "Changed probe or quantile metadata")
                matches = dict(station_xy=data.xy, row_ids=data.row_ids, censored=data.censored,
                               reported_minimum=data.reported_minimum, xy=xy, cuts=cuts, packet=cdfs)
                for label, values in matches.items():
                    np.testing.assert_array_equal(values, prior[label])
                trial, details = stored.repeat(index, name, data, xy, cuts, field, saved[name])
                arrays.update(cuts=cuts, **trial)
                status.update(details=details, saved=saved[name])
                checks(name, status, arrays)
            except (ArithmeticError, AssertionError, ValueError, np.linalg.LinAlgError) as exc:
                status["failure"] = f"{type(exc).__name__}: {exc}"
            require(signature() == config, "Changed repeat code")
            np.savez_compressed(raw, **arrays)
            status["archive"] = digest(raw)
            write_json(marker, status)
            print(name, status.get("failure", "complete"), "CPU s", round(process_time()-started, 2), flush=True)
            require("failure" not in status, f"Review the failed control at {name}")
    check_loaded(CANDIDATE)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--surveys", nargs="+", default=NAMES)
    args = parser.parse_args()
    run(args.root, args.packets or args.root, args.work, args.surveys)
