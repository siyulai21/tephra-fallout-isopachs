"""Run the predeclared posterior marginal CDF comparison on the archived 29 cases."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import calibration_occupancy as old
from .calibration_checkpoint import check_engine
from .calibration_envelope_cache import checksum, retain
from .calibration_envelopes import MODE
from .calibration_marginal_ratio import BLOCKS, PAIRS, PENALTY, SEED, SLOPES
from .calibration_marginal_sampling import bounded, point
from .calibration_marginal_sites import CUTS, ROLES, locations, packet_cdf
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, setup_run, write_json
from .calibration_snapshots import CANDIDATE, check_loaded

PLAN = STUDY/"screen/MARGINALS.md"
PLAN_HASH = "f4e22be25591eb25f7be0b18ffee993c0731a4775edc7bad3bc011855d102656"
SCRIPTS = ("marginals", "marginal_gaussian", "marginal_ratio", "marginal_sampling", "marginal_sites",
           "envelope_cache")


def protocol():
    require(digest(PLAN) == PLAN_HASH, "Changed marginal CDF protocol")
    files = [Path(__file__).with_name("calibration_"+s+".py") for s in SCRIPTS]
    return dict(design=PLAN_HASH, parent=old.protocol(), roles=list(ROLES), cuts=list(CUTS),
                scripts={f.name: digest(f) for f in files}, pairs=PAIRS, blocks=BLOCKS, entropy=SEED,
                slopes=list(SLOPES), penalty=PENALTY)


def run(root, packets, work, surveys, cache):
    check_loaded(CANDIDATE)
    inputs, _ = old.source_checks()
    entries, locations_by_name = old.registry(root, inputs)
    require(surveys is None or (set(surveys) <= set(inputs) and len(set(surveys)) == len(surveys)),
            "Unknown marginal survey")
    engine = setup_run(work, MODE)
    check_engine((work/"engine.json").read_bytes(), MODE)
    signature = protocol()
    for case, (name, expected) in enumerate(inputs.items()):
        if surveys is not None and name not in surveys:
            continue
        marker, raw = work/(name+".json"), work/(name+".npz")
        key = old.identity(case, name, expected, engine, signature)
        if marker.exists():
            saved = json.loads(marker.read_text())
            require(saved["identity"] == key and saved["archive"] == digest(raw),
                    f"Changed marginal source or record for {name}")
            continue
        started = process_time()
        print(f"{case+1}/29 {name} starting", flush=True)
        record = dict(identity=key)
        arrays = {}
        try:
            directory, metadata = locations_by_name[name]
            data, latitude, header, field, ref = old.original(root, packets, entries[name], expected, directory)
            record["reference"] = dict(**ref, metadata_sha256=metadata)
            record["latitude"] = float(latitude)
            arrays.update(station_xy=data.xy, row_ids=data.row_ids, censored=data.censored,
                          reported_minimum=data.reported_minimum)
            xy, record["sites"] = locations(data, latitude)
            cuts, packet, record["packet"] = packet_cdf(field, xy)
            arrays.update(xy=xy, cuts=cuts, packet=packet)
            _, log_mass, panels = old.proposals(data, latitude, field.continuation.mode)
            record["envelopes"] = checksum(log_mass)
            if cache is not None:
                retain(cache, name, record["reference"], engine, log_mass)
            if panels is None:
                trial, record["details"] = point(data, latitude, field, xy, log_mass, cuts, header)
            else:
                trial, record["details"] = bounded(case, name, data, latitude, field, xy, log_mass, panels, cuts)
            arrays.update(trial)
        except (ArithmeticError, AssertionError, ValueError, np.linalg.LinAlgError) as exc:
            record["failure"] = f"{type(exc).__name__}: {exc}"
        finally:
            # Drop the large event arrays before constructing the next study.
            panels = None
        require(protocol() == signature, "Marginal source changed during experiment")
        np.savez_compressed(raw, **arrays)
        record["archive"] = digest(raw)
        write_json(marker, record)
        print(f"{case+1}/29", name, record.get("failure", "complete"),
              "CPU s", round(process_time()-started, 2), flush=True)
    check_loaded(CANDIDATE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--surveys", nargs="+")
    parser.add_argument("--cache", type=Path, help="Write reusable deterministic envelopes for the TV supplement")
    args = parser.parse_args()
    run(args.root, args.packets or args.root, args.work, args.surveys, args.cache)
