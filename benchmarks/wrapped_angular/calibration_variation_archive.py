"""Recompute the joint envelopes and aggregate packet weights on identifiable field labels."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile

import numpy as np
from scipy.special import logsumexp

from . import calibration_occupancy as old
from .calibration_checkpoint import check_engine
from .calibration_envelope_cache import checksum, restore
from .calibration_envelopes import MODE
from .calibration_occupancy_mass import STRATA
from .calibration_occupancy_match import SHAPE_COUNT, TOTAL, VARIANTS, coarse_labels, packet_rows
from .calibration_occupancy_report import ARCHIVE as PACKETS, report as prior_report
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, setup_run, write_json
from .calibration_snapshots import CANDIDATE, check_loaded
from .calibration_variation import packet_law, upper_totals

SCREEN = STUDY/"screen"
PRIOR = SCREEN/"occupancy"
VARIATION = "fb7ce60c3f30368fc61ff0f3b6dcf793e0b0866a5fa6779c3489b21f8c9a51be"
FIELD_LAW = "c1295ac4c0f888339019b098c8dc2687aa027664610daf7fcabd8b737de2fcef"


def protocol():
    require(digest(SCREEN/"VARIATION.md") == VARIATION and digest(SCREEN/"FIELD-LAW.md") == FIELD_LAW,
            "Changed deterministic supplement")
    sources = (Path(__file__), Path(__file__).with_name("calibration_variation.py"),
               Path(__file__).with_name("calibration_envelope_cache.py"))
    return dict(plan=VARIATION, proof=FIELD_LAW, occupancy=digest(PRIOR/"receipt.json"),
                parent=old.protocol(), scripts={p.name: digest(p) for p in sources})


def references():
    """Recheck the original evidence ledger, all pilot comparisons and packet assignments."""
    previous = prior_report(PRIOR)
    checks = previous["checks"]
    inputs = dict(zip(checks.survey, checks.input_sha256, strict=True))
    require(len(inputs) == 29 and list(inputs) == sorted(inputs), "Changed packet study order")
    return inputs


def signed(archive, name):
    record = json.loads(archive.read(f"{name}.json"))
    body = archive.read(f"{name}.npz")
    require("failure" not in record and record["archive"] == sha256(body).hexdigest(),
            "Failed original occupancy record")
    with np.load(BytesIO(body), allow_pickle=False) as reader:
        return record, dict(reader)


def stamp(name, parent, engine, signature):
    ref = parent["reference"]
    return dict(survey=name, source=parent["archive"], engine=engine, protocol=signature,
                metadata_sha256=ref["metadata_sha256"], input_sha256=ref["input_sha256"],
                posterior_sha256=ref["posterior_sha256"], bounded=ref["bounds"] > 0)


def verify_counts(arrays, details, weights):
    rows = arrays["positive"]
    group = arrays["design"][arrays["packet"][rows]].astype(int)*VARIANTS
    labels = coarse_labels(group, arrays["shape"][rows])
    for level, actual, all_prior, category in zip(
        ("regional", "transport"), labels, coarse_labels(*divmod(np.arange(TOTAL), SHAPE_COUNT)), (3, 4), strict=True
    ):
        require(len(np.unique(actual)) == details[f"{level}_labels"], f"Changed {level} count")
        np.testing.assert_array_equal(np.isin(all_prior, actual), arrays["category"] % 5 < category)
    np.testing.assert_array_equal(np.flatnonzero(weights.reshape(-1, 2).sum(axis=1)), np.unique(labels[1]))


def verify(logs, weights, record, arrays):
    """Check the published group sums without reading any latent measurement proposals."""
    expected = arrays["log_fractions"]
    summed = logsumexp(logs, axis=1)
    np.testing.assert_allclose(summed, expected, rtol=0., atol=1.e-9)
    positive = np.isfinite(expected)
    require(positive.any(), "No positive evidence")
    verify_counts(arrays, record["details"], weights)
    return float(np.max(np.abs(summed[positive]-expected[positive])))


def rebuild(root, packets, entry, location, record, arrays, cache=None):
    directory, metadata = location
    reference = record["reference"]
    data, latitude, header, field, ref = old.original(root, packets, entry, reference["input_sha256"], directory)
    require(dict(**ref, metadata_sha256=metadata) == reference, "Changed packet or data")
    for key, value in packet_rows(field, header, reference["bounds"] > 0).items():
        np.testing.assert_array_equal(value, arrays[key])
    weights = packet_law(arrays, field.weights)
    if cache is None:
        log_mass = old.proposals(data, latitude, field.continuation.mode)[1]
    else:
        log_mass = restore(cache, entry["slug"], reference, record["identity"]["engine"])
    logs = upper_totals(log_mass, arrays["category"], STRATA)
    error = verify(logs, weights, record, arrays)
    return dict(log_upper=logs, weights=weights), error, checksum(log_mass)


def run(root, packets, work, surveys=None, cache=None):
    check_loaded(CANDIDATE)
    inputs = references()
    require(surveys is None or (set(surveys) <= set(inputs) and len(set(surveys)) == len(surveys)),
            "Unexpected variation study names")
    entries, locations = old.registry(root, inputs)
    engine = setup_run(work, MODE)
    raw_engine = (work/"engine.json").read_bytes()
    check_engine(raw_engine, MODE)
    signature = protocol()
    with ZipFile(PRIOR/PACKETS) as archive:
        require(archive.read("engine.json") == raw_engine, "Different engine from occupancy")
        for index, name in enumerate(inputs):
            if surveys is not None and name not in surveys:
                continue
            started = process_time()
            record, arrays = signed(archive, name)
            key = stamp(name, record, engine, signature)
            path, data = work/(name+".json"), work/(name+".npz")
            if path.exists():
                saved = json.loads(path.read_text())
                require(saved["identity"] == key and saved["archive"] == digest(data),
                        f"Changed variation record for {name}")
                continue
            status = dict(identity=key)
            totals = {}
            try:
                totals, status["error"], status["envelopes"] = rebuild(
                    root, packets, entries[name], locations[name], record, arrays, cache)
            except (AssertionError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                status["failure"] = f"{type(exc).__name__}: {exc}"
            np.savez_compressed(data, **totals)
            status["archive"] = digest(data)
            require(protocol() == signature, "Source changed during variation reconstruction")
            write_json(path, status)
            print(f"{index+1}/29", name, status.get("failure", "complete"),
                  "CPU s", round(process_time()-started, 2), flush=True)
    check_loaded(CANDIDATE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--surveys", nargs="+")
    parser.add_argument("--cache", type=Path, help="Optional matching deterministic marginal-run envelopes")
    args = parser.parse_args()
    run(args.root, args.packets or args.root, args.work, args.surveys, args.cache)
