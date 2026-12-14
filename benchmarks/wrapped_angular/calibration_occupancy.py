"""Reconstruct the occupied labels of the 29 frozen posterior packets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.models.wrapped_angular.regional import screen
from .calibration_archive_screen import CATALOGUE_SHA256, reference, source_checks
from .calibration_checkpoint import check_engine
from .calibration_envelopes import MODE
from .calibration_events import candidate_groups
from .calibration_occupancy_match import TOTAL, match
from .calibration_occupancy_mass import BINS, PENALTY, SEED, ledger
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, setup_run, write_json
from .calibration_selection import posterior, rank
from .calibration_snapshots import CANDIDATE, EXPECTED, check_loaded
from .calibration_tilt import panels

PLAN = STUDY/"screen/OCCUPANCY.md"
PLAN_HASH = "a3fc8e86b658c8511ce6620d635996abf31cf74cd1732523710b63927d0e13b0"
REPORTS_HASH = "c5a4551857dbf699654b773074c3ad69a9e6d518ab496b1c181ba3a078a73436"
FIELD = STUDY/"screen/field/summary.csv"
POINTS = STUDY.parent/"enco-tail/point-wedges.csv"
PI_CHECK = STUDY.parent/"enco-tilt/pirehueico-checks.json"
REFERENCES = {
    FIELD: "b36025e2e937b79f96964db49751ecd5cd9f8d31d0e686fc6e22b91a6205ad52",
    POINTS: "f613cb9ce81e87fedbb8a42ec952555567ca31b611f682302b1daf4a7f847be1",
    PI_CHECK: "3ab4d6b9ea5660dd95ef7ff3a6921a0a19fbbb0db28adb04b20357e093166f51",
}
SOURCES = ("calibration_occupancy", "calibration_occupancy_match", "calibration_occupancy_mass",
           "calibration_archive_screen", "calibration_events", "calibration_envelopes",
           "calibration_tilt", "calibration_selection", "enco_draws")


def protocol():
    require(digest(PLAN) == PLAN_HASH and all(digest(k) == v for k, v in REFERENCES.items()),
            "Changed occupancy protocol or comparisons")
    sources = {f"{s}.py": digest(Path(__file__).with_name(s+".py")) for s in SOURCES}
    return dict(plan=PLAN_HASH, sources=sources, reports=REPORTS_HASH, candidate=CANDIDATE,
                snapshot=EXPECTED[CANDIDATE], seed=SEED, bins=BINS, penalty=float(PENALTY))


def registry(root, inputs):
    """Report digests are pinned to the original Git blobs and sign the individual packets."""
    catalogue = root/"data/datasets.json"
    require(digest(catalogue) == CATALOGUE_SHA256, "Different catalogue")
    entries = {r["slug"]: r for r in json.loads(catalogue.read_text())["datasets"]}
    require(set(entries) == set(inputs), "Different case inventory")
    reports, manifest = {}, []
    for name in sorted(inputs):
        directory = Path("eruptions")/name/"results/wrapped-angular-covariance"
        path = directory/"report.json"
        signature = digest(root/path)
        reports[name] = (directory, signature)
        manifest.append(signature+"  "+path.as_posix()+"\n")
    require(sha256("".join(manifest).encode()).hexdigest() == REPORTS_HASH,
            "Changed 29-case metadata")
    return entries, reports


def proposals(data, latitude, effective):
    """Recompute both the original ranking and the independent joint envelope."""
    scores, mass = [], []
    if data.censored.any():
        blocks = []
        for point, product, _, block, mode in panels(data, latitude, MODE):
            require(mode == effective, "Different bounded continuation")
            blocks.append(block)
            scores.append(product)
            mass.append(point+block.log_upper)
    else:
        blocks = None
        for mean, gram, independent, prior, weight, mode in candidate_groups(data, latitude, MODE):
            require(mode == effective, "Different point continuation")
            value = screen(data, mean, gram, independent)+prior+np.log(weight)
            scores.append(value)
            mass.append(value)
    score, logmass = np.concatenate(scores), np.concatenate(mass)
    require(score.shape == logmass.shape == (TOTAL,), "Wrong full component count")
    return score, logmass, blocks


def point_checks(weights, selected, category, packet):
    """Reconstruct the second cutoff without using the packet assignment labels."""
    within = weights[selected]/weights[selected].sum()
    keep = np.zeros_like(selected)
    keep[selected] = within > 1.e-8
    errors = None
    positive = packet[packet > 0.]
    if len(positive) == keep.sum():
        rebuilt = np.sort(weights[keep]/weights[keep].sum())
        errors = float(np.max(np.abs(np.sort(positive)-rebuilt)))
    return dict(
        independent_count=int(keep.sum()), independent_mass=float(weights[keep].sum()),
        between_assignments=bool(np.all((category == 0) <= keep) and np.all(keep <= (category <= 1))),
        sorted_weight_error=errors, closest_threshold=float(np.min(np.abs(within-1.e-8))),
    )


def original(root, packets, record, expected, directory):
    data, latitude, ref = reference(root, record, expected)
    header = json.loads((root/directory/"report.json").read_text())
    source = packets/directory/"posterior.npz"
    fingerprint = digest(source)
    require(header["artifacts_sha256"]["posterior.npz"] == fingerprint, "Wrong posterior archive")
    deposit = read(source, header)
    field = deposit.regional
    axis = EarthDomain.wgs84(latitude).axis_scale
    geometry = Continuation.from_training(MODE, data.xy, axis)
    require(deposit.source is None and deposit.params is None and field.covariance == "wrapped"
            and field.continuation.mode == geometry.mode == ref["archived_effective"],
            "Different archived regional field")
    saved = field.continuation
    np.testing.assert_allclose([field.axis, saved.inner_radius_km, saved.support, *saved.upwind_variance],
                               [axis, geometry.inner_radius_km, geometry.support, *geometry.upwind_variance],
                               rtol=0., atol=1.e-10)
    ref.update(posterior_sha256=fingerprint, sites=len(data.xy), bounds=int(data.censored.sum()))
    return data, latitude, header, field, ref


def survey(case, data, latitude, header, field):
    score, logmass, blocks = proposals(data, latitude, field.continuation.mode)
    weight, _ = posterior(score)
    selected = rank(weight)
    arrays, details = match(data, field, header, selected, score)
    details["product_retained"] = float(weight[selected].sum())
    if blocks is None:
        details.update(point_checks(weight, selected, arrays["category"], field.weights))
    sizes = details["positive_slots"], details["full_labels"]
    arrays.update(ledger(logmass, arrays["category"], sizes, blocks, case))
    return arrays, details


def identity(case, name, input_sha, engine, signature):
    return dict(case=case, survey=name, input_sha256=input_sha, engine=engine, protocol=signature)


def run(root, packets, work, surveys):
    check_loaded(CANDIDATE)
    inputs, _ = source_checks()
    entries, locations = registry(root, inputs)
    require(surveys is None or (set(surveys) <= set(inputs) and len(set(surveys)) == len(surveys)),
            "Unexpected occupancy survey names")
    engine = setup_run(work, MODE)
    check_engine((work/"engine.json").read_bytes(), MODE)
    signature = protocol()
    for case, (name, expected) in enumerate(inputs.items()):
        if surveys is not None and name not in surveys:
            continue
        path, raw = work/(name+".json"), work/(name+".npz")
        key = identity(case, name, expected, engine, signature)
        if path.exists():
            prior = json.loads(path.read_text())
            require(prior["identity"] == key and prior["archive"] == digest(raw),
                    f"Wrong occupancy record for {name}")
            continue
        started = process_time()
        record = dict(identity=key)
        arrays = {}
        try:
            directory, metadata = locations[name]
            data, latitude, header, field, ref = original(root, packets, entries[name], expected, directory)
            record["reference"] = dict(**ref, metadata_sha256=metadata)
            arrays, record["details"] = survey(case, data, latitude, header, field)
        except (ArithmeticError, AssertionError, ValueError, np.linalg.LinAlgError) as exc:
            record["failure"] = f"{type(exc).__name__}: {exc}"
        require(protocol() == signature, "Occupancy source changed during calculation")
        np.savez_compressed(raw, **arrays)
        record["archive"] = digest(raw)
        write_json(path, record)
        print(f"{case+1}/29", name, record.get("failure", "complete"),
              "CPU s", round(process_time()-started, 2), flush=True)
    check_loaded(CANDIDATE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--packets", type=Path, help="Optional second checkout for the original posterior archives")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--surveys", nargs="+")
    args = parser.parse_args()
    run(args.root, args.packets or args.root, args.work, args.surveys)
