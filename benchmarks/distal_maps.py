"""Reconstruct the missing training-only median maps for the 35 archived distal splits."""

import argparse
import csv
import io
import json
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.packet import MapView
from src.empirical_isopach.models.wrapped_angular.report import digest, engine_sha256, numerical_checks
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from src.empirical_isopach.visualization.deposit_field import read_grid, sample_field, write_map_grid

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "comparisons/distal-tails"
NOVARUPTA = "novarupta-1912"
ENGINE = "6aa38834e898f125e9d373b9a7b13b995472c4d0d5d2625573f7e304bc316abb"


CATALOGUE = "c897c1c606a274b4754ac311099af2300491dc23092285040a232805bde9a867"
# Freeze membership independently of the experiment outputs at 24e9d953.
DISTAL_CASES = frozenset("""
aira-osumi aniakchak-1931-t1 askja-1875 aso-4 b-tm calbuco-2015 campanian-ignimbrite
cordon-caulle-2011 el-chichon-1982 fuji-1707 hudson-1991 hunga-2022 ilopango-tbj kikai-akahoya
laacher-see mazama minoan mocho-enco mocho-huilo mocho-neltume mocho-pirehueico
mount-st-helens-1980 novarupta-1912 pinatubo-1991-layer-c sakurajima-anei sakurajima-bunmei
sakurajima-satsuma shikotsu-1 tajogaite-2021 tambora taupo-232 toya veidivotn-1477
vesuvius-pollena-472 ytt
""".split())


def study_roster():
    """Permit new catalogue rows only if the original CSV is recoverable byte for byte."""
    with io.StringIO(subprocess.check_output(
            ["git", "show", "28e0cbbea61bfec63c531d5b7d2e333d393e1e1f:comparisons/wrapped-volumes.csv"],
            cwd=ROOT, text=True)) as stream:
        reader = csv.DictReader(stream)
        original = io.StringIO(newline="")
        writer = csv.DictWriter(original, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        cases = {}
        for row in reader:
            if row["eruption"] in DISTAL_CASES:
                cases[row["eruption"]] = row["input_sha256"]
                writer.writerow(row)
    if len(cases) != 35 or sha256(original.getvalue().encode()).hexdigest() != CATALOGUE:
        raise ValueError("Use the catalogue identified in comparisons/distal-tails/PLAN.md")
    return cases


def roster():
    if engine_sha256() != ENGINE:
        raise ValueError("Use the model identified in comparisons/distal-tails/PLAN.md")
    return study_roster()


def grid_path(destination, slug, block):
    return destination / (f"{slug}.npz" if block is None else f"{slug}-geographic-{block}.npz")


def fold(slug, expected, block=None):
    path = next(r["path"] for r in datasets() if r["slug"] == slug)
    data, meta = audited_data(path)
    folder = ROOT / "eruptions" / slug / "results/wrapped-angular-covariance"
    report = json.loads((folder / "report.json").read_bytes())
    if meta["input_sha256"] != expected or report["input_sha256"] != expected:
        raise ValueError(f"Wrong input for {slug}")
    for name in ("partitions.json", "heldout.csv.gz"):
        if digest(folder / name) != report["artifacts_sha256"][name]:
            raise ValueError(f"Unverified {slug} {name}")
    design, index = ("distal", 0) if block is None else ("geographic", block)
    receipt = json.loads((folder / "partitions.json").read_bytes())[f"{design}-{index}"]
    train, test = next((tr, te) for k, tr, te in partitions(data, meta, path, design) if k == index)
    if (train.row_ids.tolist() != receipt["train"] or test.row_ids.tolist() != receipt["test"]
            or set(map(tuple, train.xy)) & set(map(tuple, test.xy))):
        raise ValueError(f"Fold membership changed or shared locations in {slug}")
    identity = dict(engine=ENGINE, slug=slug, train=receipt["train"], test=receipt["test"],
                    partitions_sha256=report["artifacts_sha256"]["partitions.json"])
    archived = pd.read_csv(folder / "heldout.csv.gz")
    archived = archived[(archived.design == design) & (archived.fold == index)].set_index("row_id")
    if sorted(archived.index) != sorted(receipt["test"]):
        raise ValueError(f"Missing archived targets for {slug}")
    native = np.log(archived.loc[test.row_ids, "primary_median_cm"].to_numpy())
    return meta, train, test, identity, native


def reconstruct(destination, slug, expected, block=None):
    path = grid_path(destination, slug, block)
    if path.exists():
        raise FileExistsError(path)
    meta, train, test, identity, _ = fold(slug, expected, block)
    latitude = meta["vent_lonlat"][1]
    with using_numerics("accelerated"):
        deposit, _, _, diag = fit(train, latitude)
        if diag["training_rows"] != identity["train"] or deposit.numerical_backend != "accelerated":
            raise ValueError("Wrong training fit")
        field = sample_field(MapView(deposit, latitude), train, latitude)
        native = deposit.quantiles(test.xy, (0.5,))[0]
    receipt = dict(identity=identity, diagnostics=numerical_checks(diag),
                   mode=deposit.regional.continuation.mode, native=native.tolist())
    destination.mkdir(parents=True, exist_ok=True)
    write_map_grid(path, field, meta, receipt)
    print(slug, receipt["diagnostics"], flush=True)


def recover(destination, slug, expected, block=None):
    _, train, test, identity, archived = fold(slug, expected, block)
    path = grid_path(destination, slug, block)
    with np.load(path, allow_pickle=False) as packet:
        receipt = json.loads(str(packet["sources_json"]))
        if receipt["identity"] != identity or str(packet["input_sha256"]) != expected:
            raise ValueError(f"Wrong training map for {slug}")
    field = read_grid(path)
    native = np.asarray(receipt["native"])
    if (native.shape != archived.shape or field.log10_cm.shape != (193, 240)
            or not np.isfinite(field.log10_cm).all() or not np.isfinite(native - archived).all()):
        raise ValueError(f"Invalid grid or site predictions for {slug}")
    return train, test, field, native, receipt, float(np.max(np.abs(native - archived)))


def main():
    cases = roster()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--only", nargs="+", choices=cases)
    selection.add_argument("--geographic", nargs="+", type=int, choices=range(4),
                           help="Additional Novarupta blocks instead of distal maps")
    args = parser.parse_args()
    if args.geographic:
        for block in args.geographic:
            reconstruct(args.destination, NOVARUPTA, cases[NOVARUPTA], block)
        return
    for slug in args.only or cases:
        reconstruct(args.destination, slug, cases[slug])


if __name__ == "__main__":
    main()
