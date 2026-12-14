"""Replay continuous-sector probability bounds for the fixed 29-survey archive."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    NORMALIZED_TRANSPORT, SHAPES, TAPERED_ADVECTION,
)
from .enco_screen import condition_all
from .enco_tail import archived, cases
from .sector_probability import CANDIDATES, best_bounds

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "comparisons/wrapped-angular-covariance/enco-tail/posterior-tails.csv"
FOCUS = ("mocho-enco", "vesuvius-pollena-472")
KEYS = ("1e4", "1e6", "planet")


def report_bounds(slug, reg, domain, cells, stage, input_hash):
    levels = [1.e4, 1.e6, 4.*np.pi/3. * domain.authalic_radius_km**3]
    smallest = min(float(np.linalg.eigvalsh(g.covariance).min()) for g in reg.groups)
    asymmetry = max(np.max(np.abs(g.covariance-g.covariance.T)) for g in reg.groups)
    if smallest < 0. or asymmetry > 1.e-11:
        raise ValueError(f"Indefinite or asymmetric coefficient covariance at {slug}")
    result, best, winner = best_bounds(reg, levels, cells=cells)
    key = dict(slug=slug, posterior=stage, mode=reg.continuation.mode, cells=cells)
    record = dict(**key, input_sha256=input_hash, components=len(reg.weights),
                  minimum_eigenvalue=smallest, maximum_asymmetry=asymmetry,
                  sectors=sum(r0 >= reg.continuation.inner_radius_km for r0, _, _ in CANDIDATES),
                  **{f"probability_floor_{k}": value for k, value in zip(KEYS, result, strict=True)})
    if record["sectors"] == 0:
        raise ValueError(f"No candidate sector wholly outside the inner radius for {slug}")
    contributions = []
    if slug in FOCUS:
        # Decompose each bound by the sector providing the largest lower bound.
        # This is not a spatial partition of any realization.
        for j, level in enumerate(KEYS):
            for choice, (start, end, half_angle) in enumerate(CANDIDATES):
                selected = np.flatnonzero(winner[:, j] == choice)
                if not len(selected):
                    continue
                mass = reg.weights[selected] / reg.weights.sum()
                term = mass * best[selected, j]
                if not term.sum() > 0.:
                    continue
                idx = int(selected[np.argmax(term)])
                group = next(g for g in reg.groups if idx in g.index)
                shape, = group.shape[group.index == idx]
                reach, e, theta = SHAPES[shape % len(SHAPES)]
                contributions.append(dict(
                    **key, level=level, start_km=start, end_km=end, half_degrees=half_angle,
                    contribution=term.sum(), largest_term=term.max(),
                    largest_component=idx, scale_km=group.design[0], reach_km=reach,
                    eccentricity=e, bearing_deg=np.rad2deg(theta),
                ))
    return record, contributions


def calculate(root, output, stage):
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        expected = {row["slug"]: row for row in csv.DictReader(stream)}
    inventory = cases(root)
    if inventory.keys() != expected.keys():
        raise ValueError("Supply the original 29-case registry")
    rows, detail = [], []
    output.mkdir(parents=True, exist_ok=True)
    for slug in sorted(inventory if stage == "retained" else FOCUS):
        entry = inventory[slug]
        packet, earth, _, report, _ = archived(entry["folder"])
        ref = expected[slug]
        if (sha256(entry["path"].read_bytes()).hexdigest() != ref["input_sha256"]
                or report["input_sha256"] != ref["input_sha256"]
                or report["artifacts_sha256"]["posterior.npz"] != ref["posterior_sha256"]
                or report["observation_model"] != "all-site"):
            raise ValueError(f"Unmatched evidence at {slug}")
        modes = [packet.continuation.mode]
        if stage == "full" and slug == "mocho-enco":
            modes.extend([NORMALIZED_TRANSPORT, TAPERED_ADVECTION])
        for mode in modes:
            reg = packet
            if stage == "full":
                data, _ = read_observations(entry["path"])
                reg, _ = condition_all(data, earth, mode)
            if stage == "retained":
                counts = [128, 1024, 4096] if slug in FOCUS else [128, 1024]
            else:
                counts = [4096]
            for n in counts:
                row, contributions = report_bounds(slug, reg, earth, n, stage, ref["input_sha256"])
                rows.append(row)
                detail.extend(contributions)
                print(slug, stage, mode, n, row["probability_floor_planet"], flush=True)
    for suffix, records in (("", rows), ("-contributions", detail)):
        pd.DataFrame(records).to_csv(output / f"{stage}{suffix}.csv", index=False,
                                     float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retained", "full"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    calculate(opts.root, opts.output, opts.stage)
