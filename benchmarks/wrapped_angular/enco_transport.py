"""Check conditional volume moments under both proposed transport adjustments.

These calculations only need the fitted posterior. They neither construct new
isopach grids nor replace principal estimates. Pass --packets to validate
already fitted candidates instead of rerunning their all-site fits.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import NORMALIZED_TRANSPORT, TAPERED_ADVECTION
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from .enco_tail import archived, cases, summarize, tangent


CASES = (
    "mocho-enco", "sakurajima-bunmei", "mocho-pirehueico", "sakurajima-anei",
    "vesuvius-pollena-472", "hudson-1991", "el-chichon-1982",
)
MODES = (NORMALIZED_TRANSPORT, TAPERED_ADVECTION)


def probe(record, mode, packet=None, *, rules=RULES):
    """Switch only the transport rule. The full fitting row list must match."""
    data, meta = audited_data(record["path"])
    folder = record["folder"]
    report = json.loads((folder / "report.json").read_text())
    if report["input_sha256"] != meta["input_sha256"] or report["vent_lonlat"] != meta["vent_lonlat"]:
        raise ValueError("The probe requires the same inputs and source location as the archive")
    latitude = meta["vent_lonlat"][1]
    domain = EarthDomain.wgs84(latitude)
    raw = (folder / "earth-integrals.json").read_bytes()
    if sha256(raw).hexdigest() != report["artifacts_sha256"]["earth-integrals.json"]:
        raise ValueError("The archive integral changed")
    edges = json.loads(raw)["annulus_edges_km"]
    if packet is None:
        deposit, _, _, diagnostics = fit(data, latitude, continuation=mode)
        regional = deposit.regional
    else:
        regional, _, new_edges, candidate, _ = archived(packet)
        if candidate["input_sha256"] != meta["input_sha256"] or candidate["vent_lonlat"] != meta["vent_lonlat"]:
            raise ValueError("Candidate posterior has a different input or vent")
        np.testing.assert_allclose(new_edges, edges)
        diagnostics = candidate["fit"]
    if regional.continuation.mode != mode:
        raise ValueError("Unexpected transport family")
    np.testing.assert_array_equal(diagnostics["training_rows"], report["fit"]["training_rows"])
    thresholds = {"1e4": 1.e4, "1e6": 1.e6, "planet": 4*np.pi/3*domain.authalic_radius_km**3}
    for rule in rules:
        comp = tangent(regional, domain, edges, rule)
        yield dict(slug=record["slug"], mode=mode, input_sha256=meta["input_sha256"],
                   components=len(comp), fit_passed=numerical_checks(diagnostics)["passed"],
                   radial_order=rule[0], bearings=rule[1], phase=rule[2], **summarize(comp, thresholds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--packets", type=Path, help="Candidate folders arranged as MODE/SLUG")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--mode", choices=MODES, action="append")
    args = parser.parse_args()
    records = cases(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for slug in args.case or CASES:
        for mode in args.mode or MODES:
            packet = args.packets / mode / slug if args.packets else None
            summary.extend(probe(records[slug], mode, packet))
            print(slug, mode, summary[-1]["expectation_km3"], flush=True)
            pd.DataFrame(summary).to_csv(args.output / "candidate-tails.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
