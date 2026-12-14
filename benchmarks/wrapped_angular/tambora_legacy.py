"""Controlled effects of coordinate transcription and assigned proxies in the supplied points.

See data/audits/tambora-1815/legacy/PLAN.md. This deliberately retains flawed
point treatments in the reference arms. No candidate is an adopted edition.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks import tambora_archive as audit
from src.Laea import make_laea_transform
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import BACKENDS, using_numerics
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.fitting import evidence_fingerprint, fit
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR, directional_support
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks
from . import field_partition, helens_profile_fits

PLAN = audit.AUDIT / "legacy/PLAN.md"
BASELINE = 118.90931282709525
FACTORS = ("coordinates", "ternate", "dust", "historical")
EXTRA = (32, 288, 0.875)


@dataclass(frozen=True)
class Survey:
    name: str
    change_167: bool
    change_tyro: bool
    drop_ternate: bool
    drop_dust: bool
    drop_historical: bool
    marine: str = "compiled"

    def include(self, name):
        if self.drop_ternate and name == "Ternate":
            return False
        if self.drop_dust and name in {"Banda Island", "Brunei", "Bengkulu"}:
            return False
        if self.drop_historical and name in {"Foot of Tambora", "Jakarta"}:
            return False
        if self.marine == "omit" and name in audit.WIRE:
            return False
        return not (self.marine == "wire_no180" and name == "180")

    def locate(self, row, marine):
        name = row["location"]
        coords = (float(row["supplied_lon"]), float(row["supplied_lat"]))
        if name in audit.WIRE and self.marine in {"wire", "start", "end", "wire_no180"}:
            part = self.marine.split("_")[0]
            return tuple(float(marine[name][f"{part}_{axis}"]) for axis in ("lon", "lat"))
        if (self.change_167 and name == "167") or (self.change_tyro and name == "T84-27"):
            return float(row["compiled_lon"]), float(row["compiled_lat"])
        return coords


def designs():
    for i in range(16):
        both, ternate, dust, historical = [bool(i & (1 << k)) for k in range(4)]
        yield Survey(f"factorial-{i:02d}", both, both, ternate, dust, historical)
    for reduced in (False, True):
        label = "reduced" if reduced else "original"
        for name, first in (("167", True), ("T84-27", False)):
            yield Survey(f"{label}-{name}", first, not first, reduced, reduced, reduced)
    for marine in ("wire", "start", "end", "wire_no180", "omit"):
        yield Survey("snellius-" + marine, True, True, True, True, True, marine)


def surveys():
    audit.verify_inputs()
    if audit.digest(PLAN) != "f793c0a9db84baeb3049a8f6ded77678b7f5ad7ecf06d18ee265859f64f1ca6c":
        raise ValueError("The registered design has changed")
    tables = audit.build()
    source = {r["supplied_line"]: r for r in tables["supplied-crosswalk.csv"] if r["supplied_line"]}
    marine = {r["station"]: r for r in tables["snellius.csv"]}
    data, meta = read_observations(audit.INPUT)
    if (
        meta["ignored_pseudo_rows"] != [28, 29]
        or sorted(data.row_ids) != list(range(2, 28))
        or np.any(data.censored | data.reported_minimum)
    ):
        raise ValueError("Expected 26 supplied points, excluding both pseudo rows")
    projection = make_laea_transform(*audit.VENT)[0]
    for s in designs():
        positions = []
        for line in data.row_ids:
            r = source[line]
            lon, lat = s.locate(r, marine)
            positions.append(
                dict(
                    survey=s.name,
                    line=int(line),
                    location=r["location"],
                    lon=lon,
                    lat=lat,
                    cm=float(r["supplied_cm"]),
                    included=s.include(r["location"]),
                )
            )
        keep = np.asarray([r["included"] for r in positions])
        if not all(r["included"] in (True, False) for r in positions):
            raise ValueError("Unknown inclusion")
        observations = data.subset(keep)
        coords = np.array([(r["lon"], r["lat"]) for r in positions])[keep]
        observations.xy = np.column_stack(projection.transform(*coords.T))
        if s.name == "factorial-00":
            np.testing.assert_array_equal(observations.xy, data.xy)
        yield s.name, observations.canonical(), positions


def profile(selected):
    lat = audit.VENT[1]
    domain = EarthDomain.wgs84(lat)
    scale = domain.axis_scale
    field, _, _, detail = fit(selected, lat)
    if (
        directional_support(selected.xy * [1.0 / scale, scale]) != 0
        or detail["continuation"] != CROSSWIND_POLAR
        or detail["proposed"] != 225792
    ):
        raise ValueError("Unexpected support, continuation or proposal grid")

    def med(xy):
        return field.quantiles(xy, (0.5,))

    rules = field_partition.integrate_medians(domain, selected.xy, med)
    if rules[-1]["refinement"][0] > 0.01:
        rules.append(field_partition.integrate_medians(domain, selected.xy, med, (RULES[-1], EXTRA))[-1])
    latest = rules[-1]
    _, last = field_partition.shells(domain, selected.xy)
    return dict(
        n=len(selected.xy),
        first_km=detail["inner_radius_km"],
        last_km=last,
        proposed=detail["proposed"],
        refined=detail["refined"],
        retained=detail["retained"],
        posterior_checks=numerical_checks(detail)["passed"],
        retained_mass=detail["screen_mass_retained"],
        vent_cm=float(np.exp(med(np.zeros((1, 2)))[0, 0])),
        **helens_profile_fits.weights_by_scale(field.regional),
        coarse_km3=float(rules[0]["total_km3"][0]),
        standard_km3=float(rules[1]["total_km3"][0]),
        final_bearings=latest["bearings"],
        volume_km3=float(latest["total_km3"][0]),
        beyond_km3=float(latest["outer_km3"][0]),
        beyond_fraction=float(latest["outer_fraction"][0]),
        refinement=float(latest["refinement"][0]),
        passed=bool(latest["refinement"][0] <= 0.01),
    )


def run(output, numerics):
    code = [
        Path(__file__),
        Path(audit.__file__),
        Path(field_partition.__file__),
        Path(helens_profile_fits.__file__),
    ]
    identity = dict(
        engine=engine_sha256(),
        numerics=numerics,
        legacy=audit.OLD,
        plan=audit.digest(PLAN),
        code={f.name: audit.digest(f) for f in code},
        sources=audit.HASHES,
    )
    totals, records = [], []
    with using_numerics(numerics):
        for name, data, positions in surveys():
            key = dict(survey=name, evidence=evidence_fingerprint(data))
            value = helens_profile_fits.checked_cache(
                output / "checkpoints", {**identity, **key}, lambda: profile(data)
            )
            totals.append({**key, **value})
            records.extend(positions)
            print(
                name, value["n"], value["volume_km3"], value["posterior_checks"], value["passed"], flush=True
            )
            if name == "factorial-00":
                np.testing.assert_allclose(value["standard_km3"], BASELINE, rtol=2.0e-7, atol=0.0)
    for filename, table in (("surveys", totals), ("conditions", records)):
        pd.DataFrame(table).to_csv(output / (filename + ".csv"), index=False, float_format="%.12g")
    (output / "experiment.json").write_text(json.dumps(identity, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--numerics", choices=tuple(BACKENDS), default="accelerated")
    args = p.parse_args()
    run(args.output, args.numerics)
