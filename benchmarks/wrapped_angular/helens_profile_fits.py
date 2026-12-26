"""Which new Mount St. Helens profiles explain the change in the principal map?

Use exact evidence subsets. Match locations by EvidenceID. The pointwise
median integral is a map summary, distinct from the coherent volume interval.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import BACKENDS, using_numerics
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.fitting import evidence_fingerprint, fit
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR, SCALES
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks
from .field_partition import integrate_medians, shells
from .helens_influence import HELENS, INPUT, LABELS, read_profile

OLD = "1ef2870a1110a0263d50587f681fba3b5b056bec16fd182a613bf0fbd6a0d445"


def profiles(path):
    data, keys, ids, lat = read_profile(path)
    oldpath = path.parents[1] / "replay/mount-st-helens-1980-durant-2009-fitting.csv"
    old, meta = read_observations(oldpath)
    original_keys = pd.read_csv(oldpath)["EvidenceID"].to_numpy()[old.row_ids - 2]
    core = ~data.reported_minimum & ~data.interval
    if (meta["input_sha256"] != OLD or len(np.unique(keys)) != len(data.xy)
            or evidence_fingerprint(data.subset(core)) != evidence_fingerprint(old)
            or not np.array_equal(keys[core], original_keys)):
        raise ValueError("Revised survey fails the common 180-site identity check")
    return data, keys, ids, lat


def scenarios():
    all_intervals = (1 << len(LABELS)) - 1
    yield "first", False, 0
    yield "minima", True, 0
    yield "intervals", False, all_intervals
    yield "revised", True, all_intervals
    yield "only-A1-added", False, 1
    yield "revised-without-A1", True, all_intervals - 1
    for bit, label in enumerate(LABELS):
        yield "intervals-without-" + label, False, all_intervals ^ (1 << bit)


def mask_for(data, ids, minima, mask):
    keep = ~data.interval & (minima | ~data.reported_minimum)
    keep[ids] = (mask & (1 << np.arange(len(ids)))) != 0
    return keep


def weights_by_scale(regional):
    totals = dict.fromkeys(SCALES, 0.)
    for group in regional.groups:
        totals[group.design[0]] += float(regional.weights[group.index].sum())
    np.testing.assert_allclose(sum(totals.values()), 1., atol=1.e-10)
    return {f"core_{int(scale)}km": val for scale, val in totals.items()}


def run_scenario(data, keep, keys, lat):
    selected = data.subset(keep)
    field, _, _, detail = fit(selected, lat)
    if detail["continuation"] != CROSSWIND_POLAR or detail["proposed"] != 225792:
        raise ValueError("Expected the complete proposal grid and polar continuation")
    domain = EarthDomain.wgs84(lat)
    edges, last = shells(domain, selected.xy)

    def medians(xy):
        return field.quantiles(xy, (.5,))

    history = integrate_medians(domain, selected.xy, medians)
    z = medians(np.vstack((np.zeros((1, 2)), data.xy)))[0]
    rows = [dict(id=key, fitted=bool(use), common=bool(core),
                 median_cm=float(np.exp(log_t)), log_median=float(log_t))
            for key, use, core, log_t in zip(
                keys, keep, ~data.reported_minimum & ~data.interval, z[1:], strict=True)]
    result = dict(n=int(keep.sum()), evidence=evidence_fingerprint(selected),
                  first_km=float(detail["inner_radius_km"]), last_km=last,
                  refined=detail["refined"], retained=detail["retained"],
                  proposal_mass_retained=detail["screen_mass_retained"],
                  posterior_checks_passed=numerical_checks(detail)["passed"],
                  vent_cm=float(np.exp(z[0])), **weights_by_scale(field.regional))
    for i, rule in enumerate(history):
        result[f"integral_{i}_km3"] = float(rule["total_km3"][0])
    latest = history[-1]
    result.update(outside_last=float(latest["outer_fraction"][0]),
                  fraction_change=float(latest["refinement"][0]),
                  map_refinement_passed=bool(latest["refinement"][0] < .01))
    annuli = [dict(order=rule["order"], bearings=rule["bearings"], phase=rule["phase"],
                   low_km=a, high_km=b, volume_km3=value)
              for rule in history for a, b, value in zip(
                  edges[:-1], edges[1:], rule["layers_km3"][:, 0], strict=True)]
    return dict(summary=result, locations=rows, annuli=annuli)


def checked_cache(folder, identity, calculate):
    """An interruption only loses the active fit. A changed experiment starts a fresh series."""
    def digest(row):
        return sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()

    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (digest(identity) + ".json")
    if path.exists():
        receipt = json.loads(path.read_text())
        if receipt["identity"] != identity or receipt["sha256"] != digest(receipt["data"]):
            raise ValueError(f"Invalid checkpoint at {path}")
        return receipt["data"]
    data = calculate()
    payload = json.dumps(dict(identity=identity, data=data, sha256=digest(data)), allow_nan=False)
    with NamedTemporaryFile("w", dir=folder, delete=False, encoding="utf-8") as tmp:
        tmp.write(payload)
    Path(tmp.name).replace(path)
    return data


def run(path, output, numerics):
    data, keys, ids, lat = profiles(path)
    rows, predictions, shells_by_case = [], [], []
    model = dict(engine=engine_sha256(), numerics=numerics, edition=HELENS,
                 code=sha256(b"".join(Path(__file__).with_name(f).read_bytes()
                                    for f in ("field_partition.py", "helens_profile_fits.py",
                                              "helens_influence.py"))).hexdigest())
    with using_numerics(numerics):
        for case, minima, mask in scenarios():
            keep = mask_for(data, ids, minima, mask)
            context = dict(case=case, include_minima=minima, mask=mask)
            item = checked_cache(output / "checkpoints", {**model, **context},
                                 lambda: run_scenario(data, keep, keys, lat))
            row = {**context, **item["summary"]}
            rows.append(row)
            predictions.extend(dict(case=case, **r) for r in item["locations"])
            shells_by_case.extend(dict(case=case, **r) for r in item["annuli"])
            print(case, row["n"], row["integral_1_km3"], row["vent_cm"], flush=True)
    for name, results in (("profile-fits", rows), ("profile-predictions", predictions),
                          ("profile-annuli", shells_by_case)):
        pd.DataFrame(results).to_csv(output / (name+".csv"), index=False, float_format="%.12g")
    (output / "profile-engine.json").write_text(json.dumps(model, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=INPUT)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--numerics", choices=tuple(BACKENDS), default="reference")
    args = cli.parse_args()
    run(args.input, args.output, args.numerics)
