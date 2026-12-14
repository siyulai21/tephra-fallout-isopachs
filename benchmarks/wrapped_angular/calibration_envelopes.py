"""Check first-stage screening loss on distinct sites by bounded, tilted event simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .calibration_blocks import load
from .calibration_checkpoint import check_engine
from .calibration_design import LATITUDE, MODES
from .calibration_inputs import read
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, survey_hash, version_record, write_json
from .calibration_selection import EPS, posterior, selection
from .calibration_tilt import ANCHORS, panels, simulate
from .enco_draws import chernoff_interval

PLAN = STUDY / "screen/TILT.md"
PLAN_SHA256 = "fbd94a09007be4c8f943cee01b7d00858f7125454e76c18f63b36492d21cea5b"
CASES = ("mocho-huilo", "sakurajima-satsuma", "single", "fork", "secondary", "diffuse")
TRIALS = 32768
LIMIT = np.log(2*2*len(CASES)/.05)
SEED = 539219
MODE = MODES[0]


def surveys(root):
    reference = pd.read_csv(STUDY / "screen/results.csv")
    records = json.loads((root / "data/datasets.json").read_text())["datasets"]
    for name in CASES[:2]:
        [row] = [r for r in records if r["slug"] == name]
        _, data, meta, _, _, _, report = load(root, row)
        [exact] = reference[(reference.survey == name) & (reference.requested == MODE)].to_dict("records")
        require(exact["input_sha256"] == report["input_sha256"], "Different bivariate survey")
        yield name, data, meta["vent_lonlat"][1], exact
    trials, _, _ = read(STUDY / "synthetic/inputs.npz")
    for name, shape, seed, arm, data in trials:
        if seed == 72437 and arm == "inspected":
            require(len(data.xy) == len(np.unique(data.xy, axis=0)), "Repeated synthetic station")
            yield shape, data, LATITUDE, None


def sample(blocks, logmass, selected, case, stratum, seed=SEED):
    """Stratify only within the chosen side of the original decision."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, case, stratum])))
    subset = np.flatnonzero(selected)
    weights, _ = posterior(logmass[subset])
    cdf = weights.cumsum()
    np.testing.assert_allclose(cdf[-1], 1., atol=1.e-11, rtol=0.)
    u = (np.arange(TRIALS) + rng.random(TRIALS))/TRIALS
    idx = subset[np.searchsorted(cdf, u).clip(max=len(cdf)-1)]
    result = np.full(len(idx), np.nan)
    size = len(blocks[0].a)
    for j, panel in enumerate(blocks):
        hit = np.flatnonzero(idx//size == j)
        if len(hit):
            uniforms = rng.random((len(hit), len(panel.r)))
            result[hit] = simulate(panel, idx[hit] % size, uniforms)
    require(np.isfinite(result).all() and result.max() <= 0., "Invalid bounded sampler output")
    return idx.astype(np.int32), result


def classify(lower, upper, threshold):
    if lower > threshold:
        return "above"
    return "below" if upper < threshold else "unresolved"


def loss_estimates(fractions, logs, limit=LIMIT):
    """Bound both unknown masses and combine opposite corners. Common normalizations cancel."""
    require(logs.shape == (2, TRIALS) and np.isfinite(logs).all() and logs.max() <= 0.,
            "Expected log ratios in both strata")
    ratios = np.exp(logs)
    means = ratios.mean(axis=1)
    ranges = [chernoff_interval(a.sum(), len(a), limit) for a in ratios]
    mass = fractions*means
    lower, upper = np.asarray(ranges).T*fractions
    require(np.all(upper > 0.), "Unresolved stratum normalization")
    if mass.sum() == 0.:
        # Underflow in both mean ratios leaves a vacuous [0, 1] range and
        # forces selection of every component. Retain the log-scale estimate.
        mass, _ = posterior(np.log(fractions) + logsumexp(logs, axis=1))
    low = lower[1]/(upper[0]+lower[1])
    high = upper[1]/(lower[0]+upper[1])
    details = {}
    for j, label in enumerate(("kept", "omitted")):
        details.update({f"{label}_acceptance": means[j], f"{label}_largest_ratio": ratios[j].max(),
                        f"{label}_ratio_lower": ranges[j][0], f"{label}_ratio_upper": ranges[j][1]})
    return dict(
        estimated_loss=mass[1]/mass.sum(), lower_loss=low, upper_loss=high,
        nominal=classify(low, high, EPS), numerical=classify(low, high, 2*EPS),
        mass_lower=lower.sum(), mass_upper=upper.sum(), **details,
    )


def prefix(weights, lower):
    """Smallest prefix above the production minimum meeting the total evidence bound."""
    ordered = np.sort(weights)[::-1]
    outside = np.r_[ordered[::-1].cumsum()[::-1], 0.]
    count = len(ordered)
    if lower > 0.:
        count = min(count, max(96, int(np.flatnonzero(outside <= EPS*lower)[0])))
    return dict(envelope_selected=count, outside_fraction=outside[count],
                previous_outside=outside[count-1])


def evaluate(case, name, data, latitude, control, *, seed=SEED, limit=LIMIT):
    data = data.canonical()
    pieces = list(panels(data, latitude, MODE))
    point, product, individual, blocks, modes = zip(*pieces, strict=True)
    [effective] = set(modes)
    a = np.concatenate(point)
    rule = selection(a, np.vstack(individual), production=np.concatenate(product))
    original, _ = posterior(rule.score)
    choices = np.bincount(np.concatenate([b.choice for b in blocks]), minlength=len(ANCHORS))
    logmass = a + np.concatenate([b.log_upper for b in blocks])
    weights, total = posterior(logmass)
    strata = (rule.screen, ~rule.screen)
    fractions = np.array([weights[s].sum() for s in strata])
    draws = [sample(blocks, logmass, s, case, j, seed) for j, s in enumerate(strata)]
    arrays = dict(component=np.stack([x[0] for x in draws]), log_ratio=np.stack([x[1] for x in draws]))
    outcome = loss_estimates(fractions, arrays["log_ratio"], limit)
    record = dict(
        survey=name, survey_sha256=survey_hash(data), effective=effective, sites=len(data.xy),
        upper=int((data.censored & ~data.interval).sum()), intervals=int(data.interval.sum()),
        proposed=len(a), selected=int(rule.screen.sum()), screen_loss=original[~rule.screen].sum(),
        marginal_bound_selected=int(rule.alternative.sum()), log_envelope=total-logsumexp(a),
        kept_fraction=fractions[0], omitted_fraction=fractions[1], **outcome,
        **prefix(weights, outcome["mass_lower"]), **dict(zip(ANCHORS, choices, strict=True)),
    )
    if control is not None:
        require(record["selected"] == control["screen_selected"] and effective == control["effective"],
                "Different archived screening rule")
        np.testing.assert_allclose(record["screen_loss"], control["screen_loss"], rtol=1e-9)
        exact = control["actual_loss"]
        matched = outcome["lower_loss"] <= exact <= outcome["upper_loss"]
        record.update(control_loss=exact, control_in_range=bool(matched))
    return record, arrays


def experiment(root, output):
    require(digest(PLAN) == PLAN_SHA256, "Pilot plan changed")
    output.mkdir(parents=True, exist_ok=True)
    records, files = [], {}
    for i, (name, data, latitude, control) in enumerate(surveys(root)):
        require(name == CASES[i], "Different trial order")
        print("Simulating", name, flush=True)
        row, values = evaluate(i, name, data, latitude, control)
        path = output / f"{name}.npz"
        np.savez_compressed(path, **values)
        files[path.name] = digest(path)
        records.append(row)
    path = output / "summary.csv"
    pd.DataFrame(records).to_csv(path, index=False, float_format="%.16g", lineterminator="\n")
    files[path.name] = digest(path)
    write_json(output / "receipt.json", dict(plan_sha256=digest(PLAN), engine=version_record(MODE),
                                             files=files, seed=SEED, draws=TRIALS))


def check_simulation(row, data, limit=LIMIT):
    indices = data["component"]
    require(indices.shape == (2, TRIALS) and np.all(np.diff(indices, axis=1) >= 0)
            and indices.min() >= 0 and indices.max() < row.proposed
            and not len(np.intersect1d(*indices)), "Invalid simulated component assignments")
    fractions = np.array([row.kept_fraction, row.omitted_fraction])
    np.testing.assert_allclose(fractions.sum(), 1., atol=1e-11, rtol=0.)
    for key, value in loss_estimates(fractions, data["log_ratio"], limit).items():
        if isinstance(value, str):
            require(getattr(row, key) == value, "Different threshold status")
        else:
            np.testing.assert_allclose(getattr(row, key), value, rtol=1e-10, atol=1e-13)
    require(row.outside_fraction <= row.mass_lower*EPS + 1.e-14 and
            (row.envelope_selected == 96 or row.previous_outside >= row.mass_lower*EPS - 1.e-14),
            "Envelope prefix violates the bound or uses unnecessary components")


def verify(output):
    receipt = json.loads((output / "receipt.json").read_text())
    check_engine(json.dumps(receipt["engine"]), MODE)
    artifacts = ["summary.csv", *(f"{name}.npz" for name in CASES)]
    require(receipt["plan_sha256"] == digest(PLAN) == PLAN_SHA256
            and receipt["seed"] == SEED and receipt["draws"] == TRIALS
            and receipt["files"] == {key: digest(output / key) for key in artifacts}, "Different envelopes")
    table = pd.read_csv(output / "summary.csv")
    reference = pd.read_csv(STUDY / "screen/results.csv")
    require(list(table.survey) == list(CASES), "Different survey list")
    for row in table.itertuples():
        with np.load(output / f"{row.survey}.npz", allow_pickle=False) as data:
            check_simulation(row, data)
            if row.survey in CASES[:2]:
                [exact] = reference[(reference.survey == row.survey) & (reference.requested == MODE)].itertuples()
                require(row.selected == exact.screen_selected and row.effective == exact.effective,
                        "Different archived pilot mode or count")
                np.testing.assert_allclose(row.control_loss, exact.actual_loss, rtol=1e-11)
                require(row.control_in_range and row.lower_loss <= row.control_loss <= row.upper_loss,
                        "Known bivariate loss outside the simultaneous range")
    print(f"Replayed {len(table)} screens with {2*len(table)*TRIALS} bounded draws")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        if not args.root:
            parser.error("--root is required for fresh simulation")
        experiment(args.root, args.output)
    verify(args.output)
