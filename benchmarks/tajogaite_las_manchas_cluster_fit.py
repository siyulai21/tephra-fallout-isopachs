"""Reconstruct grouped and individually omitted predictions on the frozen LM masks.

Use the original 8d94fc05 engine, no new integration. Checkpoint once per
distinct training design. Verify compact predictions on an ordinary checkout.
"""
from __future__ import annotations

import argparse
from math import exp, isfinite, log
import json
from pathlib import Path
from statistics import mean, median
import time

import numpy as np
from scipy.special import log_ndtr, logsumexp

from benchmarks import tajogaite_las_manchas as lm
from benchmarks import tajogaite_las_manchas_cluster as design
from benchmarks import tajogaite_las_manchas_fit as earlier
from benchmarks import tajogaite_las_manchas_residual as residual


PROTOCOL = "862ce05d0fdc9264a30b3975287ff9d4e88750bb0a7c8973c52d2aff8937b027"
DESIGN = "ec4248563713f8859f76e6fa67f10067a3b98458e2bea8f9842826c36e9aa3e9"
OMITTED = "c65473a7230007f4de221ddc820ecb935ed5b355a9014f7232533806252aacea"
PLANS = tuple(p for p in design.PLANS if p not in design.ALIAS)
SETTINGS = ("individual", *(p for p in design.GROUPED if p in PLANS))
DEFINITIONS = ("primary", "primary_plus_local", "repeat_preserved_bed", "fresh_independent_residual")
QUANTILES = (.025, .25, .50, .75, .975)
PREDICTIONS = "predictions.json"
SUMMARY = "summary.csv"
PAIRED = "paired.csv"


def prepare(check_engine=False):
    # The fit receipt retains PROTOCOL. Only the historical CSV link moved.
    earlier.check_digest(design.DEST/"PROTOCOL.md", "43d872bd364f21ca612cc3f6ef962d688e61751d8e12c1f9e35ba0e3bb0725a6")
    earlier.check_digest(design.DEST/"design.json", DESIGN)
    earlier.check_digest(lm.DEST/"posthoc.json", OMITTED)
    if check_engine:
        earlier.prepare()
    if design.ENGINE != earlier.ENGINE:
        raise ValueError("Changed reference engine")
    fits, target = design.run()
    metadata = json.loads((design.DEST/"design.json").read_bytes())
    for alias, name in design.ALIAS.items():
        if fits[alias] != fits[name]:
            raise ValueError("Cannot reuse unequal fitting tables")
    return fits, target, metadata


def names(bundle):
    keys = [design.TARGETS[int(i)-2] for i in bundle.row_ids]
    if sorted(keys) != sorted(design.TARGETS) or bundle.censored.any() or bundle.reported_minimum.any():
        raise ValueError("Single-response targets changed")
    return keys


def targets(plan, bundle):
    keys = names(bundle)
    take = [i for i, k in enumerate(keys) if design.scope(plan, k) != "unscored"]
    return [keys[i] for i in take], bundle.subset(take)


def moments(law, y):
    """Direct scalar checks of mixture probabilities, quantiles and log-density."""
    mu, var = law.means[:, 0], law.variances[:, 0]
    z = (y-mu) / np.sqrt(var)
    w = law.weights
    mean_log = float(w @ mu)
    sd_log = float(np.sqrt(w @ (var + (mu-mean_log)**2)))
    log_density = float(logsumexp(np.log(w) - .5*(np.log(2.*np.pi*var)+z*z)))
    prob = float(np.exp(logsumexp(np.log(w)+log_ndtr(z))))
    quantiles = [exp(float(law.quantile(p)[0])) for p in QUANTILES]
    return dict(quantiles_cm=quantiles, mean_log_cm=mean_log, sd_log_cm=sd_log,
                standardized_log_residual=(y-mean_log)/sd_log,
                log_observed_over_median=y-log(quantiles[2]), cdf=prob,
                log_density_per_log_cm=log_density)


def one_target(posterior, target, site, i, plan, scores):
    """An explicit Gaussian solve checks the routine forecast at each target."""
    query = target.xy[i:i+1]
    laws, info = residual.components(posterior, query, None)
    y = float(target.log_value[i])
    results = {key: moments(law, y) for key, law in laws.items()}
    if tuple(results) != DEFINITIONS or info["fixed_component_log_response"] is not None:
        raise ValueError("Unexpected law or derivative")
    field, repeat = results["primary"], results["repeat_preserved_bed"]
    np.testing.assert_allclose(
        [field["quantiles_cm"][2], repeat["quantiles_cm"][2], repeat["log_density_per_log_cm"], repeat["cdf"]],
        [scores[key][i] for key in ("primary_median_cm", "bed_median_cm", "log_score", "cdf")],
        rtol=1.e-9, atol=1.e-8)
    if plan == "one-LM" and site == "LM":
        control = json.loads((lm.DEST/"posthoc.json").read_bytes())["scenarios"]["omit"]["laws"]
        for key, law in results.items():
            previous = control[key]
            for prop in ("quantiles_cm", "mean_log_cm", "sd_log_cm", "log_density_per_log_cm"):
                np.testing.assert_allclose(law[prop], previous[prop], rtol=1.e-9, atol=1.e-8)
            np.testing.assert_allclose(law["cdf"], 1.-previous["prob_ge_100cm"], atol=1.e-10)
    return dict(scope=design.scope(plan, site), observed_cm=round(exp(y), 8), laws=results,
                comparison_errors=info["comparison_errors"]), info["posterior_mass"]


def diagnostic_passed(n):
    return (n["passed"] and n["screen_retained"] >= .99998 and n["max_ep_residual"] < 3.e-6
            and n["log_evidence_scramble_range"] < .1 and n["min_relative_ess"] >= .1)


def verify_law(law, observed):
    q = law["quantiles_cm"]
    if (len(q) != 5 or not all(isfinite(x) for x in q) or min(q) <= 0 or sorted(q) != q or
            law["sd_log_cm"] <= 0 or not 0. <= law["cdf"] <= 1. or
            not isfinite(law["log_density_per_log_cm"])):
        raise ValueError("Invalid quantiles, spread or probability")
    y = log(observed)
    np.testing.assert_allclose(law["log_observed_over_median"], y-log(q[2]), atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(law["standardized_log_residual"],
                               (y-law["mean_log_cm"])/law["sd_log_cm"], atol=1.e-12, rtol=1.e-12)
    # Probability and all five reported quantiles must put the datum
    # on the same side of every bound (up to numerical ties).
    for quantile, prob in zip(q, QUANTILES, strict=True):
        if ((observed > quantile and law["cdf"] < prob-1.e-9)
                or (observed < quantile and law["cdf"] > prob+1.e-9)):
            raise ValueError("CDF conflicts with a quantile")


def identity(plan, metadata):
    return dict(plan=plan, design_sha256=DESIGN, protocol_sha256=PROTOCOL,
                engine_sha256=design.ENGINE, fit=metadata["masks"][plan],
                target_sha256=metadata["targets_sha256"])


def verify_result(row, plan, metadata, observed):
    if (identity(plan, metadata) != row["identity"] or not diagnostic_passed(row["numerics"])
            or len(row["posterior_sha256"]) != 64 or not 0. < row["directional_support"] <= 1.
            or row["n_components"] <= 0):
        raise ValueError(f"Fit identity or numerical checks differ at {plan}")
    if plan == "one-LM" and row["posterior_sha256"] != earlier.CONTROL["posterior.npz"]:
        raise ValueError("Published posterior mismatch")
    mass = row["posterior_mass"]
    if min(mass.values()) < 0 or abs(sum(mass.values())-1.) > 1.e-12:
        raise ValueError("Retained component mass differs from unity")
    wanted = [k for k in design.TARGETS if design.scope(plan, k) != "unscored"]
    if list(row["predictions"]) != wanted:
        raise ValueError(f"Incomplete or unordered target set at {plan}")
    for site, pred in row["predictions"].items():
        if (pred["scope"] != design.scope(plan, site) or list(pred["laws"]) != list(DEFINITIONS)
                or observed[site] != pred["observed_cm"]):
            raise ValueError("Target identity or response changed")
        for law in pred["laws"].values():
            verify_law(law, pred["observed_cm"])
        for key in ("primary", "repeat_preserved_bed"):
            if max(pred["comparison_errors"][key].values()) > 1.e-8:
                raise ValueError(f"Analytic check failed for {plan}, {site}, {key}")


def evaluate(plan, payload, bundle, metadata, observed, folder, resume):
    path = folder / f"{plan}.npz"
    receipt = folder / f"{plan}.json"
    audit = folder / f"{plan}-training.json"
    expected = identity(plan, metadata)
    if resume and receipt.exists():
        row = json.loads(receipt.read_bytes())
        earlier.check_digest(path, row["posterior_sha256"])
        verify_result(row, plan, metadata, observed)
        return row
    if path.exists() or receipt.exists() or audit.exists():
        raise ValueError(f"Inspect prior incomplete files for {plan} before continuing")
    data, meta, geometry = lm.load_table(payload)
    if (meta["input_sha256"] != expected["fit"]["fit_sha256"] or
            lm.protocol(geometry.mode) != expected["fit"]["protocol"] or
            data.censored.any() or data.log_sd.any()):
        raise ValueError("Fitting mask or geometry differs")
    keys, target = targets(plan, bundle)
    for k, pos in zip(keys, target.xy, strict=True):
        count = int(np.sum(np.all(data.xy == pos, axis=1)))
        if count != int(design.scope(plan, k) == "training comparison"):
            raise ValueError(f"Training overlap differs for {k} on {plan}")
    deposit, posterior, scores, detail = residual.fit(data, lm.VENT[1], continuation=geometry.mode, target=target)
    numerics = earlier.diagnostics(detail)
    earlier.packet.write(path, deposit, meta)
    row = dict(identity=expected, posterior_sha256=lm.digest(path.read_bytes()), numerics=numerics,
               directional_support=float(geometry.support), n_components=len(posterior.weights))
    earlier.put(audit, row)
    if (not diagnostic_passed(numerics) or deposit.source is not None
            or posterior.covariance != "wrapped" or posterior.continuation != geometry
            or not np.array_equal(target.row_ids, scores["row_id"])
            or not np.array_equal(data.row_ids, detail["training_rows"])
            or not np.array_equal(data.row_ids, posterior.data.row_ids)):
        raise ArithmeticError(f"Inspect numerical or training checks at {plan}")
    predictions, mass = {}, None
    for i, site in enumerate(keys):
        predictions[site], weights = one_target(posterior, target, site, i, plan, scores)
        if mass is not None and mass != weights:
            raise ValueError("Components changed across targets")
        mass = weights
    row["posterior_mass"] = mass
    row["predictions"] = {site: predictions[site] for site in design.TARGETS if site in predictions}
    verify_result(row, plan, metadata, observed)
    earlier.put(receipt, row)
    return row


def cohort(rows, setting):
    """Separate each held-out forecast from all contextual in-sample predictions."""
    result = {}
    for site in design.TARGETS:
        plan = "one-"+site if setting == "individual" else setting
        pred = rows[plan]["predictions"][site]
        if pred["scope"] != ("individual holdout" if setting == "individual" else "group holdout"):
            raise ValueError(f"In-sample entry in held-out comparison for {setting}")
        result[site] = pred["laws"]
    return result


def summaries(rows):
    """Equal-weight target summaries by definition. Only repeat-bed scores assess calibration."""
    summary, pairs = [], []
    holdouts = {k: cohort(rows, k) for k in SETTINGS}
    control = holdouts["individual"]
    for setting, selected in holdouts.items():
        for key in DEFINITIONS:
            laws = [r[key] for r in selected.values()]
            errors = [r["log_observed_over_median"] for r in laws]
            cov = [r["cdf"] for r in laws]
            scores = key == "repeat_preserved_bed"
            summary.append(dict(
                setting=setting, definition=key, n=len(laws),
                mean_log_observed_over_median=f"{mean(errors):.8f}",
                mean_abs_log_error=f"{mean(map(abs, errors)):.8f}",
                median_abs_log_error=f"{median(map(abs, errors)):.8f}",
                repeat_mean_log_density_per_log_cm=(
                    f"{mean(r['log_density_per_log_cm'] for r in laws):.8f}" if scores else ""),
                repeat_mean_cdf=f"{mean(cov):.8f}" if scores else "",
                repeat_inside_50=sum(.25 <= p <= .75 for p in cov) if scores else "",
                repeat_inside_95=sum(.025 <= p <= .975 for p in cov) if scores else ""))
        if setting == "individual":
            continue
        for site, target in selected.items():
            record = dict(setting=setting, target=site)
            for key in DEFINITIONS:
                previous, current = control[site][key], target[key]
                error = abs(current["log_observed_over_median"]) - abs(previous["log_observed_over_median"])
                record[key+"_delta_abs_log_error"] = f"{error:.8f}"
                if key == "repeat_preserved_bed":
                    score = current["log_density_per_log_cm"]-previous["log_density_per_log_cm"]
                    record["repeat_delta_log_density"] = f"{score:.8f}"
            pairs.append(record)
    return {SUMMARY: lm.csv_bytes(list(summary[0]), summary), PAIRED: lm.csv_bytes(list(pairs[0]), pairs)}


def package(rows):
    packet = dict(protocol_sha256=PROTOCOL, design_sha256=DESIGN, engine_sha256=design.ENGINE,
                  original_diagnostic_sha256=OMITTED, quantiles=QUANTILES, aliases=design.ALIAS, fits=rows)
    return {PREDICTIONS: earlier.encode(packet), **summaries(rows)}


def observed_depths(target_blob):
    return {r["EvidenceID"]: float(r["Thickness"]) for r in lm.read_csv_from_bytes(target_blob)}


def verify(folder=design.DEST):
    _, target, metadata = prepare()
    observed = observed_depths(target)
    rows = json.loads((folder/PREDICTIONS).read_bytes())["fits"]
    if tuple(rows) != PLANS:
        raise ValueError("Omitted or unexpected training design")
    for plan, row in rows.items():
        verify_result(row, plan, metadata, observed)
    for name, blob in package(rows).items():
        if (folder/name).read_bytes() != blob:
            raise ValueError(f"Prediction comparison differs in {name}")
    return rows


def run(folder, resume=False):
    fits, target, metadata = prepare(check_engine=True)
    folder.mkdir(parents=True, exist_ok=True)
    observed = observed_depths(target)
    bundle = lm.load_table(target)[0]
    rows = {}
    for plan in PLANS:
        print("Checking", plan, metadata["masks"][plan]["fit_sha256"], flush=True)
        start = time.process_time()
        rows[plan] = evaluate(plan, fits[plan], bundle, metadata, observed, folder, resume)
        print(f"Passed {plan}, {len(rows[plan]['predictions'])} predictions, "
              f"{time.process_time()-start:.1f} CPU seconds", flush=True)
    for name, blob in package(rows).items():
        partial = (folder/name).with_suffix(".part")
        partial.write_bytes(blob)
        partial.replace(folder/name)
    verify(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.output:
        run(args.output, args.resume)
    else:
        verify(args.verify)
    print("Verified all grouped and individually omitted forecasts")
