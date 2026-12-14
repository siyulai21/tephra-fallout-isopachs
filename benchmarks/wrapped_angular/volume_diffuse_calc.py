"""Registered comparisons for one field contrast and one public layout at a time."""

import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from .calibration_design import FIELDS, SEEDS
from .calibration_identifiability import alternative, pair, radial_volume
from .calibration_runs import STUDY
from .volume_diffuse import Rule, Survey, oracle, rules
from .volume_diffuse_direct import direct, repeated
from .volume_diffuse_profiles import REPORTS, Reports, log_parts, posterior
from .volume_proposal import SHIFTS

HERE = STUDY.parent / "volume-prior/diffuse"
SOURCE = Path(__file__).parent
PAIR = STUDY / "identifiability"
SCALES = (625, 1875, 2500)
MASKS = {"truncated": 72, "uncensored": 96, "random": 72, "sector": 72}
ORDERS = (16, 32)
OFFSETS = np.array([0.875, -1.125])
SIGNED = {
    HERE / "PLAN.md": "1b1a13dd760ec90bef533f8c3a9a1b13a0a10a4c4b169138f667fc45f8bd3c9c",
    SOURCE / "calibration_design.py": "e405cfba3d026ebbaddd79eb966370fc1b37ac112e11d3eacdbd8bfb3aa9f9d1",
    SOURCE
    / "calibration_identifiability.py": "e19db899f1487fd131ee7070330705bb546ee4dd5947930b4b236325e5083c3d",
    SOURCE / "volume_proposal.py": "fc85495192aad64bfe26f14ef61102ed2b1382cd00b65058bd463e4d019728e3",
    PAIR / "alternatives.csv": "e470ae1fe3b0dbd4380b5a70265688ef4c9838b6345cdacc6071a718ff061c5d",
    PAIR / "distances.csv": "288feebe9dbb47e441cc1f56982e93743ed59ca5b6ad2b28f22d6b4922f07c29",
}


def check(test, reason):
    if not test:
        raise ValueError(reason)


def inputs():
    for p, h in SIGNED.items():
        check(sha256(p.read_bytes()).hexdigest() == h, f"Changed input {p.name}")
    check(SEEDS == (72437, 191411, 333667), "Changed layouts")


def read(name, factor):
    with (PAIR / name).open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if float(r["factor"]) == factor]


def volume_pair(factor):
    core, broad = FIELDS["diffuse"]
    modified = alternative(factor)
    a, b, c = map(radial_volume, (core, broad, modified))
    (row,) = read("alternatives.csv", factor)
    values = np.array([core.volume + broad.volume, core.volume + modified.volume])
    check(max(abs(values - [a + b, a + c])) < 1.0e-9, "Direct volume check")
    check(
        max(abs(values - [float(row["original_km3"]), float(row["alternative_km3"])])) < 1.0e-9,
        "Different archived volume",
    )
    return np.log(values)


def deviation(left, right, tolerance=1.0e-8):
    x, y = np.broadcast_arrays(np.asarray(left), np.asarray(right))
    if np.isnan(x).any() or np.isnan(y).any() or not np.array_equal(np.isfinite(x), np.isfinite(y)):
        raise ArithmeticError(f"Nonmatching values {left} / {right}")
    mask = x != y
    err = float(np.max(abs(x[mask] - y[mask]), initial=0.0))
    if err > tolerance:
        raise ArithmeticError(f"Deviation {err} exceeds {tolerance}: {left} / {right}")
    return err


def keep(d, name, left, right, tolerance=1.0e-8):
    d[name] = max(d.get(name, 0.0), deviation(left, right, tolerance))


def shifted(rule):
    return Rule(rule.model, rule.shift, tuple(rule.anchors + OFFSETS))


def forecasts(fields, volumes, truth, k, factor, layout, mask):
    """Repeated-survey risk at a fixed true field. No random survey realization."""
    d = fields[1] - fields[0]
    survey = Survey(d, truth)
    inverse = Survey(-d, 1 - truth)
    adjusted = Survey(d + OFFSETS[1] - OFFSETS[0], truth, -OFFSETS[truth])
    stats = {}
    records = []
    for rule in rules(volumes):
        if rule.anchors is None:
            result = oracle(d, truth)
            refs = read("distances.csv", factor)
            # gaussian_tv is the no-censoring distance even for the masked arms.
            (ref,) = [r for r in refs if int(r["layout"]) == layout and r["arm"] == mask]
            keep(k, "oracle", result["error"], (1.0 - float(ref["gaussian_tv"])) / 2)
        else:
            approx, result = [survey.evaluate(rule, n) for n in ORDERS]
            flipped = inverse.evaluate(rule.reverse(), ORDERS[-1])
            for key, value in result.items():
                tol = 1.0e-7 if key == "expected_log_odds" else 1.0e-8
                keep(k, "repeated_orders_" + key, approx[key], value, tol)
                reverse = {
                    "choose_1": 1.0 - flipped[key],
                    "error": flipped[key],
                    "expected_log_odds": -flipped[key],
                }[key]
                keep(k, "repeated_swap_" + key, reverse, value, tol)
            if rule.model == "independent":
                other = adjusted.evaluate(shifted(rule), ORDERS[-1])
                for key, value in result.items():
                    keep(
                        k,
                        "repeated_shift_" + key,
                        other[key],
                        value,
                        1.0e-7 if key == "expected_log_odds" else 1.0e-8,
                    )
        keep(
            k,
            "error_complement",
            result["error"],
            result["choose_1"] if not truth else 1 - result["choose_1"],
        )
        stats[rule.model, rule.shift] = (rule, result)
        records.append(dict(truth=truth, model=rule.model, prior=rule.shift, **result))
    pairs = []
    for prior in SHIFTS:
        shared, s = stats["shared", prior]
        independent, i = stats["independent", prior]
        coarse, fine = [survey.paired(shared, independent, n) for n in ORDERS]
        keep(k, "directional_orders", coarse, fine)
        up, down = fine
        keep(k, "directional_sum", up - down, i["choose_1"] - s["choose_1"])
        if prior == "reference":
            other = repeated(fields, truth, shared, independent)
            keep(k, "direct_odds", [s["expected_log_odds"], i["expected_log_odds"]], other[:2], 1.0e-7)
            keep(k, "direct_probabilities", [s["choose_1"], i["choose_1"], up, down], other[2:])
        diff = i["error"] - s["error"]
        pairs.append(
            dict(
                truth=truth,
                prior=prior,
                shared_error=s["error"],
                independent_error=i["error"],
                independent_minus_shared=diff,
                switch_0_to_1=up,
                switch_1_to_0=down,
                disagree=up + down,
                difference_resolved=int(abs(diff) > 1.0e-7),
            )
        )
    return records, pairs


def risks(rows):
    both = {}
    for r in rows:
        key = r["model"], r["prior"]
        pair_errors = both.setdefault(key, {})
        check(r["truth"] not in pair_errors, "Duplicate truth")
        pair_errors[r["truth"]] = r["error"]
    check(len(both) == 8, "Incomplete models")
    base = both["oracle", "none"][0]
    for (model, prior), s in both.items():
        check(set(s) == {0, 1}, "Incomplete truths")
        avg, worst = sum(s.values()) / 2, max(s.values())
        check(avg >= base - 1.0e-8 and worst >= base - 1.0e-8, "Oracle bound violated")
        yield dict(
            model=model,
            prior=prior,
            error_0=s[0],
            error_1=s[1],
            mean_error=avg,
            worst_error=worst,
            mean_excess=avg - base,
            worst_excess=worst - base,
        )


def profiles(fields, volumes, truth, layout, k):
    for name, limits in REPORTS.items():
        rep = Reports.from_profile(fields[truth], limits)
        for rule in rules(volumes):

            def logs(order):
                return np.array([log_parts(rep, fields[j], volumes[j], rule, j, order) for j in (0, 1)])

            parts = logs(ORDERS[-1])
            post = posterior(parts)
            keep(k, "complement", np.exp(post["log_above"]) + np.exp(post["log_below_or_equal"]), 1.0)
            if rule.anchors is not None:
                coarse = logs(ORDERS[0])
                keep(k, "profile_order_log_parts", parts, coarse, 1.0e-6)
                keep(k, "profile_order_evidence", np.logaddexp(*parts.T), np.logaddexp(*coarse.T))
                low = posterior(coarse)
                for item in ("probability_1", "probability_above"):
                    keep(k, "profile_order_probabilities", post[item], low[item])
                if rule.model == "independent":
                    moved = shifted(rule)
                    for j in (0, 1):
                        altered = log_parts(
                            rep, fields[j] + OFFSETS[j], volumes[j] + OFFSETS[j], moved, j, ORDERS[-1]
                        )
                        keep(k, "profile_reparameterization", parts[j], altered)
                if (
                    layout == SEEDS[0]
                    and rule.shift == "reference"
                    and rule.model in ("independent", "shared")
                ):
                    raw = np.array([direct(rep, fields[j], volumes[j], rule, j) for j in (0, 1)])
                    keep(k, "direct_log_parts", parts, raw, 1.0e-6)
                    keep(k, "direct_log_evidence", np.logaddexp(*parts.T), np.logaddexp(*raw.T))
                    alt = posterior(raw)
                    for item in ("probability_1", "probability_above"):
                        keep(k, "direct_profile_probabilities", post[item], alt[item])
                    for item in ("log_below_or_equal", "log_above"):
                        keep(k, "direct_profile_log_tails", post[item], alt[item], 1.0e-6)
            record = dict(
                truth=truth, model=rule.model, prior=rule.shift, report=name, **rep.counts(), **post
            )
            # Only the fixed-scale oracle can have an empty side of the volume event.
            yield {key: ("-inf" if value == -np.inf else value) for key, value in record.items()}


def unit(scale, layout):
    inputs()
    check(scale in SCALES and layout in SEEDS, "Unknown contrast or layout")
    factor = scale / 1250
    values = volume_pair(factor)
    first, second, masks, _ = pair(factor, layout)
    results = {key: [] for key in ("repeated", "paired", "risks", "profiles", "checks")}
    for mask, count in MASKS.items():
        valid = masks[mask] if mask != "uncensored" else np.ones(len(first), dtype=bool)
        fields = np.stack((first[valid], second[valid]))
        check(fields.shape == (2, count) and np.isfinite(fields).all(), "Mask count mismatch")
        header = dict(scale_km=scale, layout=layout, mask=mask, sites=count)
        k = {}
        surveys = []
        for truth in (0, 1):
            rows, switch = forecasts(fields, values, truth, k, factor, layout, mask)
            surveys.extend(rows)
            results["paired"].extend({**header, **r} for r in switch)
            results["profiles"].extend({**header, **r} for r in profiles(fields, values, truth, layout, k))
        results["repeated"].extend({**header, **r} for r in surveys)
        results["risks"].extend({**header, **r} for r in risks(surveys))
        results["checks"].append(dict(**header, **k))
    return results
