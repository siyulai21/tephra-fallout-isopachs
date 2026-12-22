"""Quantify stratified simulation uncertainty conditional on each retained model and grid."""

import argparse
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import integrate, packet
from src.empirical_isopach.core.observations import read_observations
from . import wrapped_records
from .calibration_ranks import quantile_ranks
from .calibration_design import MODES
from .calibration_receipts import check_draws, replay, require
from .calibration_replay import historical_table, inputs
from .calibration_runs import STUDY, digest
from .enco_draws import LABELS, QUANTILES, RELEASE_BUDGETS, chernoff_interval, legacy, quadrature, sampling_ranges

PLAN = STUDY / "monte-carlo/PLAN.md"
PLAN_SHA256 = "5fbe5bc4beab8cc7d8e9c9ce79ac159748e6c3149ddaee346087816080e32c69"
ALPHA = .05


def penalty(thresholds):
    return np.log(2 * len(RELEASE_BUDGETS) * thresholds / ALPHA)


@lru_cache(maxsize=None)
def ranks(n, p, thresholds):
    """Cross-check the CDF inversion using integer counts at a fixed true quantile.

    If the true quantile has at least L but at most U-1 values below it,
    order statistics L and U bracket it. Use 0 and infinity at the edges.
    """
    require(n > 0 and 0. < p < 1. and thresholds > 0, "Invalid sample size, probability or multiplicity")
    k = np.arange(n+1)
    kl = xlogy(k, k / (n*p)) + xlogy(n-k, (n-k) / (n*(1-p)))
    admissible = np.flatnonzero(kl <= penalty(thresholds))
    return int(admissible.min()), int(admissible.max()) + 1


def quantile_limits(draws, cases):
    """Protect three probabilities, all potential stopping budgets and each included case."""
    values = np.sort(draws.ravel())
    n = len(values)
    bank = np.column_stack([np.ones((n, 2)), values])
    ranges = sampling_ranges(bank, error=ALPHA/cases, budgets=len(RELEASE_BUDGETS))
    checked = []
    for p, (low, high) in zip(QUANTILES, ranges, strict=True):
        i, j = ranks(n, p, len(QUANTILES)*cases)
        require(low == (values[i-1] if i else 0.) and high == (values[j-1] if j <= n else None),
                "Independent order-statistic and CDF limits disagree")
        q = np.quantile(values, p)
        factor = max(q / low, high / q) if low and high is not None else np.inf
        checked.append(dict(lower_rank=i, upper_rank=j, lower_km3=low, upper_km3=high, factor=factor))
    return checked


def truth_limits(count, n, thresholds):
    """Test inclusion at a fixed target independently of the reported interpolated quantiles."""
    lo, hi = chernoff_interval(count, n, penalty(thresholds))
    left, _, right = QUANTILES
    if lo >= left and hi <= right:
        status = "inside"
    elif hi < left:
        status = "below"
    elif lo > right:
        status = "above"
    else:
        status = "unresolved"
    return dict(cdf_lower=lo, cdf_upper=hi, status=status)


def joint_limits(record):
    return {f"simultaneous_{k}": v for k, v in record.items()}


def archive(root, row):
    slug = row["slug"]
    path = root / "eruptions" / slug / "results/wrapped-angular-covariance"
    report = json.loads((path / "report.json").read_text())
    integrals = path / "earth-integrals.json"
    require(digest(integrals) == report["artifacts_sha256"]["earth-integrals.json"]
            and digest(root / "data" / row["file"]) == report["input_sha256"],
            f"Different inputs or drawn volumes at {slug}")
    earth = json.loads(integrals.read_text())
    joint = earth["joint_volume"]
    require(report["observation_model"] == "all-site"
            and report["joint_volume_refinement"] == joint["refinement"]
            and report["draw_checks_passed"] == joint["passed"]
            and all(d["maximum_source_refinement_km3"] == 0. for d in joint["refinement"]),
            f"Unexpected draw method or history at {slug}")
    require(tuple(s["regional_draws_per_population"] for s in joint["refinement"])
            == RELEASE_BUDGETS[:len(joint["refinement"])], "Unexpected sequence of draw budgets")
    draws = np.array(joint["final_draws_km3"])
    check_draws(joint, draws)
    q = joint["quantiles_km3"]
    np.testing.assert_allclose([q[0], q[-1]], report["conditional_interval95_km3"], rtol=1e-11, atol=0.)
    return path, report, earth, draws


def archive_records(root):
    data = json.loads((root / "data/datasets.json").read_text())["datasets"]
    require(len(data) == len({r["slug"] for r in data}) == 29, "Expected the 29-case edition")
    for row in sorted(data, key=lambda r: r["slug"]):
        slug = row["slug"]
        path, report, earth, draws = archive(root, row)
        integrals = path / "earth-integrals.json"
        joint = earth["joint_volume"]
        q = joint["quantiles_km3"]
        ordinary, simultaneous = [quantile_limits(draws, n) for n in (1, len(data))]
        for i, key in enumerate(LABELS):
            yield dict(
                survey=slug, protocol=report["protocol"], mode=report["fit"]["continuation"],
                input_sha256=report["input_sha256"], earth_integrals_sha256=digest(integrals),
                draws=draws.size, draw_checks_passed=joint["passed"], endpoint=key,
                probability=QUANTILES[i], reported_km3=q[i], **ordinary[i], **joint_limits(simultaneous[i]),
            )


def finite_limits(draws, cases):
    """Use the binomial comparison for the same three quantiles and full stopping allowance."""
    require(draws.ndim == 2 and draws.shape[0] == 2 and draws.shape[1] in RELEASE_BUDGETS
            and np.isfinite(draws).all() and (draws > 0).all(), "Expected two positive draw populations")
    values = np.sort(draws.ravel())
    result = []
    for p, q in zip(QUANTILES, np.quantile(values, QUANTILES), strict=True):
        i, j = quantile_ranks(len(values), Fraction(str(p)), targets=3 * cases, budgets=len(RELEASE_BUDGETS))
        low, high = (values[i - 1] if i else 0.), (values[j - 1] if j <= len(values) else None)
        factor = max(q / low, high / q) if low and high is not None else None
        result.append(dict(lower_rank=i, upper_rank=j, lower_km3=low, upper_km3=high, factor=factor))
    return result


def bank_check(saved, rebuilt):
    """Check each recorded label and each stored coefficient in the small field sample."""
    require(saved.count == rebuilt.count == 32, "Unexpected posterior bank size")
    seen = np.zeros((2, saved.count), dtype=int)
    error = np.zeros_like(seen, dtype=float)
    for old, new in zip(saved.groups, rebuilt.groups, strict=True):
        pop, ids, design, shapes, beta = old
        require(pop in (0, 1) and (ids >= 0).all() and (ids < saved.count).all()
                and np.issubdtype(ids.dtype, np.integer) and ids.ndim == 1
                and beta.ndim == 2 and beta.shape == new[-1].shape and beta.shape[0] == len(ids)
                and all(np.array_equal(a, b) for a, b in zip(old[:-1], new[:-1], strict=True)),
                "Posterior sample membership differs")
        np.add.at(seen[pop], ids, 1)
        error[pop, ids] = abs(beta - new[-1]).max(axis=1)
    require((seen == 1).all() and np.isfinite(error).all(), "Invalid posterior sample coverage")
    return dict(max_absolute=float(error.max()), above_1e_minus_7=int((error > 1e-7).sum()))


def gram_error(x, y):
    """Relative discrepancy of row inner products for two sets of vectors."""
    a, b = x @ x.T, y @ y.T
    scale = max(np.linalg.norm(a), np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / scale) if scale else 0.


def factor_check(saved, law):
    """Can one factor per covariance account for the saved deviations in both populations?

    Regenerate only component picks and standard normals. For SPD C, rows X from
    the saved fields and standard normals Z, X C^-1 X.T = Z Z.T is necessary
    and sufficient for X = Z A.T with A A.T = C. It does not recover A.
    """
    n = saved.count
    groups = iter(saved.groups)
    rows = {}
    for pop in (0, 1):
        rng = np.random.default_rng(np.random.SeedSequence([31657, pop]))
        picks = np.searchsorted(law.weights.cumsum(), (np.arange(n) + rng.random(n)) / n)
        require((picks < len(law.weights)).all(), "Probability bins exceed mixture support")
        for j, g in enumerate(law.groups):
            ids = np.flatnonzero(np.isin(picks, g.index))
            if not ids.size:
                continue
            item = next(groups, None)
            k = np.searchsorted(g.index, picks[ids])
            require(item is not None and item[0] == pop and np.array_equal(item[1], ids)
                    and np.array_equal(item[2], g.design) and np.array_equal(item[3], g.shape[k])
                    and item[4].shape == g.beta[k].shape, "Inconsistent bank component identities under reconstructed picks")
            x = item[4] - g.beta[k]
            rows.setdefault(j, []).append((x, rng.standard_normal(x.shape)))
    require(next(groups, None) is None, "Extra bank group")
    residuals = []
    for j, parts in rows.items():
        x, z = (np.vstack(column) for column in zip(*parts, strict=True))
        c = law.groups[j].covariance
        require(np.isfinite(c).all() and np.array_equal(c, c.T), "Expected a symmetric covariance")
        root = np.linalg.cholesky(c)
        whitened = np.linalg.solve(root, x.T).T
        residuals.append(gram_error(whitened, z))
    require(np.isfinite(residuals).all(), "Indeterminate covariance comparison")
    return dict(groups=len(rows), max_relative_gram=max(residuals))


def regenerate(law, domain, edges, saved):
    """Always reach the archived count. Also retain the first current stop, even if earlier."""
    history = []
    first_stop = None
    fixed = None
    for n in RELEASE_BUDGETS:
        sample = legacy(law, n)
        require(np.all(sample.weights == 1 / (2 * n)), "Expected equal-mass bins")
        coarse, fine = [quadrature(law, sample, domain, edges, rule).sum(axis=1).reshape(2, n)
                        for rule in integrate.RULES]
        require(np.isfinite([coarse, fine]).all() and (coarse > 0).all() and (fine > 0).all(),
                "Invalid regenerated volume")
        q = np.quantile(fine, QUANTILES)
        pop = np.quantile(fine, QUANTILES, axis=1)
        split = np.ptp(pop, axis=1) / q
        grid = float(abs(coarse / fine - 1).max())
        change = abs(q / history[-1]["quantiles_km3"] - 1) if history else None
        passed = (change is not None and np.all(change < [.12, .06, .12])
                  and np.all(split < [.15, .08, .15]) and grid < .01)
        history.append(dict(regional_draws_per_population=n, quantiles_km3=q.tolist(),
                            population_quantiles_km3=pop.T.tolist(), split_relative_difference=split.tolist(),
                            sample_refinement=None if change is None else change.tolist(),
                            maximum_field_quadrature_relative_difference=grid, maximum_source_refinement_km3=0.))
        if n == saved.shape[1]:
            delta = abs(fine / saved - 1)
            fixed = dict(max_relative=float(delta.max()), above_1e_minus_7=int((delta > 1e-7).sum()),
                         quantiles_km3=q.tolist())
        if first_stop is None and (passed or n == RELEASE_BUDGETS[-1]):
            first_stop = dict(probabilities=list(QUANTILES), passed=bool(passed), refinement=history.copy(),
                              quantiles_km3=q.tolist())
            check_draws(first_stop, fine)
        if first_stop is not None and fixed is not None:
            return dict(archived_budget=fixed, current_stop=first_stop)
    raise ValueError("Incomplete regeneration")


def check_packet(root, row, path, report, earth):
    """Check the all-site, source-free assumptions used by the catalogue calculation."""
    slug = row["slug"]
    receipt = json.loads((path / "artifacts.json").read_text())
    require(digest(path / "report.json") == receipt["artifacts_sha256"]["report.json"]
            and all(report[k] == receipt["identity"][k] for k in
                    ("protocol", "input_sha256", "engine_sha256", "observation_model")),
            f"Report and release identification differ at {slug}")
    data, meta = read_observations(root / "data" / row["file"])
    counts = dict(sites=len(data.xy), measured=int((~data.censored & ~data.reported_minimum).sum()),
                  at_reported_minimum=int(data.reported_minimum.sum()), upper=int((data.censored & ~data.interval).sum()),
                  interval=int(data.interval.sum()))
    require(not (data.lower_censored & ~data.interval).any() and counts == report["observations"]
            and np.array_equal(data.row_ids, report["fit"]["training_rows"])
            and meta["vent_lonlat"] == report["vent_lonlat"] and meta["input_sha256"] == report["input_sha256"],
            f"Different survey or row identities at {slug}")
    saved = path / "posterior.npz"
    require(digest(saved) == report["artifacts_sha256"]["posterior.npz"], f"Changed posterior at {slug}")
    deposit = packet.read(saved, report)
    law = deposit.regional
    ids = np.concatenate([g.index for g in law.groups])
    require(report["family"] == packet.FAMILY and report["protocol"] in (packet.PROTOCOL_V3, packet.PROTOCOL_V6)
            and report["protocol"] == packet.protocol(law.continuation.mode)
            and report["fit"]["continuation"] == law.continuation.mode and law.covariance == "wrapped"
            and deposit.source is deposit.params is None and not deposit.prior_only
            and np.array_equal(np.sort(ids), np.arange(len(law.weights)))
            and all(np.all(g.index[1:] > g.index[:-1]) for g in law.groups)
            and np.all(law.weights > 0) and abs(law.weights.sum() - 1) < 1e-12,
            f"Review eligibility for the equal-mass draw calculation at {slug}")
    rules = tuple((d["radial_order"], d["bearings"], d["phase"]) for d in earth["rules"])
    domain = EarthDomain.wgs84(report["vent_lonlat"][1])
    edges = np.asarray(earth["annulus_edges_km"])
    r = earth["farthest_station_radius_km"]
    require(np.isclose(law.axis, domain.axis_scale, rtol=0., atol=1e-14)
            and rules == integrate.RULES and np.isclose(r, domain.rho(data.xy).max(), rtol=1e-10, atol=1e-8)
            and np.array_equal(edges, np.unique([0., 3., 30., 300., r, domain.rho_max])),
            f"Different integration domain at {slug}")
    require(earth["passed"] and report["regional_numerics"]["passed"],
            f"Check posterior and map diagnostics separately at {slug}")
    return deposit, domain, edges


def catalogue_records(root, recompute=False):
    """Check every current packet without altering the 29-survey study."""
    data = wrapped_records(json.loads((root / "data/datasets.json").read_text())["datasets"])
    require(len(data) == len({r["slug"] for r in data}) > 0, "Empty or duplicated survey list")
    for row in sorted(data, key=lambda r: r["slug"]):
        slug = row["slug"]
        path, report, earth, draws = archive(root, row)
        deposit, domain, edges = check_packet(root, row, path, report, earth)
        law = deposit.regional
        joint = earth["joint_volume"]
        record = dict(survey=slug, input_sha256=report["input_sha256"], engine_sha256=report["engine_sha256"],
                      posterior_sha256=report["artifacts_sha256"]["posterior.npz"],
                      integrals_sha256=report["artifacts_sha256"]["earth-integrals.json"],
                      cases=len(data), passed=joint["passed"], count_per_population=draws.shape[1],
                      quantiles_km3=joint["quantiles_km3"], simultaneous=finite_limits(draws, len(data)),
                      chernoff=quantile_limits(draws, len(data)), bank=bank_check(deposit.bank, law.coherent()),
                      factor=factor_check(deposit.bank, law))
        for bound in record["chernoff"]:
            if bound["upper_km3"] is None or not bound["lower_km3"]:
                bound["factor"] = None
        if recompute:
            record["regeneration"] = regenerate(law, domain, edges, draws)
        yield record


def historical_records(release):
    table = historical_table(release)
    require(len(table) == 42, "Expected all 42 target and method combinations")
    for mode in MODES:
        for name, record, raw in replay(release / f"{mode}.zip", inputs(), 0., mode):
            draws = raw["draws"]
            low, _, high = record["joint_volume"]["quantiles_km3"]
            targets = table.loc[(table["mode"] == mode) & (table.survey == name)]
            for row in targets.itertuples():
                total = row.truth_km3
                count = np.count_nonzero(draws <= total)
                require(bool(row.covered) == (low <= total <= high), "Inconsistent historical classification")
                yield dict(
                    survey=name, truth=row.truth, mode=mode, effective=record["mode"],
                    input_sha256=row.observations_sha256, draw_archive_sha256=record["archive_sha256"],
                    truth_km3=total, lower_km3=low, upper_km3=high, covered=row.covered,
                    passed=record["passed"], draws=draws.size, at_or_below=count,
                    independent_at_or_below=np.count_nonzero(draws <= row.independent_truth_km3),
                    estimated_cdf=count/draws.size, **truth_limits(count, draws.size, 1),
                    **joint_limits(truth_limits(count, draws.size, len(table))),
                )


def run(root, release, output, verify):
    require(digest(PLAN) == PLAN_SHA256, "Precision plan changed")
    tables = {"quantiles": pd.DataFrame(archive_records(root)), "truth": pd.DataFrame(historical_records(release))}
    for name, frame in tables.items():
        path = output / f"{name}.csv"
        if verify:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=1e-11, atol=1e-13, check_dtype=False)
        else:
            output.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False, float_format="%.15g", lineterminator="\n")
        print(f"{name} {len(frame)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Reference inputs and earth-integrals archives")
    parser.add_argument("--historical", type=Path, default=STUDY / "historical")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Reproduce the 29-survey Monte Carlo study")
    mode.add_argument("--catalogue", action="store_true", help="Audit current volume draws and print JSON lines")
    parser.add_argument("--regenerate", action="store_true", help="Also repeat field integration at each budget")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.catalogue:
        if args.verify:
            parser.error("--verify checks the historical study and needs --output")
        for record in catalogue_records(args.root, args.regenerate):
            print(json.dumps(record, allow_nan=False, sort_keys=True), flush=True)
    else:
        if args.regenerate:
            parser.error("--regenerate needs --catalogue")
        run(args.root, args.historical, args.output, args.verify)
