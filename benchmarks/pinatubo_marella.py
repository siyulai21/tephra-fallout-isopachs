"""Check the Marella section against the Pinatubo field without assigning a station.

See comparisons/phase-fields/pinatubo/marella/PLAN.md. This module writes only
development diagnostics and does not add the additional section to any fit.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import ndtr

from benchmarks.pinatubo import GEOD, ROOT
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import packet, regional
from src.empirical_isopach.models.wrapped_angular.field import RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION, Continuation
from src.empirical_isopach.models.wrapped_angular.regional import Posterior
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks

SLUG = "pinatubo-1991-layer-c"
OUT = ROOT / "comparisons/phase-fields/pinatubo/marella"
PACKET = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
LEDGER = ROOT / "data/audits/Pinatubo-1991/reaudit/localities.csv"
FITTING = ROOT / "data/eruptions/Pinatubo_1991_layer_C_reviewed_minimum_fit.csv"
REPORTED = FITTING.with_name("Pinatubo_1991_layer_C_reviewed.csv")
INPUTS = {
    LEDGER: "3c4e2992297c6fa95f029e18f1b127313bea26f8f1e1067791548927e59bcab0",
    FITTING: "f2726bad82f67bfc76cb74c83e6fa2499b36d9a25cfcc04e7cb9626a1d292aed",
    REPORTED: "2f895e0a143a0097a651cd25458059eff7c1b4e939ac70193b2b64a53ef4e8e8",
    PACKET / "posterior.npz": "2a361ff85d91ed1cff9d71a8a8ce16249914347a1a75902741b08018c84de022",
    PACKET / "report.json": "19b5708a6b56cb5009e14ddc8db18c688673f38d0bb004fc3ecc752b7833a27f",
}
WINDOWS = {"core": (1., 22.5), "expanded": (2., 30.), "outer": (4., 45.)}
CORE = {"K-27", "P7-091"}
OUTER = CORE | {"K-28", *(f"P7-{i:03d}" for i in range(93, 98))}
ABLATIONS = {"independent_all": "all", "independent_outer": "drop_outer"}
PANELS = ("all", "drop_core", "drop_outer", *ABLATIONS)
METRICS = ["field_cm", "bed_cm", "reach28", "reach31"]


def inside(km, bearing, window):
    radial, angular = WINDOWS[window]
    return (abs(km-12.) <= radial) & (abs(bearing-225.) <= angular)


def membership(rows, vent):
    lon, lat = (np.full(len(rows), c) for c in vent)
    az, _, m = GEOD.inv(lon, lat, rows.Lon.to_numpy(), rows.Lat.to_numpy())
    sites = rows.assign(km=m/1000., bearing=az % 360.)
    for key in WINDOWS:
        sites[key] = inside(sites.km, sites.bearing, key)
    return sites


def evidence():
    for path, digest in INPUTS.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Check source edition at {path}")
    data, meta = audited_data(FITTING)
    report = json.loads((PACKET / "report.json").read_text())
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    ledger = pd.read_csv(LEDGER)
    raw = pd.read_csv(REPORTED)
    pd.testing.assert_frame_equal(ledger[raw.columns], raw)
    np.testing.assert_array_equal(pd.read_csv(FITTING).EvidenceID, raw.EvidenceID)
    if len(raw) != 235 or not raw.EvidenceID.is_unique or data.log_sd.any():
        raise ValueError("Pinatubo roster or log errors changed")
    table = membership(raw.assign(row=raw.index+2), meta["vent_lonlat"])
    if set(table.EvidenceID[table.core]) != CORE or set(table.EvidenceID[table.outer]) != OUTER:
        raise ValueError("Revisit withholding design")
    return data, meta, table


def training(data, table, panel):
    omitted = {"all": [], "drop_core": table.row[table.core], "drop_outer": table.row[table.outer]}[panel]
    return data.subset(~np.isin(data.row_ids, omitted))


def grid(vent):
    r, a = np.meshgrid(np.arange(8., 16.01, .5), np.arange(180., 270.01, 2.5), indexing="ij")
    r, a = r.ravel(), a.ravel()
    lon, lat, _ = GEOD.fwd(np.full(len(r), vent[0]), np.full(len(r), vent[1]), a, r*1000.)
    forward = make_laea_transform(*vent)[0]
    return pd.DataFrame(dict(km=r, bearing=a)), np.column_stack(forward.transform(lon, lat))


def samples(frame, window, coarse):
    use = inside(frame.km, frame.bearing, window)
    if coarse:
        # Align to 225 degrees and include both endpoints of the narrow window.
        boundary = WINDOWS[window][1]
        use &= (frame.km % 1 == 0) & ((frame.bearing % 5 == 0) | (abs(frame.bearing-225.) == boundary))
    return use


def predict(post, xy, archived=None, independent=False):
    """Marginal predictions for a primary field and a new reading with local scatter."""
    field = RegionalField.from_fit(post)
    if independent:
        extra = np.empty((len(post.weights), 1))
        for gid, (indices, *_) in post.geometry.items():
            group = post.groups[gid]
            if group.fraction != 0.:
                raise ValueError("Shared noise left in the independent fit")
            extra[indices] = group.noise**2
    chunks = []
    for i in range(0, len(xy), 64):
        positions = xy[i:i+64]
        latent = field.distribution(positions)
        median = np.exp(latent.quantile(.5))
        bed = post.distribution(positions, True)
        if independent:
            np.testing.assert_allclose(bed.means, latent.means, rtol=0., atol=1e-7)
            np.testing.assert_allclose(bed.variances, latent.variances+extra, rtol=0., atol=1e-7)
        sd = np.sqrt(bed.variances)
        results = dict(field_cm=median, bed_cm=np.exp(bed.quantile(.5)))
        for depth in (28, 31):
            results[f"reach{depth}"] = bed.weights @ ndtr((bed.means-np.log(depth))/sd)
        if archived is not None:
            saved = np.exp(archived.distribution(positions).quantile(.5))
            results["archive_error_cm"] = abs(saved-median)
        chunks.append(pd.DataFrame(results))
    return pd.concat(chunks, ignore_index=True)


def heldout(post, data, sites):
    """Keep minima on the event scale, distinct from measured-bed log densities."""
    target = data.subset(np.isin(data.row_ids, sites.row[sites.outer])).reported_bounds()
    rows = sites.set_index("row").loc[target.row_ids]
    np.testing.assert_array_equal(rows.Kind == "lower_limit", target.lower_censored)
    obs = post.distribution(target.xy, True, target.log_sd)
    lo, centre, hi = np.exp(obs.quantiles([.05, .50, .95]))
    return pd.DataFrame(dict(id=rows.EvidenceID, kind=rows.Kind, value_cm=np.exp(target.log_value),
                             low_cm=lo, bed_cm=centre, high_cm=hi, log_score=obs.score(target),
                             scale=np.where(target.lower_censored, "log survival", "log density")))


def one_fit(args):
    panel, power = args
    selection = ABLATIONS.get(panel, panel)
    data, meta, sites = evidence()
    vent = meta["vent_lonlat"]
    selected = training(data, sites, selection)
    # Perturb every removed response without touching positions or the selected sites.
    omit = ~np.isin(data.row_ids, selected.row_ids)
    changed = replace(data, log_value=data.log_value + 2.*omit)
    changed_sites = membership(sites.assign(Thickness=999., Limit_cm=999.), vent)
    replay = training(changed, changed_sites, selection)
    for key in vars(selected):
        np.testing.assert_array_equal(getattr(selected, key), getattr(replay, key))
    layout, xy = grid(vent)
    axis = EarthDomain.wgs84(vent[1]).axis_scale
    geometry = Continuation.from_training(DEFAULT_CONTINUATION, selected.xy, axis, selected.xy)
    with using_numerics("accelerated"):
        # Only in a worker process. Rebuild the entire proposal under the nested prior.
        options = ((0., 1., 1.),) if panel in ABLATIONS else regional.ARCHIVES
        with patch.object(regional, "ARCHIVES", options):
            post = Posterior.fit(selected, vent[1], power=power, continuation=geometry)
        saved = packet.read(PACKET / "posterior.npz", meta).regional if args == ("all", 12) else None
        values = predict(post, xy, saved, panel in ABLATIONS)
        scores = None
        if selection == "drop_outer":
            scores = heldout(post, data, sites).assign(power=power, panel=panel)
    receipt = post.detail["corrections"]
    if [r["seed"] for r in receipt] != [176989, 817849] or not all(r["power"] == power for r in receipt):
        raise ValueError("Check numerical settings")
    mass = dict(independent=0., km3=0., km30=0., km300=0.)
    for gid, (indices, *_) in post.geometry.items():
        g = post.groups[gid]
        mass[f"km{g.length:g}" if g.fraction else "independent"] += post.weights[indices].sum()
    np.testing.assert_allclose(sum(mass.values()), 1., atol=1e-12, rtol=0.)
    numerical = numerical_checks(post.detail)
    info = dict(panel=panel, power=power, train=len(selected.xy), continuation=geometry.mode,
                ep_max=numerical["max_ep_residual"], scramble_range=numerical["log_evidence_scramble_range"],
                native_pass=numerical["passed"],
                screen_mass=post.detail["screen_mass_retained"], ess1=receipt[0]["relative_ess"],
                ess2=receipt[1]["relative_ess"], archive_max_cm=values.get("archive_error_cm", pd.Series()).max(),
                proposed=post.detail["proposed"], **mass)
    return pd.concat([layout, values[METRICS]], axis=1).assign(panel=panel, power=power), info, scores


def response_flag(x, reference):
    # Test the inclusive boundary before division, allowing arithmetic roundoff.
    delta = 5. * (x-reference).abs()
    return (delta >= reference) | np.isclose(delta, reference, atol=0., rtol=1e-14)


def summarize(grid_values):
    rows, checks, responses = [], [], []
    for (panel, power), fine in grid_values.items():
        repeat = grid_values[(panel, 25-power)]
        pd.testing.assert_frame_equal(fine[["km", "bearing"]], repeat[["km", "bearing"]])
        for window in WINDOWS:
            use = samples(fine, window, False)
            centered = samples(fine, window, True)
            regular = use & (fine.km % 1 == 0) & ((fine.bearing-225.+WINDOWS[window][1]) % 5 == 0)
            if not (centered <= use).all() or not regular.any():
                raise ValueError("Non-nested grid")
            for field in METRICS:
                key = dict(panel=panel, power=power, window=window, field=field)
                x = fine.loc[use, field]
                other = repeat.loc[use, field]
                masks = [centered, regular]
                rows.append(dict(**key, count=len(x), low=x.min(), high=x.max()))
                if field.endswith("cm"):
                    tolerance = .5
                    flags, again = x*0, other*0
                    if panel != "all":
                        reference = ABLATIONS.get(panel, "all")
                        base = grid_values[(reference, power)].loc[use, field]
                        change = (x-base)/base
                        flags = response_flag(x, base)
                        again = response_flag(other, grid_values[(reference, 25-power)].loc[use, field])
                        responses.append(dict(**key, reference=reference,
                                              smallest_change=change.min(), largest_change=change.max(),
                                              count_20pct=int(flags.sum())))
                else:
                    tolerance = .02
                    flags = (x > .95).astype(int) - (x < .05).astype(int)
                    again = (other > .95).astype(int) - (other < .05).astype(int)
                coarser = [fine.loc[m, field] for m in masks]
                delta = [max(abs(x.min()-y.min()), abs(x.max()-y.max())) for y in coarser]
                # Compare extrema of the decision labels too. Tiny numerical
                # differences can change a strict tail or an inclusive response.
                changed = any(set(flags[m[use]]) != set(flags) for m in masks)
                flips = int((flags != again).sum())
                power_delta = (x-other).abs().max()
                checks.append(dict(**key, center_count=len(coarser[0]), regular_count=len(coarser[1]),
                                   center_change=delta[0], regular_change=delta[1], power_change=power_delta,
                                   grid_decision_change=changed, power_flips=flips,
                                   passed=max(*delta, power_delta) <= tolerance and not (changed or flips)))
    return pd.DataFrame(rows), pd.DataFrame(checks), pd.DataFrame(responses)


def gaps(grids):
    rows = []
    for alt, original in ABLATIONS.items():
        for power in (12, 13):
            x, y = grids[(original, power)], grids[(alt, power)]
            pd.testing.assert_frame_equal(x[["km", "bearing"]], y[["km", "bearing"]])
            use = samples(x, "core", False)
            before = abs(x.bed_cm - x.field_cm)[use]
            after = abs(y.bed_cm - y.field_cm)[use]
            change = (y.reach28-x.reach28)[use]
            rows.append(dict(reference=original, panel=alt, power=power, count=len(before),
                             min_gap_cm=before.min(), max_gap_cm=before.max(),
                             min_independent_cm=after.min(), max_independent_cm=after.max(),
                             halved=int(((before > 0) & (after <= .5*before)).sum()),
                             min_change_p28=change.min(), max_change_p28=change.max()))
    return pd.DataFrame(rows)


def calculate(jobs):
    _, _, sites = evidence()
    tasks = [(panel, power) for power in (12, 13) for panel in PANELS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(one_fit, tasks))
    grids = dict(zip(tasks, (r[0] for r in results), strict=True))
    values = pd.concat(grids.values(), ignore_index=True)
    diagnostics = pd.DataFrame([r[1] for r in results])
    comparisons = pd.concat([r[2] for r in results if r[2] is not None], ignore_index=True)
    if (len(values) != 629*10 or len(comparisons) != 32 or set(comparisons.id) != OUTER
            or comparisons.duplicated(["panel", "power", "id"]).any()
            or not np.isfinite(values[METRICS]).all().all()
            or not np.isfinite(comparisons.select_dtypes("number")).all().all()
            or not (values.reach31 <= values.reach28).all()):
        raise ArithmeticError("Incomplete forecast roster")
    reference = comparisons[comparisons.panel == "drop_outer"].set_index(["power", "id"])
    comparisons["score_change"] = comparisons.log_score - reference.loc[
        pd.MultiIndex.from_frame(comparisons[["power", "id"]]), "log_score"].to_numpy()
    comparisons["power_change"] = comparisons.groupby(["panel", "id"]).log_score.transform(np.ptp)
    ranges, checks, changes = summarize(grids)
    diagnostics["passed"] = (diagnostics[["ess1", "ess2"]].min(axis=1) > .05)
    diagnostics.loc[0, "passed"] &= diagnostics.loc[0, "archive_max_cm"] <= .01
    return dict(roster=sites[["EvidenceID", "row", "km", "bearing", "core", "expanded", "outer"]],
                fits=diagnostics, nodes=values, ranges=ranges, precision=checks,
                changes=changes, withheld=comparisons, gaps=gaps(grids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    tables = calculate(args.jobs)
    for name, frame in tables.items():
        path = args.output / (name+".csv")
        precision = "%.14g" if name == "fits" else "%.8f"
        content = frame.to_csv(index=False, float_format=precision, lineterminator="\n")
        if args.write:
            path.write_text(content, encoding="utf-8")
        else:
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(StringIO(content)), rtol=0., atol=2e-6)
    warnings = sum(sum(~tables[key].passed) for key in ("fits", "precision")) + (~tables["fits"].native_pass).sum()
    warnings += (tables["withheld"].power_change > .01).sum()
    print(f"Ten fits, {len(tables['nodes'])} node forecasts, 32 held predictions, {warnings} warnings")


if __name__ == "__main__":
    main()
