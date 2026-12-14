"""Bounded Enco comparison of volume lower bounds from disjoint sectors.

See comparisons/wrapped-angular-covariance/enco-sector-sums/design.md.
All 225,792 labels retain their own probability and previous floor. Only
the attempt at a strictly better floor is targeted to a smaller subset.
"""

import argparse
from hashlib import sha256
from importlib import import_module
from itertools import combinations, product
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
import scipy

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR, SCALES, Continuation
from src.empirical_isopach.models.wrapped_angular.regional import GEOMETRIES
from .enco_censored import CANDIDATES
from .enco_envelope import posterior_bounds
from .enco_filters import STUDIES
from .enco_moments import make_sectors, sector_log_tails, log_gaussian_tail
from .enco_rearrangement_study import SLUG, DIGEST
from .enco_sector import TOL, floors
from .enco_sector_check import exact, spatial
from .enco_sector_geometry import conditional, geometry
from .enco_sector_samples import select, summarize
from .enco_tail import archived, cases
from .enco_tilt import grouped

MODES = (CROSSWIND_POLAR, *CANDIDATES)
LEVELS = np.array([100., 10000.])
HISTORY = {
    STUDIES/"enco-sector-sums/design.md": "c588916cfdc3d324c1a924a3af2f92475f9161cbb81cb70e7d3951f4c35bb5ee",
    STUDIES/"enco-moments/lower.csv": "93662da61b4bf3a7564cd4f51235649661de8f8401fc86b2537d91a8532391c6",
    STUDIES/"enco-interpolation/decisions.csv": "fa19377d6f0ea9a7c4e2aba9f049fdaff97f90cb2cd1d16e75e141bc2b0e465e",
}


def verify_history():
    for path, digest in HISTORY.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed registration or historical controls at "+str(path))
    old = pd.read_csv(STUDIES/"enco-moments/lower.csv")
    top = pd.read_csv(STUDIES/"enco-interpolation/decisions.csv")
    index = ["mode", "threshold_km3"]
    old = old[(old.slug == SLUG) & old.threshold_km3.isin(LEVELS)].set_index(index)
    top = top[(top.slug == SLUG) & top.threshold_km3.isin(LEVELS)].set_index(index)
    for part in (old, top):
        if (set(part.index) != set(product(MODES, LEVELS)) or not part.index.is_unique
                or set(part.input_sha256) != {DIGEST}):
            raise ValueError("Inconsistent transport or historical threshold")
    if set(old.components) != {225792} or set(old.subdivisions) != {4096} or set(old.sectors) != {32}:
        raise ValueError("Inconsistent prior or control")
    np.testing.assert_allclose(old.log_lower, np.log(top.loc[old.index, "lower"]), atol=TOL, rtol=0.)
    return old.log_lower, top.upper


def signature(record):
    """Hash the actual imported numerical core, evidence and study sources."""
    code = sha256(repr((np.__version__, scipy.__version__, pd.__version__)).encode("ascii"))
    paths = [*HISTORY, record["path"], record["folder"]/"report.json", Path(__file__)]
    paths.extend(Path(import_module("benchmarks.wrapped_angular."+mod).__file__) for mod in (
        "enco_sector", "enco_sector_samples", "enco_sector_geometry", "enco_sector_check",
        "sector_probability", "enco_moments", "enco_envelope", "enco_tail", "enco_tilt",
        "enco_censored", "enco_rearrangement_study",
    ))
    paths.extend(Path(import_module("src.empirical_isopach."+mod).__file__) for mod in (
        "models.wrapped_angular.geometry", "models.wrapped_angular.regional",
        "core.earth", "core.audit", "core.observations",
    ))
    for path in paths:
        code.update(sha256(path.read_bytes()).digest())
    return code.hexdigest()


def design_block(data, domain, mode, design):
    """One common radial basis and 16 covariance labels, each with 882 shapes."""
    law = Continuation.from_training(mode, data.xy, domain.axis_scale)
    if law.mode != mode or law.support != 0. or domain.rho_max <= 2700.:
        raise ValueError("Unexpected support, continuation or disk extent")
    old_regions = make_sectors(design, law, domain)
    patches = geometry(design, law)
    rows = []
    settings = dict(scales=(design[0],), geometries=(design[1:],))
    for j, group in enumerate(grouped(data, domain, law, **settings)):
        if group.design != design or len(group.loga) != 882 or len(group.T):
            raise ValueError("Unexpected likelihood order or incomplete reading")
        p = posterior_bounds(group)
        old = sector_log_tails(old_regions, p, LEVELS)[1]
        chosen, tags = select(group.loga, old)
        box = conditional(patches, p, chosen)
        best = floors(box, LEVELS)
        rows.append(dict(log_weight=group.loga, old=old, chosen=j*882+chosen, flags=tags,
                         expansion=best.log_probability, method=best.method, mean=best.mean,
                         sd_low=best.sd_low, sd_high=best.sd_high, certificates=best.checks))
    if len(rows) != 16:
        raise ArithmeticError("Missing covariance label")
    return concatenate(rows)


def concatenate(rows):
    return {key: np.concatenate([r[key] for r in rows], axis=0) for key in rows[0]}


def validate_block(block):
    """Require all proposal memberships and every reported witness to replay."""
    if block["old"].shape != (16*882, 2) or block["log_weight"].shape != (16*882,):
        raise ValueError("Incomplete group block")
    keys, tags = [], []
    for k in range(16):
        take = slice(k*882, (k+1)*882)
        chosen, flags = select(block["log_weight"][take], block["old"][take])
        keys.append(k*882+chosen)
        tags.append(flags)
    np.testing.assert_array_equal(block["chosen"], np.concatenate(keys))
    np.testing.assert_array_equal(block["flags"], np.concatenate(tags))
    rows = len(block["chosen"])
    for name in ("mean", "sd_low", "sd_high", "expansion", "method"):
        if block[name].shape != (rows, 2):
            raise ValueError("Incomplete cell evidence")
    checks = block["certificates"]
    if checks.shape != (rows,) or (checks < 0).any() or (checks > 8).any():
        raise ValueError("Invalid projection check count")
    expected = log_gaussian_tail(block["mean"]-np.log(LEVELS), block["sd_low"], block["sd_high"])
    np.testing.assert_allclose(block["expansion"], expected, atol=TOL, rtol=0.)


def checkpoint(path, code, slug, mode, design, compute, *, resume):
    """Write the checksum last. A missing receipt leaves a recomputable unit."""
    identity = repr((code, slug, mode, design)).encode("ascii")
    def checksum():
        return sha256(identity+path.read_bytes()).hexdigest()

    receipt = path.with_suffix(".sha256")
    if resume and path.is_file() and receipt.is_file():
        if receipt.read_text(encoding="ascii").strip() != checksum():
            raise ValueError("Checkpoint hash or identity mismatch")
        with np.load(path, allow_pickle=False) as f:
            block = {key: f[key] for key in f.files}
        validate_block(block)
        return block
    if not resume and (path.exists() or receipt.exists()):
        raise FileExistsError("Use a fresh directory or --resume")
    block = compute()
    validate_block(block)
    tmp = path.with_suffix(".temporary")
    with tmp.open("wb") as stream:
        np.savez(stream, **block)
    tmp.replace(path)
    tmp.write_text(checksum()+"\n", encoding="ascii")
    tmp.replace(receipt)
    return block


def run(data, domain, record, code, mode, folder, resume):
    chunks = []
    for j, (scale, pair) in enumerate(product(SCALES, GEOMETRIES)):
        design = (scale, *pair)
        path = folder/f"{mode}-{j:02d}.npz"
        def compute():
            result = design_block(data, domain, mode, design)
            if signature(record) != code:
                raise ValueError("Sources changed during a design block")
            return result

        chunk = checkpoint(path, code, SLUG, mode, design, compute, resume=resume)
        chunk["chosen"] = chunk["chosen"]+j*16*882
        chunks.append(chunk)
        print(mode, f"block {j+1}/16", "CPU s", process_time(), flush=True)
    if len(chunks) != 16 or signature(record) != code:
        raise ValueError("Changed sources or covariance inventory")
    return concatenate(chunks)


def publish(mode, raw, prior, upper):
    chosen = raw["chosen"]
    aggregate = summarize(raw["log_weight"], raw["old"], chosen, raw["expansion"])
    if len(aggregate.weight) != 225792 or not 4096 <= len(chosen) <= 12288:
        raise ValueError("Unexpected full prior or selected subset")
    g, sh = np.divmod(chosen, 882)
    common = dict(slug=SLUG, mode=mode, input_sha256=DIGEST)
    checks = []
    for group in range(256):
        use = g == group
        if not 16 <= use.sum() <= 48 or not (raw["flags"][use].sum(axis=0) == 16).all():
            raise ValueError("Nonuniform selection count")
        checks.append(dict(**common, group=group, selected=use.sum(),
                           selected_mass=np.exp(aggregate.weight[chosen[use]]).sum(),
                           certificates=raw["certificates"][use].sum()))
    probabilities, detail = [], []
    for j, t in enumerate(LEVELS):
        key = (mode, t)
        difference = abs(aggregate.previous[j]-prior[key])
        if difference > TOL or aggregate.direct[j] > np.log(upper[key])+TOL:
            raise ArithmeticError("Mismatch with the previous controls")
        old = aggregate.old[chosen, j]
        updated = aggregate.new[chosen, j]
        method = np.where(updated > old, raw["method"][:, j], "previous")
        probabilities.append(dict(
            **common, threshold_km3=t, components=len(aggregate.weight), selected=len(chosen),
            selected_mass=aggregate.selected_mass, improved=(updated > old).sum(),
            previous=np.exp(aggregate.previous[j]), updated=np.exp(aggregate.direct[j]),
            gain=np.exp(aggregate.gain[j]), selected_previous=np.exp(aggregate.selected_old[j]),
            selected_updated=np.exp(aggregate.selected_new[j]), upper=upper[key],
            previous_error=difference, gain_error=aggregate.discrepancy[j],
        ))
        detail.append(pd.DataFrame(dict(
            mode=mode, group=g, shape=sh, threshold_km3=t,
            by_weight=raw["flags"][:, 0], by_100=raw["flags"][:, 1], by_10000=raw["flags"][:, 2],
            log_weight=aggregate.weight[chosen], previous_log=old, expansion_log=raw["expansion"][:, j],
            updated_log=updated, winning_rule=method, expansion_rule=raw["method"][:, j],
            expansion_log_mean=raw["mean"][:, j], sd_low=raw["sd_low"][:, j], sd_high=raw["sd_high"][:, j],
        )))
    return pd.DataFrame(checks), pd.DataFrame(probabilities), pd.concat(detail, ignore_index=True)


def compare(frame):
    """Check a strict separation on the original probability scale in log space."""
    index = frame.set_index(["mode", "threshold_km3"])
    if set(index.index) != set(product(MODES, LEVELS)) or not index.index.is_unique:
        raise ValueError("Expected every prior and threshold exactly once")
    results = []
    for level in LEVELS:
        for a, b in combinations(MODES, 2):
            x, y = index.loc[(a, level)], index.loc[(b, level)]
            if not all(0. < item.previous <= item.updated <= item.upper <= 1. for item in (x, y)):
                raise ArithmeticError("Invalid comparison envelope")
            def decision(key):
                if np.log(x[key]) > np.log(y.upper)+TOL:
                    return a
                if np.log(y[key]) > np.log(x.upper)+TOL:
                    return b
                return "unresolved"

            previous, updated = decision("previous"), decision("updated")
            if previous not in ("unresolved", updated):
                raise ArithmeticError("A previous strict comparison was lost")
            results.append(dict(threshold_km3=level, first=a, second=b,
                                previous_larger=previous, updated_larger=updated,
                                first_lower_over_second_upper=x.updated/y.upper,
                                second_lower_over_first_upper=y.updated/x.upper))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    old, top = verify_history()
    target = args.output
    if not args.resume and target.exists() and any(target.iterdir()):
        raise FileExistsError("Use a fresh output directory or --resume")
    controls = dict(exact=pd.DataFrame(exact()), geometry=pd.DataFrame(spatial()))
    record = cases(args.root)[SLUG]
    code = signature(record)
    folder = target/"parts"/code
    folder.mkdir(parents=True, exist_ok=True)
    data, meta = audited_data(record["path"])
    field, domain, _, report, _ = archived(record["folder"])
    if (meta["input_sha256"] != DIGEST or report["input_sha256"] != DIGEST
            or meta["vent_lonlat"] != report["vent_lonlat"] or data.censored.any()
            or data.reported_minimum.sum() != 1 or len(data.xy) != 42
            or field.covariance != "wrapped" or field.continuation.mode != CROSSWIND_POLAR
            or field.continuation.support != 0.):
        raise ValueError("Require the historical Enco survey and original vent")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    panels = []
    for mode in MODES:
        result = run(data, domain, record, code, mode, folder, args.resume)
        panels.append(publish(mode, result, old, top))
    for name, frames in zip(("checks", "probabilities", "labels"), zip(*panels, strict=True), strict=True):
        controls[name] = pd.concat(frames, ignore_index=True)
    controls["ordering"] = compare(controls["probabilities"])
    if signature(record) != code:
        raise ValueError("Source inputs changed after the comparison")
    for name, frame in controls.items():
        gz = name == "labels"
        filename = name+(".csv.gz" if gz else ".csv")
        frame.to_csv(target/filename, index=False, float_format="%.17g",
                     compression={"method": "gzip", "mtime": 0} if gz else None)
    print("Completed CPU s", process_time(), flush=True)


if __name__ == "__main__":
    main()
