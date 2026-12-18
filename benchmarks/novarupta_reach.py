"""Follow median contours on fixed rays, including a conditional upper limit for BB20."""
import numpy as np

from benchmarks import novarupta_sensitivity as study
from benchmarks.wrapped_angular import input_experiment as experiment
from src.Laea import make_laea_transform
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.visualization.deposit_field import PolarField

CASES = ("principal", "land-no-soils", "endpoints", "focus", "upper", "no-katalla",
         "no-tallest", "no-thick-cores")
RAYS = ("S2", "S6", "BB20", "KAT")
LEVELS = (1, 10, 100)


def inputs(name):
    if name != "upper":
        return study.inputs(name)
    rows = study.readings("focus")
    core, = (r for r in rows if r["EvidenceID"] == "BB20")
    core.update(Kind="upper_limit", Thickness="", Limit_cm="7")
    return experiment.inputs_from(rows)


def transects(deposit, sample, vent, sites):
    forward, _, _ = make_laea_transform(*vent)
    domain = EarthDomain.wgs84(vent[1])
    xy = np.array([forward.transform(float(sites[k]["longitude"]), float(sites[k]["latitude"]))
                   for k in RAYS])
    # One equal-area kilometre along each ray, keeping the anchor fixed across omissions.
    rays = xy / domain.rho(xy)[:, None]
    radii = np.r_[0., np.geomspace(.05, domain.rho_max * (1 - 1.e-8), 1025)]
    points = (radii[:, None, None] * rays).reshape(-1, 2)
    values = np.concatenate([deposit.quantiles(batch, [.5], prior_seed=81119)[0]
                             for batch in np.array_split(points, 48)])
    grid = values.reshape(len(radii), len(RAYS)) / np.log(10.)
    if not np.isfinite(grid).all() or np.any(grid[-1] >= 0):
        raise ValueError("Check Earth rim and thicknesses")
    rows = []
    for stride in (2, 1):
        field = PolarField(radii[::stride], grid[::stride], domain.axis_scale)
        for level in LEVELS:
            outer = field.outer_crossings(level)
            above = field.log10_cm >= np.log10(level)
            parts = above[0].astype(int) + (~above[:-1] & above[1:]).sum(axis=0)
            for key, km, segments in zip(RAYS, outer, parts, strict=True):
                rows.append(dict(stride=stride, anchor=key, cm=level, segments=int(segments),
                                 outer_km=float(km) if np.isfinite(km) else None))
    return rows


def evaluate(name, packet):
    return experiment.evaluate_run(name, packet, *inputs(name), expected=study.INPUT, fitting=study.FITTING,
                                   ledger=study.LEDGER, tests=study.TESTS, cuts=(30., 100., 200., 300., 500.),
                                   labels=tuple(k + "_km3" for k in study.BANDS), levels=(1, 10),
                                   extra_edges=(3.,), diagnostic=transects)


def tables(records):
    earlier = {r["run"]: r for r in study.read_csv(study.AUDIT / "sensitivity.csv")}
    rows = []
    for name, row in zip(CASES, records, strict=True):
        sample, meta = inputs(name)
        if (row["run"] != name or row["engine"] != study.ENGINE or row["sites"] != len(sample.xy)
                or row["input_sha256"] != meta["input_sha256"]):
            raise ValueError("Check transect identity")
        coarse, fine = row["estimates"]
        if name != "upper" and (row["mode"] != earlier[name]["mode"] or any(
                not np.isclose(v, float(earlier[name][k]), rtol=1.e-6) for k, v in fine.items())):
            raise ValueError("Check earlier volume and footprint")
        for item in row["diagnostic"]:
            rows.append(dict(run=name, **item, km3=fine["km3"], coarse_km3=coarse["km3"],
                             regional_pass=row["checks"]["passed"], input_sha256=row["input_sha256"]))
    return {"reach.csv": study.csv_bytes(list(rows[0]), rows)}


if __name__ == "__main__":
    experiment.run(__doc__, study.PACKET, CASES, evaluate, tables, study.FITTING, study.INPUT)
