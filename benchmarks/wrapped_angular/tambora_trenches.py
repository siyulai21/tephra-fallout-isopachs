"""Refit the 22 predeclared northwest Tambora scenarios. See trenches/PLAN.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
import time

import numpy as np
from pyproj import Geod

from src.Laea import make_laea_transform
from src.empirical_isopach.core.observations import Observations
from . import tambora_legacy as legacy

AUDIT = legacy.audit.AUDIT / "trenches"
DESIGN = "61041b45bcd1f8fc1a1415aa8c90522322776642cfaed7518dedc53ffe7f9dc8"
ENGINE = "b8386d0b16fff5a6691693b8c6bed21c1d54f09f32267de7d75e75a8035dc722"
BACKGROUNDS = ("factorial-00", "factorial-15")
PROXY = (117.85, -8.17)
READINGS = {
    "gully": 39, "gully-all": 44, "gully-pumices": 36,
    "square": 24, "square-upper": 22, "square-pumice": 16,
}


def design():
    for background in BACKGROUNDS:
        yield background, "omit", "", None
        for scope in READINGS:
            yield background, scope, "centre", PROXY
            if background == "factorial-15" and scope in ("gully", "square"):
                for i, direction in enumerate(("north", "east", "south", "west")):
                    lon, lat, _ = Geod(ellps="WGS84").fwd(*PROXY, i * 90, 1000)
                    yield background, scope, direction, (lon, lat)


def add_minimum(data, point, cm):
    """The synthetic row key 30 follows both excluded pseudo-rows."""
    if np.any(data.censored | data.reported_minimum) or 30 in data.row_ids:
        raise ValueError("Unexpected background flags or key")
    x, y = make_laea_transform(*legacy.audit.VENT)[0].transform(*point)
    return Observations(
        xy=np.vstack([data.xy, [x, y]]),
        log_value=np.append(data.log_value, math.log(cm)),
        censored=np.append(data.censored, False),
        log_sd=np.append(data.log_sd, 0.),
        row_ids=np.append(data.row_ids, 30),
        reported_minimum=np.append(data.reported_minimum, True),
    ).canonical()


def inputs():
    if legacy.audit.digest(AUDIT / "PLAN.md") != DESIGN or legacy.engine_sha256() != ENGINE:
        raise ValueError("Use the registered design and model edition")
    backgrounds = {k: d for k, d, _ in legacy.surveys() if k in BACKGROUNDS}
    for background, scope, position, point in design():
        data = backgrounds[background]
        row = dict(background=background, scope=scope, position=position,
                   minimum_cm="", lon="", lat="", x_km="", y_km="", ln_cm="")
        if point is not None:
            data = add_minimum(data, point, READINGS[scope])
            idx, = np.flatnonzero(data.reported_minimum)
            x, y = data.xy[idx]
            row.update(minimum_cm=READINGS[scope], lon=point[0], lat=point[1],
                       x_km=x, y_km=y, ln_cm=data.log_value[idx])
        row["evidence"] = legacy.evidence_fingerprint(data)
        yield row, data


def calculate(task):
    output, identity, key, observations = task
    start = time.monotonic()
    with legacy.using_numerics("accelerated"):
        values = legacy.helens_profile_fits.checked_cache(
            output / "checkpoints", {**identity, **key}, lambda: legacy.profile(observations)
        )
    print(key["background"], key["scope"], key["position"], values["volume_km3"],
          values["posterior_checks"], values["passed"], round(time.monotonic() - start, 1), flush=True)
    return {**key, **values}


def run(output, workers):
    code = (Path(__file__), Path(legacy.__file__), Path(legacy.field_partition.__file__),
            Path(legacy.helens_profile_fits.__file__))
    identity = dict(engine=ENGINE, design=DESIGN, backend="accelerated",
                    code={p.name: legacy.audit.digest(p) for p in code})
    tasks = [(output, identity, key, data) for key, data in inputs()]
    if len(tasks) != 22 or len({t[2]["evidence"] for t in tasks}) != 22:
        raise ValueError("Missing or repeated scenario")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(calculate, tasks))
    with (output / "fits.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run(args.output, args.workers)
