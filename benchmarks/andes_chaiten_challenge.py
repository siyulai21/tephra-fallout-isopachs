"""Chumildén out-of-survey stress test, as specified in west/PLAN.md.

Produce either a full, new reconstruction from the 328-place input, or the
comparison against the signed pre-inclusion packet. The bed uncertainty requires
the likelihood fit. The packet alone supplies the latent field only.
"""
import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr
import shapely

from benchmarks import andes_chaiten_sensitivity as sens
from benchmarks import andes_chaiten_west as west
from benchmarks.andes_chaiten import FITTING, GEOD, VENT, point
from benchmarks.european_airfall import json_bytes, read_csv
from src.Laea import make_laea_transform
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from src.empirical_isopach.visualization.shorelines import local_mask

OUT = west.OUT / "challenge"
ENGINE = "4e300b4163de971313831be811a5fd9cfca8abf7d96df1abc9ec26512f74e571"
PACKET = "d7b75407cb140f2c7a0bb7e93a9f65f21d4c7e4439b8cfc9ddcc559b890e3780"
HOLDOUTS = "e763052bec1b3ea030f224a41439e10853590d011b9da1cbefc35325b3ff99d6"
MODE = "local-direction"
LEVELS = (.025, .5, .975)
THRESHOLDS_MM = (.5, 1., 2., 4.)
NAMES = ("q025_mm", "median_mm", "q975_mm", "p_ge_0_5", "p_ge_1", "p_ge_2", "p_ge_4")
FIELDS = ("latent", "bed")
DESIGNS = ("geographic", "quadrants")
COUNT = 4096
SEED = 72821
STEPS_M = (500, 250)
ARTIFACTS = ("block-comparison.csv", "block-points.csv.gz", "latent-maxima.csv",
             "named.csv", "nodes.csv.gz", "receipt.json", "regional.csv")


@dataclass
class Support:
    xy: np.ndarray
    names: dict
    cells: dict
    edges: dict
    area_km2: dict

    def sites(self, group):
        return np.union1d(self.cells[group], self.edges[group])


def sampling_grid():
    """One projected lattice, also sampling polygon boundaries at nested intervals."""
    fwd, inv, _ = make_laea_transform(*VENT)
    places = west.index("places")
    unique = {}

    def indices(xy):
        return np.array([unique.setdefault(tuple(row), len(unique)) for row in xy], int)

    named_xy = np.array([fwd.transform(*map(float, point(places[k]))) for k in west.GEO])
    names = dict(zip(west.GEO, indices(named_xy), strict=True))
    polygons = {k: shapely.transform(p, fwd.transform, interleaved=False)
                for k, p in west.census().items() if k != "label"}
    centre = named_xy[names["village"]]
    radius = 5.
    step = min(STEPS_M) / 1000
    caps = np.vstack([np.asarray(p.bounds).reshape(2, 2) for p in polygons.values()])
    extent = max(radius, float(np.abs(caps-centre).max()))
    index_max = int(np.ceil(extent/step))+1
    ticks = np.arange(-index_max, index_max+1)
    q, t = np.meshgrid(ticks, ticks)
    xs, ys = (c + step*ticks for c in centre)
    x, y = np.meshgrid(xs, ys)
    lon, lat = inv.transform(x, y)
    d = GEOD.inv(np.full_like(x, float(places["village"]["longitude"])),
                 np.full_like(y, float(places["village"]["latitude"])), lon, lat)[2]
    domain = {k: shapely.intersects_xy(p, x, y) for k, p in polygons.items()}
    domain["land5"] = (d <= 1000*radius) & (local_mask(xs, ys, VENT, "f") == 1)
    if not all(v[index_max, index_max] for v in domain.values()):
        raise ValueError("Settlement absent from one of its own test regions")
    cells, edges = {}, {}
    for k, mask in domain.items():
        boundary = []
        if k in polygons:
            for part in shapely.get_parts(polygons[k]):
                for ring in shapely.get_rings(part):
                    n = 2*int(np.ceil(ring.length/(2*step)))
                    samples = shapely.line_interpolate_point(ring, np.arange(n)/n, normalized=True)
                    boundary.append(shapely.get_coordinates(samples))
        for spacing in STEPS_M:
            stride = spacing // min(STEPS_M)
            selected = mask & (q % stride == 0) & (t % stride == 0)
            cells[k, spacing] = indices(np.column_stack([x[selected], y[selected]]))
            edges[k, spacing] = (indices(np.vstack([r[::stride] for r in boundary]))
                                 if boundary else np.empty(0, int))
    return Support(np.array(list(unique)), names, cells, edges, {k: p.area for k, p in polygons.items()})


def reference_model(folder):
    """Reconstruct the fitted errors and verify the mixture, including all coefficient moments."""
    data, meta = sens.audited_data(FITTING)
    if (meta["input_sha256"] != west.PREVIOUS[FITTING] or len(data.xy) != 328
            or sens.effective_mode(data.xy, VENT[1]) != MODE):
        raise ValueError("The pre-inclusion survey or continuation changed")
    engine = sens.engine_sha256()
    if folder is not None:
        if engine != ENGINE or west.digest(folder / "posterior.npz") != PACKET:
            raise ValueError("Use the exact pre-inclusion engine and packet for a signed comparison")
        if west.digest(folder / "heldout.csv.gz") != HOLDOUTS:
            raise ValueError("Wrong block predictions")
        post, fit, _ = sens.principal(folder, meta, engine)
    refit, posterior, _, detail = sens.fit(data, VENT[1], continuation=MODE)
    checks = sens.numerical_checks(detail)
    if (not checks["passed"] or detail["training_rows"] != data.row_ids.tolist()
            or detail["continuation"] != MODE or refit.source is not None):
        raise ValueError("Numerical, row, mode or source mismatch")
    info = dict(engine_sha256=engine, input_sha256=meta["input_sha256"], continuation=MODE,
                protocol=sens.protocol(MODE), backend=refit.numerical_backend, numerics=checks)
    if folder is None:
        return refit, posterior, data, meta, info
    if fit["training_rows"] != detail["training_rows"] or post.source is not None:
        raise ValueError("Incompatible pre-inclusion packet")
    a, b = post.regional, refit.regional
    if (a.axis != b.axis or a.covariance != b.covariance or a.continuation.mode != b.continuation.mode
            or post.numerical_backend != refit.numerical_backend):
        raise ValueError("Basis or continuation mismatch")
    diffs = {"weight": float(np.abs(a.weights-b.weights).max()), "beta": 0., "covariance": 0.}
    np.testing.assert_allclose(a.continuation.support, b.continuation.support, atol=1e-12, rtol=0)
    for g, h in zip(a.groups, b.groups, strict=True):
        if not (np.array_equal(g.design, h.design) and np.array_equal(g.shape, h.shape)
                and np.array_equal(g.index, h.index)):
            raise ValueError("Mixture components no longer correspond")
        for key in ("beta", "covariance"):
            diffs[key] = max(diffs[key], float(np.abs(getattr(g, key)-getattr(h, key)).max()))
    if max(diffs.values()) > 1e-8:
        raise ValueError(f"Pre-inclusion refit departs from signed coefficients: {diffs}")
    info.update(posterior_sha256=PACKET, heldout_sha256=HOLDOUTS, maximum_absolute_differences=diffs)
    return post, posterior, data, meta, info


def fields(law):
    """Use survival probabilities directly to avoid subtracting close numbers."""
    q = np.exp(law.quantiles(LEVELS))*10
    scale = np.sqrt(law.variances)
    probabilities = np.array([law.weights @ ndtr((law.means-np.log(mm/10))/scale)
                              for mm in THRESHOLDS_MM])
    return np.vstack([q, probabilities]).T


def prediction(grid, post, posterior):
    """Condition once. Use common coefficients across all locations for each latent draw."""
    bank = post.regional.coherent(COUNT, SEED)
    marks = {k: np.empty((len(grid.xy), len(NAMES))) for k in FIELDS}
    groups = {**{k: grid.sites(k) for k in grid.cells}, ("village", 0): np.array([grid.names["village"]])}
    maxima = {k: np.full((2, COUNT), -np.inf) for k in groups}
    for i in range(0, len(grid.xy), 96):
        sl = slice(i, i+96)
        xy = grid.xy[sl]
        primary = post.regional.distribution(xy)
        bed = posterior.distribution(xy, noise=True)
        marks["latent"][sl], marks["bed"][sl] = fields(primary), fields(bed)
        if i == 0:
            # A second, independent calculation of the survival function at the named points.
            for name, law in (("latent", primary), ("bed", bed)):
                tail = np.exp(law.log_score(np.full(len(xy), np.log(.2)), True, True))
                np.testing.assert_allclose(marks[name][sl, 5], tail, rtol=1e-9, atol=1e-15)
            q = np.exp(post.quantiles(xy, LEVELS)).T*10
            np.testing.assert_allclose(marks["latent"][sl, :3], q, rtol=1e-9)
        realized = bank(xy)
        for key, ids in groups.items():
            j = ids[(ids >= i) & (ids < i+len(xy))]-i
            if len(j):
                np.maximum(maxima[key], realized[:, :, j].max(axis=2), out=maxima[key])
    return marks, maxima


def frame(grid, scores):
    inv = make_laea_transform(*VENT)[1]
    lon, lat = inv.transform(*grid.xy.T)
    names = {i: k for k, i in grid.names.items()}
    base = dict(node=np.arange(len(lon)), site=[names.get(i, "") for i in range(len(lon))],
                longitude=lon, latitude=lat)
    for group in grid.cells:
        for suffix, rows in (("grid", grid.cells), ("outline", grid.edges)):
            base[f"{group[0]}_{group[1]}_{suffix}"] = np.isin(base["node"], rows[group]).astype(int)
    for component in FIELDS:
        for k, name in enumerate(NAMES):
            base[f"{component}_{name}"] = scores[component][:, k]
    return pd.DataFrame(base)


def summaries(grid, rows):
    for key in grid.cells:
        ids, cells = grid.sites(key), grid.cells[key]
        for component in FIELDS:
            data = rows.loc[ids, [f"{component}_{s}" for s in NAMES]].copy()
            data.columns = NAMES
            result = dict(region=key[0], spacing_m=key[1], field=component,
                          gridded_area_km2=len(cells)*(key[1]/1000)**2, n_grid=len(cells),
                          n_outline=len(grid.edges[key]), distinct_nodes=len(ids),
                          min_q025_mm=data.q025_mm.min(), min_median_mm=data.median_mm.min(),
                          grid_mean_median_mm=data.loc[cells].median_mm.mean(),
                          max_median_mm=data.median_mm.max(), max_q975_mm=data.q975_mm.max(),
                          max_q975_node=data.q975_mm.idxmax(), max_p_ge_2_node=data.p_ge_2.idxmax())
            for col in NAMES[3:]:
                result[f"max_{col}"] = data[col].max()
                result[f"grid_mean_{col}"] = data.loc[cells, col].mean()
            yield result


def maximum_summary(samples):
    for (name, spacing), draws in samples.items():
        if not np.isfinite(draws).all():
            raise ValueError("Incomplete maxima")
        mm = np.exp(draws)*10
        for pop, a in zip(("1", "2", "both"), (mm[0], mm[1], mm.ravel()), strict=True):
            q025, median, q975 = np.quantile(a, LEVELS)
            result = dict(region=name, spacing_m=spacing, replicate=pop, n=len(a),
                          q025_mm=q025, median_mm=median, q975_mm=q975)
            for level, column in zip(THRESHOLDS_MM, NAMES[3:], strict=True):
                result["n"+column[1:]] = int(np.sum(a >= level))
            yield result


def holdouts(folder, data, meta):
    """Use actual point estimates only, excluding minima and interval or ceiling limits."""
    if folder is None:
        groups = []
        for design in DESIGNS:
            for k, train, test in partitions(data, meta, FITTING, design):
                if train is None or not len(train.xy) or not len(test.xy):
                    continue
                _, _, pred, _ = sens.fit(train, VENT[1], target=test, continuation=MODE)
                groups.append(pd.DataFrame(pred).assign(design=design, fold=k))
        scores = pd.concat(groups, ignore_index=True)
    else:
        scores = pd.read_csv(folder / "heldout.csv.gz",
                             converters={c: float for c in ("cdf", "primary_median_cm", "bed_median_cm")})
    observations = pd.DataFrame(read_csv(west.base.REPORTED))
    observations.index = np.arange(2, len(observations)+2)
    observations.index.name = "row_id"
    points = observations.loc[observations.Kind == "measurement", ["EvidenceID", "Thickness"]]
    selected = scores.loc[scores.design.isin(DESIGNS) & scores.row_id.isin(points.index)].copy()
    if len(selected) != len(points)*2 or len(points) != 275 or not selected.kind.eq("point").all():
        raise ValueError("Holdout mismatch")
    if selected.duplicated(["design", "row_id"]).any():
        raise ValueError("Repeated held-out prediction")
    selected = selected.join(points, on="row_id")
    estimate = selected.Thickness.astype(float)
    selected["observed_mm"] = estimate*10
    selected["ratio_latent"] = estimate/selected.primary_median_cm
    selected["ratio_bed"] = estimate/selected.bed_median_cm
    selected["upper_tail"] = 1-selected.cdf
    columns = ["design", "fold", "row_id", "EvidenceID", "observed_mm", "ratio_latent", "ratio_bed", "upper_tail"]
    return selected[columns].sort_values(["design", "row_id"]).reset_index(drop=True)


def comparisons(saved, rows):
    village, = rows.index[rows.site == "village"]
    ratios = {k: 2/rows.loc[village, f"{k}_median_mm"] for k in FIELDS}
    tail = float(rows.loc[village, "bed_p_ge_2"])
    for design in DESIGNS:
        group = saved.loc[saved.design == design]
        result = dict(design=design, n=len(group), village_bed_tail=tail,
                      n_upper_tail_as_small=int((group.upper_tail <= tail).sum()),
                      min_upper_tail=group.upper_tail.min(),
                      n_upper_025=int((group.upper_tail <= .025).sum()),
                      n_lower_025=int((group.upper_tail >= .975).sum()))
        for k in FIELDS:
            x = group["ratio_"+k]
            result.update({f"village_ratio_{k}": ratios[k], f"max_ratio_{k}": x.max(),
                           f"n_ratio_ge_village_{k}": int((x >= ratios[k]).sum()),
                           f"n_abs_log_ge_village_{k}": int((abs(np.log(x)) >= abs(np.log(ratios[k]))).sum())})
        yield result


def csv_table(rows, compress=False):
    data = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n", float_format="%.14g").encode()
    if not compress:
        return data
    buffer = BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as handle:
        handle.write(data)
    return buffer.getvalue()


def run(folder):
    start = time.process_time()
    west.run()
    grid = sampling_grid()
    print("Projected nodes", len(grid.xy), flush=True)
    with sens.using_numerics(sens.BACKEND):
        post, posterior, data, meta, receipt = reference_model(folder)
        print("Restored field and bed likelihood. CPU seconds", round(time.process_time()-start, 3), flush=True)
        scores, maxima = prediction(grid, post, posterior)
        print("Evaluated pointwise laws and latent maxima. CPU seconds", round(time.process_time()-start, 3), flush=True)
        saved = holdouts(folder, data, meta)
    rows = frame(grid, scores)
    receipt.update(plan_sha256=west.digest(west.OUT / "PLAN.md"), seed=SEED, draws_per_replicate=COUNT,
                   thresholds_mm=THRESHOLDS_MM, levels=LEVELS, census_area_km2=grid.area_km2, unique_nodes=len(rows),
                   field_targets=list(FIELDS), spacing_m=STEPS_M)
    results = {
        "receipt.json": json_bytes(receipt), "nodes.csv.gz": csv_table(rows, True),
        "named.csv": csv_table(rows.loc[rows.site != "", ["node", "site", "longitude", "latitude"]
                                   + [f"{k}_{name}" for k in FIELDS for name in NAMES]]),
        "regional.csv": csv_table(list(summaries(grid, rows))),
        "latent-maxima.csv": csv_table(list(maximum_summary(maxima))),
        "block-points.csv.gz": csv_table(saved, True),
        "block-comparison.csv": csv_table(list(comparisons(saved, rows))),
    }
    results["SHA256SUMS"] = "".join(f"{sha256(v).hexdigest()}  {k}\n"
                                    for k, v in sorted(results.items())).encode()
    print("Complete CPU seconds", round(time.process_time()-start, 3), flush=True)
    return results


def close_rows(recovered, target):
    """Tolerate rounding at serialization only when recomputing table summaries."""
    if list(recovered.columns) != list(target.columns) or recovered.shape != target.shape:
        raise ValueError("Table columns or counts no longer match")
    for column in recovered:
        a, b = recovered[column], target[column]
        if a.dtype.kind in "fi" and b.dtype.kind in "fi":
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-14)
        elif not np.array_equal(a.astype(str), b.astype(str)):
            raise ValueError(f"Changed non-numeric output {column}")


def check_positions(xy, rows):
    """Check the sampling lattice in its native km. Inverse LAEA varies across PROJ releases."""
    forward = make_laea_transform(*VENT)[0]
    projected = np.column_stack(forward.transform(rows.longitude.values, rows.latitude.values, errcheck=True))
    error_m = 1_000 * np.linalg.norm(projected - xy, axis=1)
    if projected.shape != xy.shape or not np.all(error_m <= 1e-6):
        raise ValueError("A geographic coordinate moved off the projected sampling grid")


def verify(directory):
    """Verify provenance, saved mark structure and all tabulated marginal comparisons offline."""
    west.run()
    inventory = "".join(f"{west.digest(directory / file)}  {file}\n" for file in ARTIFACTS)
    if (directory / "SHA256SUMS").read_text() != inventory:
        raise ValueError("Changed challenge inventory")
    receipt = json.loads((directory / "receipt.json").read_bytes())
    if (receipt["input_sha256"] != west.PREVIOUS[FITTING] or receipt["continuation"] != MODE
            or receipt["seed"] != SEED or receipt["draws_per_replicate"] != COUNT
            or receipt["plan_sha256"] != west.digest(west.OUT / "PLAN.md")
            or receipt["thresholds_mm"] != list(THRESHOLDS_MM) or not receipt["numerics"]["passed"]
            or receipt["spacing_m"] != list(STEPS_M) or receipt["levels"] != list(LEVELS)
            or receipt["field_targets"] != list(FIELDS) or receipt["backend"] != sens.BACKEND):
        raise ValueError("Challenge provenance, thresholds, or fitted model changed")
    if "posterior_sha256" in receipt:
        if ((receipt["posterior_sha256"], receipt["heldout_sha256"], receipt["engine_sha256"]) !=
                (PACKET, HOLDOUTS, ENGINE) or max(receipt["maximum_absolute_differences"].values()) > 1e-8):
            raise ValueError("Wrong signed-packet comparison")
    elif directory.resolve() == OUT.resolve():
        raise ValueError("The archived comparison must use the signed packet")
    grid = sampling_grid()
    for k, area in grid.area_km2.items():
        np.testing.assert_allclose(area, receipt["census_area_km2"][k], rtol=1e-9)
    numeric = {f"{component}_{key}": float for component in FIELDS for key in NAMES}
    rows = pd.read_csv(directory / "nodes.csv.gz", keep_default_na=False, converters=numeric)
    named = pd.read_csv(directory / "named.csv", keep_default_na=False, converters=numeric)
    if len(rows) != len(grid.xy) or receipt["unique_nodes"] != len(rows):
        raise ValueError("Changed grid size")
    scores = {k: rows[[f"{k}_{name}" for name in NAMES]].values for k in FIELDS}
    for x in scores.values():
        if (not np.isfinite(x).all() or (x[:, :3] <= 0).any() or (np.diff(x[:, :3]) <= 0).any()
                or (x[:, 3:] < 0).any() or (x[:, 3:] > 1).any() or (np.diff(x[:, 3:]) > 0).any()):
            raise ValueError("Invalid marginal predictions")
    check_positions(grid.xy, rows)
    coordinates = ["longitude", "latitude"]
    close_rows(frame(grid, scores).drop(columns=coordinates), rows.drop(columns=coordinates))
    close_rows(rows.loc[rows.site != "", named.columns], named)
    close_rows(pd.DataFrame(list(summaries(grid, rows))), pd.read_csv(directory / "regional.csv"))
    blocks = pd.read_csv(directory / "block-points.csv.gz",
                         converters={k: float for k in ("ratio_latent", "ratio_bed", "upper_tail")})
    point_rows = {i: (r["EvidenceID"], 10*float(r["Thickness"]))
                  for i, r in enumerate(read_csv(west.base.REPORTED), 2) if r["Kind"] == "measurement"}
    if set(blocks.design) != set(DESIGNS) or any(
            list(blocks.loc[blocks.design == k, "row_id"]) != list(point_rows) for k in DESIGNS):
        raise ValueError("Wrong comparison population")
    for row in blocks.itertuples():
        name, thickness = point_rows[row.row_id]
        if (name != row.EvidenceID or not np.isclose(row.observed_mm, thickness, rtol=1e-12)
                or not (0 <= row.upper_tail <= 1 and row.ratio_bed > 0 and row.ratio_latent > 0)):
            raise ValueError("Wrong block comparison row")
    close_rows(pd.DataFrame(list(comparisons(blocks, rows))), pd.read_csv(directory / "block-comparison.csv"))
    maxima = pd.read_csv(directory / "latent-maxima.csv", dtype={"replicate": str})
    groups = maxima.groupby(["region", "spacing_m"])
    if set(groups.groups) != set(grid.cells) | {("village", 0)}:
        raise ValueError("Missing regional maximum summary")
    for key, records in groups:
        if list(records.replicate) != ["1", "2", "both"] or list(records.n) != [COUNT, COUNT, COUNT*2]:
            raise ValueError("Incorrect replicate counts")
        x = records[[c for c in records if c.startswith("n_ge_")]].values
        if (x < 0).any() or (x > records.n.values[:, None]).any() or (np.diff(x) > 0).any():
            raise ValueError("Invalid coherent tail count")
        np.testing.assert_array_equal(x[0]+x[1], x[2])
        values = records[list(NAMES[:3])].values
        if not np.isfinite(values).all() or (values <= 0).any() or (np.diff(values) < 0).any():
            raise ValueError("Wrong latent maximum quantile")
        if key[1] == max(STEPS_M):
            fine = groups.get_group((key[0], min(STEPS_M)))
            columns = [*NAMES[:3], *[c for c in records if c.startswith("n_ge_")]]
            if (fine[columns].values < records[columns].values - 1e-12).any():
                raise ValueError("Coherent maxima must not decrease on nested grids")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--signed", type=Path, help="Directory with the pre-inclusion production fit")
    origin.add_argument("--from-input", action="store_true", help="Fresh fit including geographic and quadrant holdouts")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true", help="Check archived results, or replay and compare bytes")
    args = parser.parse_args()
    if args.signed or args.from_input:
        if args.from_input and args.output.resolve() == OUT.resolve():
            parser.error("Keep independent refits separate using --output")
        outputs = run(args.signed)
        for file, contents in outputs.items():
            path = args.output / file
            if args.verify:
                if path.read_bytes() != contents:
                    raise ValueError(f"Challenge replay changed {path}")
            else:
                args.output.mkdir(exist_ok=True, parents=True)
                path.write_bytes(contents)
    elif not args.verify:
        parser.error("Supply --verify, --signed PACKET or --from-input")
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
