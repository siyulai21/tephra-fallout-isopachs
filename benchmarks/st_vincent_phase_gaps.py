"""Mixed observation experiment on the St Vincent U1 + U2 subtotal.

See comparisons/phase-fields/st-vincent/PLAN.md. Full and single readings
refer to the early subtotal only. Never extend a positive pair to later units.
"""
import argparse
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from benchmarks.phase_projection import predict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"comparisons/phase-fields/st-vincent"
SOURCE = ROOT/"data/sources/soufriere-st-vincent-2021"
INPUT = ROOT/"data/inputs"
TABLE = SOURCE/"constantinescu-s1.csv"
UNITS = [INPUT/f"soufriere-st-vincent-2021-u{k}-table-s1-observations.csv" for k in (1, 2)]
HASHES = {
    TABLE: "e9afd56537d64572baaffbc77a466ef829f012cf74d1ad1bd194dc4e53d67b7c",
    UNITS[0]: "af169dd87ff302ed2d5b785449445986e72648ac4d8564a8cc5448e442235fa2",
    UNITS[1]: "8ab420a61b4602bd0c600b541b7aeebca0f125256419a6ba6e740f2355f10406",
    SOURCE/"horwell-table1.csv": "dcbbf23d073071e3881b4039a5c6a07048b8973be7875cbeb4af2a3384d7b869",
    SOURCE/"frey-s1.csv": "4148e1fff002f2144a5e7ed4a657b795f6e1a835748771c67175f11d99735c8a",
    SOURCE/"cole-figure2.jpeg": "8c82cf26234886e03014bfef7e1d29d6754b345caef310c603960ee4d6bf9f9f",
}
GROUPS = (3, 7, 8, 9, 10, 11, 12, 15, 17, 24, 25, 26, 28, 36, 41, 51, 58, 68, 74)
VENT = (696856, 1474557)
SCENARIOS = {"base": (3., -1), "printed28": (3., -1), "omit28": (3., -1),
             "reverse": (3., 1), "short": (1.5, -1), "long": (6., -1)}
MASKS = ("sums", "omit", "literal1", "literal2", "u1", "u2", "near_pairs", "pairs", "extended")
KEY = ["case", "gap_m", "group", "id", "panel"]
CONTRASTS = [(f"{model}_u{i}", ref) for i in [1, 2] for model in ("joint", "fractions")
             for ref in ("omit", f"literal{i}")] + [
    ("joint_"+mask, "fractions_"+mask) for mask in MASKS[4:]] + [
    (model+"_"+mask, "sums") for model in ("joint", "fractions") for mask in ("near_pairs", "pairs")] + [
    (model+"_extended", model+"_pairs") for model in ("joint", "fractions")]


def survey(case="base"):
    """Join the accepted IDs to S1's original projected metres, preserving blanks."""
    if case not in SCENARIOS:
        raise ValueError("Unknown edition")
    for path, digest in HASHES.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Recheck the source at {path}")
    raw = pd.read_csv(TABLE)
    raw.index = raw["sample"].str.rstrip("*").astype(int)
    np.testing.assert_array_equal(raw.index, np.arange(1, 80))
    table = raw[["E_m", "N_m"]].copy()
    project = Transformer.from_crs(4326, 32620, always_xy=True)
    for k, path in enumerate(UNITS, 1):
        rows = pd.read_csv(path)
        ids = rows.EvidenceID.str.extract(rf"^SVG-U{k}-(\d+)$")[0].astype(int)
        if not ids.is_unique or not (rows.Thickness > 0).all() or set(rows.Kind) != {"measurement"}:
            raise ValueError("Unexpected duplicate or event")
        east, north = project.transform(rows.Lon.to_numpy(), rows.Lat.to_numpy())
        delta = np.hypot(east-raw.E_m.loc[ids], north-raw.N_m.loc[ids])
        if delta.max() > 1.:
            raise ValueError("Site more than one metre from S1")
        ex, ny = project.transform(rows["Vent Lon"].to_numpy(), rows["Vent Lat"].to_numpy())
        if np.max(np.hypot(ex-VENT[0], ny-VENT[1])) > 1.:
            raise ValueError("Origin mismatch")
        expected = raw.loc[ids, f"U{k}_cm"].astype(float)
        if k == 1:
            if expected.loc[28] != 4.:
                raise ValueError("Revisit the S1-28 correction")
            expected.loc[28] = .4
        np.testing.assert_array_equal(rows.Thickness, expected)
        table[f"u{k}"] = rows.Thickness.set_axis(ids)
    table = table.dropna(subset=["u1", "u2"], how="all").sort_index()
    table.index.name = "id"
    if (set(table.index) != set(range(1, 78))-{43, 44, 46, 47, 73}
            or set(table.index[table.u2.isna()]) != {69}
            or set(table.index[table.u1.isna()]) != {1, 2, 5, 6, 20, 21, 22, 23, 31, 32, 33, 35, 70}):
        raise ValueError("Unexpected source roster")
    if case == "printed28":
        table.loc[28, "u1"] = 4.
    if case == "omit28":
        table = table.drop(index=28)
    table["near"] = np.linalg.norm(points(table), axis=1) < 5000.
    table["pair"] = table.u1.notna() & table.u2.notna()
    return table


def points(table):
    return table[["E_m", "N_m"]].to_numpy()-VENT


def folds(table):
    """Connected test sites. The exclusion distance applies to every member."""
    paired = table[table.pair]
    xy = points(paired)
    n, labels = connected_components(cdist(xy, xy) <= 1000., directed=False)
    blocks = {int(ids.min()): ids for i in range(n) if len(ids := paired.index[labels == i])}
    if sorted(blocks) != [g for g in GROUPS if g in table.index]:
        raise ValueError("Unexpected test group")
    for group, test in sorted(blocks.items()):
        d = cdist(points(table), points(table.loc[test])).min(axis=1)
        for gap in (1000, 4000):
            train = table.index[d > gap]
            yield group, gap, train, test


def observations(table, train, test, mask):
    """Return positions and only the measurements revealed in this experiment."""
    if mask not in MASKS or len(train.intersection(test)):
        raise ValueError("Unknown panel or split overlap")
    retained = table.loc[train]
    if mask != "extended":
        retained = retained[retained.pair]
    if mask == "omit":
        retained = retained[~retained.near]
    n = len(retained)
    depths = np.full((3, n+len(test)), np.nan)
    if mask in ("extended", "pairs"):
        depths[:2, :n] = retained[["u1", "u2"]].to_numpy().T
    else:
        depths[2, :n] = (retained.u1+retained.u2).to_numpy()
        idx = np.flatnonzero(retained.near)
        if mask == "near_pairs":
            depths[2, idx] = np.nan
            depths[:2, idx] = retained.iloc[idx][["u1", "u2"]].to_numpy().T
        if mask in ("u1", "u2", "literal1", "literal2"):
            k = int(mask[-1])
            depths[2, idx] = np.nan
            depths[2 if mask.startswith("literal") else k-1, idx] = retained[f"u{k}"].to_numpy()[idx]
    xy = np.vstack([points(retained), points(table.loc[test])]) / 1000.
    return xy, depths


def calculate(case, order, degree):
    table = survey(case)
    length, trend = SCENARIOS[case]
    rows, supports = [], []
    for group, gap, train, test in folds(table):
        split = dict(case=case, gap_m=gap, group=group)
        chosen = table.loc[train]
        ids = chosen.index[chosen.pair]
        supports.append(dict(**split, targets=" ".join(map(str, test)), paired=" ".join(map(str, ids)),
                             singles=" ".join(map(str, chosen.index[~chosen.pair])),
                             proximal=int(chosen.loc[ids].near.sum())))
        perturbed = table.copy()
        perturbed.loc[test, ["u1", "u2"]] *= [100., .01]
        for mask in MASKS:
            xy, depths = observations(table, train, test, mask)
            changed = observations(perturbed, train, test, mask)
            np.testing.assert_array_equal(xy, changed[0])
            np.testing.assert_array_equal(depths, changed[1])
            for law in (("fractions",) if mask in MASKS[:4] else ("fractions", "joint")):
                pred = predict(xy, *depths, law=law, length=length, trend=trend, order=order, degree=degree)
                np.testing.assert_array_equal(pred.index, np.arange(len(xy)-len(test), len(xy)))
                panel = mask if mask in MASKS[:4] else law+"_"+mask
                for i, y, z in zip(test, pred.log_sum, pred.log_ratio, strict=True):
                    first, second = table.loc[i, ["u1", "u2"]]
                    rows.append(dict(**split, id=i, panel=panel, log_sum=y, log_ratio=z,
                                     sum_loss=(y-np.log(first+second))**2,
                                     ratio_loss=(z-np.log(first/second))**2))
    frame = pd.DataFrame(rows)
    if (len(rows) != int(table.pair.sum())*2*14 or frame.duplicated(KEY).any()
            or not np.isfinite(frame.select_dtypes("number")).all().all()):
        raise ArithmeticError("Incomplete predictions")
    return frame, pd.DataFrame(supports)


def compare(frame):
    """Pair scores at identical sites before averaging within geographic groups."""
    rows = []
    for (case, gap), part in frame.groupby(["case", "gap_m"]):
        for metric in ("sum", "ratio"):
            scores = part.pivot(index=["group", "id"], columns="panel", values=metric+"_loss")
            if scores.isna().any().any():
                raise ValueError("Unmatched score")
            for proposed, reference in CONTRASTS:
                diff = scores[reference]-scores[proposed]
                by_group = diff.groupby(level=0).mean()
                worst = (by_group.sum()-by_group.max())/(len(by_group)-1)
                rows.append(dict(case=case, gap_m=gap, metric=metric, proposed=proposed, reference=reference,
                                 groups=len(by_group), gain=by_group.mean(), by_site=diff.mean(),
                                 improving=int((by_group > 1e-12).sum()), min_deleted=worst,
                                 passes=bool(by_group.mean() >= .02 and worst > 0.)))
    return pd.DataFrame(rows)


def experiment():
    forecasts, supports, contrasts, precision = [], [], [], []
    for case in SCENARIOS:
        lo, splits = calculate(case, 40, 20)
        hi, check = calculate(case, 80, 40)
        pd.testing.assert_frame_equal(splits, check)
        pd.testing.assert_frame_equal(lo[KEY], hi[KEY])
        coarse, fine = compare(lo), compare(hi)
        pd.testing.assert_frame_equal(coarse.iloc[:, :5], fine.iloc[:, :5])
        delta = abs(hi[["log_sum", "log_ratio"]]-lo[["log_sum", "log_ratio"]]).max()
        average = ["gap_m", "panel", "group"]
        diff = hi[["sum_loss", "ratio_loss"]]-lo[["sum_loss", "ratio_loss"]]
        losses = diff.groupby([hi[k] for k in average]).mean().abs().max()
        gain_change = abs(coarse.gain-fine.gain).max()
        flips = int((coarse.passes != fine.passes).sum())
        precision.append(dict(case=case, **delta, **losses, gain_change=gain_change, flips=flips,
                              passed=max(delta.max(), losses.max(), gain_change) < .001 and flips == 0))
        forecasts.append(hi)
        supports.append(splits)
        contrasts.append(fine)
    return dict(sites=survey().reset_index(), splits=pd.concat(supports), forecasts=pd.concat(forecasts),
                contrasts=pd.concat(contrasts), precision=pd.DataFrame(precision))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    tables = experiment()
    for name, frame in tables.items():
        path = args.output / f"{name}.csv"
        content = frame.to_csv(index=False, float_format="%.11g", lineterminator="\n")
        if args.write:
            path.write_text(content, encoding="utf-8")
        else:
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(StringIO(content)), rtol=0., atol=1e-8)
    print(len(tables["forecasts"]), "paired-site predictions at each resolution")
    print(tables["precision"].to_string(index=False))
    if not tables["precision"].passed.all():
        raise ArithmeticError("Keep both levels and investigate precision")


if __name__ == "__main__":
    main()
