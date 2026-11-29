"""Build the updated four-family geographic comparison using the same YTT stations in every fold."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from benchmarks.publication import result_home
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from src.empirical_isopach.models.wrapped_angular.report import digest
from src.empirical_isopach.models.extent_release import predictive_summary
from src.empirical_isopach.models.extent_review import ExtentFields
from src.empirical_isopach.models.extent_validation import scores
from src.empirical_isopach.models.extent_weights import calibration
from src.empirical_isopach.models.mass_mixture.bearings.field import (
    BearingField,
    BearingSupport,
    phases,
    selected,
)
from src.empirical_isopach.models.directional.multiscale.validation import (
    observations_digest,
)

ROOT = Path("comparisons/wrapped-angular-covariance")
OUT = ROOT / "global-volumes"


def sphere_draws(folder, train, test, meta, fold):
    attempts = sorted(folder.glob("attempt-*.json"))
    if not attempts:
        raise FileNotFoundError(folder)
    path = attempts[-1]
    fit = json.loads(path.read_text())
    if not fit["diagnostics"]["passed"] and len(attempts) < 3:
        raise ValueError("Await the complete spherical sampling job")
    dep = path.with_suffix(".npz")
    assert digest(dep) == fit["posterior_sha256"]
    train = train.canonical()
    checksum = sha256()
    for v in (
        train.xy,
        train.log_value,
        train.log_sd,
        train.censored,
        train.lower_censored,
        train.row_ids,
    ):
        checksum.update(np.asarray(v).tobytes())
    if train.interval.any():
        checksum.update(train.interval_log_upper.tobytes())
    assert fit["signature"]["input_array_sha256"] == checksum.hexdigest()
    lat = meta["vent_lonlat"][1]
    with np.load(dep) as f:
        draws, _, shape = selected(dict(f), 256)
    field = ExtentFields(
        "spherical-mixture",
        BearingField(draws, BearingSupport(train, lat), phases(shape)),
        train,
        lat,
    )
    raw = pd.DataFrame(
        dict(
            design="geographic",
            fold=fold,
            row_id=test.row_ids,
            exact=~test.censored,
            **scores(field, test),
        )
    )
    result, _ = predictive_summary(
        raw,
        [dict(design="geographic", fold=fold, fit_passed=fit["diagnostics"]["passed"])],
        calibration("spherical-mixture", meta["input_sha256"], exclude_slug="ytt"),
    )
    return result, dep, attempts, fit["diagnostics"]["passed"]


def prepare_spherical(work):
    """Replay the signed projection-dependent array identity in the sampling worker's runtime."""
    import pyproj

    case = next(r for r in datasets() if r["slug"] == "ytt")
    data, meta = audited_data(case["path"])
    for fold, tr, te in partitions(data, meta, case["path"], "geographic"):
        folder = work / "spherical" / "posteriors" / "validation" / f"fold-{fold}"
        if not folder.is_dir():
            continue
        frame, posterior, records, passed = sphere_draws(folder, tr, te, meta, fold)
        dest = work / "spherical-scored" / f"fold-{fold}"
        dest.mkdir(parents=True, exist_ok=True)
        frame.to_csv(
            dest / "heldout.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        receipt = dict(
            input_sha256=meta["input_sha256"],
            train=tr.row_ids.tolist(),
            test=te.row_ids.tolist(),
            posterior=posterior.name,
            attempts=[r.name for r in records],
            passed=passed,
            posterior_sha256=digest(posterior),
            heldout_sha256=digest(dest / "heldout.csv.gz"),
            sampling_run=46208818624,
            sampling_revision="7d077cb8c6e1f5d03668248c77e04834358b96dd",
            pyproj=pyproj.__version__,
            proj=pyproj.proj_version_str,
        )
        (dest / "scoring.json").write_text(json.dumps(receipt, indent=2) + "\n")


def nested_partition(work, fold):
    key = f"fold-{fold}"
    roots = [work / f"nested-part-{fold}" / "ytt", work / "nested" / "ytt"]
    for base in roots:
        for dst in (
            base,
            base / "refinement",
            base / "refinement-24576",
            base / "rejuvenation",
        ):
            path = dst / (key + ".json")
            if path.is_file():
                rec = json.loads(path.read_text())
                if rec["numerics"]["passed"] or dst.name == "rejuvenation":
                    return base, path, rec
    raise FileNotFoundError(f"Await production refinements for {key}")


def publish(work):
    case = next(r for r in datasets() if r["slug"] == "ytt")
    data, meta = audited_data(case["path"])
    fit = result_home(case) / FAMILY
    native = pd.read_csv(fit / "heldout.csv.gz")
    old = pd.read_csv(ROOT / "events.csv.gz")
    key = meta["input_sha256"]
    details = []
    tables = []
    source = set(json.loads((fit / "report.json").read_text())["fit"]["source_rows"])

    def events(name, frame, design, fold):
        t = frame.set_index("row_id").copy()
        if "principal_log_score" in t:
            t["log_score"], t["cdf"] = t.principal_log_score, t.principal_cdf
        ids = pd.Index(data.row_ids).get_indexer(t.index)
        if min(ids) < 0 or not t.index.is_unique:
            raise ValueError("Unmatched held sites")
        point = ~data.censored[ids]
        src = np.array([i in source for i in t.index])
        nll = -t.log_score.to_numpy()
        block = pd.DataFrame(
            dict(
                row_id=t.index,
                kind=np.where(
                    point, "point", np.where(data.interval[ids], "interval", "upper")
                ),
                nll=nll,
                cdf=t.cdf.to_numpy(),
                coverage50=np.where(point, t.cdf.between(0.25, 0.75), np.nan),
                coverage95=np.where(point, t.cdf.between(0.025, 0.975), np.nan),
                point_nll=np.where(point, nll, np.nan),
                bound_nll=np.where(~point, nll, np.nan),
                outside_nll=np.where(~src, nll, np.nan),
                local_nll=np.where(src, nll, np.nan),
                source_neighborhood=src,
                slug="ytt",
                design=design,
                fold=fold,
                family=name,
                input_sha256=key,
            )
        )
        tables.append(block)

    for (design, fold), frame in native.groupby(["design", "fold"]):
        events(FAMILY, frame, "radial" if design == "distal" else design, fold)
    for fold, tr, te in partitions(data, meta, case["path"], "geographic"):
        for family in ("directional", "nested-isopachs", "spherical-mixture"):
            out = OUT / "ytt-controls" / family / f"fold-{fold}"
            out.mkdir(parents=True, exist_ok=True)
            if family == "directional":
                root = work / "directional" / f"geographic-{fold}"
                path = root / "fit.json"
                r = json.loads(path.read_text())
                assert (
                    r["train_row_ids"] == tr.row_ids.tolist()
                    and r["test_row_ids"] == te.row_ids.tolist()
                )
                assert r["training_identity"] == observations_digest(tr) and r[
                    "test_identity"
                ] == observations_digest(te)
                frame = pd.read_csv(root / "scores.csv.gz")
                passed = bool(frame.fit_passed.all())
                dep = root / "field.npz"
                assert (
                    digest(dep) == r["packet_sha256"]
                    and digest(root / "scores.csv.gz") == r["scores_sha256"]
                )
                receipts = [path, root / "scores.csv.gz"]
            elif family == "nested-isopachs":
                base, path, r = nested_partition(work, fold)
                assert (
                    r["identity"]["input_sha256"] == key
                    and r["identity"]["train"] == tr.row_ids.tolist()
                )
                assert r["identity"]["test"] == te.row_ids.tolist()
                frame = pd.DataFrame(r["heldout"])
                dep = path.with_suffix(".npz")
                assert digest(dep) == r["posterior_sha256"]
                passed = r["numerics"]["passed"]
                for f in sorted(base.rglob(f"fold-{fold}.json")):
                    dest = out / "attempts" / f.relative_to(base)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dest)
                    for checkpoint in json.loads(f.read_text()).get("checkpoints", []):
                        if "packet" not in checkpoint:
                            continue
                        raw = f.parent / checkpoint["packet"]
                        assert digest(raw) == checkpoint["posterior_sha256"]
                        retained = dest.parent / checkpoint["packet"]
                        retained.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(raw, retained)
                receipts = [path]
            else:
                folder = (
                    work / "spherical" / "posteriors" / "validation" / f"fold-{fold}"
                )
                scored = work / "spherical-scored" / f"fold-{fold}"
                proof = json.loads((scored / "scoring.json").read_text())
                assert (
                    proof["input_sha256"] == key
                    and proof["train"] == tr.row_ids.tolist()
                    and proof["test"] == te.row_ids.tolist()
                )
                dep = folder / proof["posterior"]
                assert (
                    digest(dep) == proof["posterior_sha256"]
                    and digest(scored / "heldout.csv.gz") == proof["heldout_sha256"]
                )
                for name in proof["attempts"]:
                    archive = folder / Path(name).with_suffix(".npz")
                    assert (
                        digest(archive)
                        == json.loads((folder / name).read_text())["posterior_sha256"]
                    )
                    if archive != dep:
                        shutil.copyfile(archive, out / archive.name)
                frame = pd.read_csv(scored / "heldout.csv.gz")
                passed = proof["passed"]
                receipts = [
                    *(folder / f for f in proof["attempts"]),
                    scored / "scoring.json",
                    scored / "heldout.csv.gz",
                ]
            np.testing.assert_array_equal(frame.row_id, te.row_ids)
            events(family, frame, "geographic", fold)
            for f in receipts:
                shutil.copyfile(f, out / f.name)
            shutil.copyfile(dep, out / "posterior.npz")
            details.append(
                dict(
                    family=family,
                    fold=fold,
                    input_sha256=key,
                    train=tr.row_ids.tolist(),
                    test=te.row_ids.tolist(),
                    passed=bool(passed),
                    posterior_sha256=digest(dep),
                    selected_attempt=dep.relative_to(work).as_posix(),
                    files={
                        p.relative_to(out).as_posix(): digest(p)
                        for p in sorted(out.rglob("*"))
                        if p.is_file()
                    },
                )
            )
    artifact_list = json.loads((work / "spherical/artifacts.json").read_text())
    assert {a["name"] for a in artifact_list} == {
        f"posterior-ytt-fold-{k}" for k in range(4)
    }
    assert all(
        a["workflow_run"]["head_sha"] == "7d077cb8c6e1f5d03668248c77e04834358b96dd"
        for a in artifact_list
    )
    (OUT / "ytt-controls/spherical-mixture/workflow-artifacts.json").write_text(
        json.dumps(artifact_list, indent=2) + "\n"
    )
    all_new = pd.concat(tables)
    all_new.to_csv(
        OUT / "ytt-matched-events.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    (OUT / "ytt-controls" / "folds.json").write_text(
        json.dumps(details, indent=2) + "\n"
    )
    previous = old[
        (old.slug != "ytt")
        & old.family.isin(
            [FAMILY, "directional", "spherical-mixture", "nested-isopachs"]
        )
    ]
    both = pd.concat([previous, all_new])
    numeric = [
        "nll",
        "coverage50",
        "coverage95",
        "point_nll",
        "bound_nll",
        "outside_nll",
        "local_nll",
    ]
    block = (
        both[both.design == "geographic"]
        .groupby(["slug", "family", "fold"], as_index=False)[numeric]
        .mean()
    )
    case = block.groupby(["slug", "family"], as_index=False)[numeric].mean()
    block.to_csv(OUT / "geographic-blocks.csv", index=False)
    case.to_csv(OUT / "geographic-eruptions.csv", index=False)
    case.groupby("family")[numeric].mean().to_csv(OUT / "geographic-summary.csv")
    sensitivity = without_toba_warnings(block, details, numeric)
    sensitivity.to_csv(OUT / "geographic-toba-warning-sensitivity.csv")
    pivot = case.pivot(index="slug", columns="family", values="nll")
    rng = np.random.default_rng(43951)
    boot = rng.integers(0, len(pivot), (20000, len(pivot)))
    diffs = []
    for other in pivot:
        if other == FAMILY:
            continue
        diff = (pivot[FAMILY] - pivot[other]).to_numpy()
        limits = np.quantile(diff[boot].mean(axis=1), [0.025, 0.975])
        diffs.append(
            dict(
                comparator=other,
                paired_nll=diff.mean(),
                eruption_bootstrap_lo=limits[0],
                eruption_bootstrap_hi=limits[1],
            )
        )
    pd.DataFrame(diffs).to_csv(OUT / "geographic-differences.csv", index=False)


def without_toba_warnings(block, fits, numeric):
    """Keep the other eight editions intact and remove the same warned Toba folds for all methods."""
    warnings = {r["fold"] for r in fits if not r["passed"]}
    eligible = block[~(block.slug.eq("ytt") & block.fold.isin(warnings))]
    geographic_blocks = eligible[["slug", "fold"]].drop_duplicates()
    assert len(geographic_blocks) == 36 - len(warnings)
    result = (
        eligible.groupby(["slug", "family"])[numeric].mean().groupby("family").mean()
    )
    result["remaining_geographic_blocks"] = len(geographic_blocks)
    return result


def verify_current_controls(record, events):
    from .ytt_controls_map import verify_fields

    summary = json.loads((OUT / "ytt-controls/folds.json").read_text())
    data, meta = audited_data(record["path"])
    verify_fields(meta["input_sha256"])
    folds = {
        i: (tr, te)
        for i, tr, te in partitions(data, meta, record["path"], "geographic")
    }
    assert {(r["family"], r["fold"]) for r in summary} == {
        (family, n)
        for family in ("directional", "nested-isopachs", "spherical-mixture")
        for n in folds
    }
    for run in summary:
        family, n = run["family"], run["fold"]
        parent = OUT / "ytt-controls" / family / f"fold-{n}"
        assert run["input_sha256"] == meta["input_sha256"]
        assert all(digest(parent / k) == v for k, v in run["files"].items())
        assert digest(parent / "posterior.npz") == run["posterior_sha256"]
        tr, te = folds[n]
        assert (
            run["train"] == tr.row_ids.tolist() and run["test"] == te.row_ids.tolist()
        )
        if family == "nested-isopachs":
            native = json.loads((parent / f"fold-{n}.json").read_text())
            assert native["posterior_sha256"] == run["posterior_sha256"]
            saved = pd.DataFrame(native["heldout"])
            logp = saved.log_score
            cdf = saved.cdf
        else:
            saved = pd.read_csv(
                parent
                / ("scores.csv.gz" if family == "directional" else "heldout.csv.gz")
            )
            logp = saved.principal_log_score
            cdf = saved.principal_cdf
        block = (
            events[
                (events.family == family)
                & (events.design == "geographic")
                & (events.fold == n)
            ]
            .set_index("row_id")
            .loc[saved.row_id]
        )
        np.testing.assert_allclose(block.nll, -logp, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(block.cdf, cdf, rtol=1e-9, atol=1e-10)
    original = pd.read_csv(ROOT / "events.csv.gz")
    combined = pd.concat([events, original[original.slug != record["slug"]]])
    native_summary = (
        combined[combined.design.eq("geographic")]
        .groupby(["family", "slug", "fold"])[["nll", "coverage95"]]
        .mean()
    )
    native_summary = (
        native_summary.groupby(["family", "slug"]).mean().groupby("family").mean()
    )
    published = pd.read_csv(OUT / "geographic-summary.csv").set_index("family")
    np.testing.assert_allclose(
        native_summary.loc[published.index, ["nll", "coverage95"]],
        published[["nll", "coverage95"]],
        rtol=1e-9,
    )
    retained = pd.read_csv(OUT / "geographic-toba-warning-sensitivity.csv").set_index(
        "family"
    )
    current_blocks = pd.read_csv(OUT / "geographic-blocks.csv")
    sensitivity = without_toba_warnings(current_blocks, summary, ["nll", "coverage95"])
    np.testing.assert_allclose(
        retained.loc[sensitivity.index, sensitivity.columns], sensitivity, rtol=1e-9
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument(
        "--spherical-only",
        action="store_true",
        help="Score retrieved Actions posteriors in their original PROJ build",
    )
    args = parser.parse_args()
    (prepare_spherical if args.spherical_only else publish)(args.work)
