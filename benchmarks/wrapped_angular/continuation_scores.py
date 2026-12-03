"""Compare identical held-out rows and full training partitions in the two wrapped workflows."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from benchmarks.publication import result_home
from benchmarks.wrapped_angular.source_continuation import STUDY, study_input, study_record
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.validation import partitions

COMPARISON_REVISION = "de84842fbcd3ba473407c97f0c151c9409557097"
NATIVE_PEERS = {
    "directional": ("directional/multiscale/heldout.csv.gz", "principal_log_score", "principal_cdf"),
    "spherical-mixture": ("spherical-mixture/extent/heldout.csv.gz", "principal_log_score", "principal_cdf"),
    "nested-isopachs": ("nested-isopachs/footprints/heldout.csv.gz", "log_score", "cdf"),
}


def score_events(events):
    point = events.kind == "point"
    return dict(
        sites=len(events),
        points=int(point.sum()),
        nll=-events.log_score.mean(),
        coverage50=events.cdf[point].between(0.25, 0.75).mean(),
        coverage95=events.cdf[point].between(0.025, 0.975).mean(),
    )


def native_statuses(report_bytes, family, case, input_hash, expected):
    report = json.loads(report_bytes)
    if report["input_sha256"] != input_hash:
        raise ValueError(f"The {family} fit and input identities differ for {case}")
    if family == "nested-isopachs":
        fits = {
            int(key.removeprefix("fold-")): v for key, v in report["fits"].items() if key.startswith("fold-")
        }
    else:
        fits = {int(v["fold"]): v for v in report["folds"] if v["design"] == "geographic"}
    statuses = {}
    for fold, fit in fits.items():
        fields = ("train_row_ids", "test_row_ids") if family == "directional" else ("train", "test")
        for identity, key in zip(("train", "test"), fields, strict=True):
            np.testing.assert_array_equal(
                np.sort(fit[key]), np.sort(expected[f"geographic-{fold}"][identity])
            )
        statuses[fold] = fit["fit_passed"] if family == "spherical-mixture" else fit["passed"]
    return statuses


def peer_scores(record, events, input_hash, expected):
    slug = record["slug"]
    keys = ["fold", "row_id"]
    rows = events.query('design == "geographic"')[keys + ["kind"]].sort_values(keys)
    extra = []
    if slug == "ytt":
        # The earlier 109-site controls used a different numerical Malawi bound.
        return extra
    if slug in ("sakurajima-anei", "sakurajima-bunmei", "laacher-see", "campanian-ignimbrite"):

        def at_revision(path):
            return subprocess.check_output(["git", "show", f"{COMPARISON_REVISION}:{path}"])

        if sha256(at_revision("data/" + record["file"])).hexdigest() != input_hash:
            raise ValueError(f"Different comparator edition for {slug}")
        for family, (file, score, cdf) in NATIVE_PEERS.items():
            root = f"eruptions/{slug}/results/"
            report_bytes = at_revision(root + str(Path(file).with_name("report.json")))
            statuses = native_statuses(report_bytes, family, slug, input_hash, expected)
            b = at_revision(root + file)
            table = pd.read_csv(BytesIO(gzip.decompress(b)))
            if "design" in table:
                table = table[table.design == "geographic"]
            table = (
                table[keys + [score, cdf]].rename(columns={score: "log_score", cdf: "cdf"}).sort_values(keys)
            )
            np.testing.assert_array_equal(table[keys], rows[keys])
            table["fit_passed"] = table.fold.map(statuses)
            table["fit_report_sha256"] = sha256(report_bytes).hexdigest()
            extra.append(
                table.merge(rows, on=keys, validate="one_to_one").assign(
                    family=family, data_sha256=input_hash, prediction_sha256=sha256(b).hexdigest()
                )
            )
    else:
        path = STUDY.parent / "events.csv.gz"
        table = pd.read_csv(path)
        table = table[(table.slug == slug) & (table.design == "geographic") & table.family.isin(NATIVE_PEERS)]
        if not (table.input_sha256 == input_hash).all() or set(table.family) != set(NATIVE_PEERS):
            raise ValueError(f"Different comparator edition for {slug}")
        checks = pd.read_csv(STUDY.parent / "current-control-checks.csv")
        for family, part in table.groupby("family"):
            part = part.sort_values(keys)
            statuses = checks[(checks.slug == slug) & (checks.family == family)].set_index("fold").passed
            local_report = result_home(record) / Path(NATIVE_PEERS[family][0]).with_name("report.json")
            proof = None
            if local_report.is_file():
                report = local_report.read_bytes()
                statuses = native_statuses(report, family, slug, input_hash, expected)
                proof = sha256(report).hexdigest()
            np.testing.assert_array_equal(part[keys], rows[keys])
            extra.append(
                part[keys + ["cdf"]].assign(
                    log_score=-part.nll,
                    kind=rows.kind.to_numpy(),
                    fit_passed=part.fold.map(statuses),
                    fit_report_sha256=proof,
                    family=family,
                    data_sha256=input_hash,
                    prediction_sha256=sha256(path.read_bytes()).hexdigest(),
                )
            )
    return extra


def summarise(work, out, candidate):
    out.mkdir(parents=True, exist_ok=True)
    results, published, receipts, observations, peer_events = [], [], [], [], []
    for current in datasets():
        record = study_record(current)
        slug = record["slug"]
        path = study_input(record)
        data, meta = audited_data(path)
        identity = meta["input_sha256"]
        expected = {}
        for design in ("geographic", "quadrants", "distal"):
            for k, tr, te in partitions(data, meta, path, design):
                if tr is not None and len(tr.xy) and len(te.xy):
                    expected[f"{design}-{k}"] = {"train": tr.row_ids.tolist(), "test": te.row_ids.tolist()}
        for mode in ("original", candidate):
            folder = work / slug / mode
            receipt = json.loads((folder / "fit.json").read_text())
            assert receipt["folds"] == expected and receipt["input_sha256"] == identity
            receipts.append(
                dict(
                    case=slug,
                    **{
                        k: receipt[k]
                        for k in (
                            "mode",
                            "input_sha256",
                            "sampling_radius_km",
                            "numerics",
                            "source_rows",
                            "regional_rows",
                            "conditional_source",
                        )
                    },
                )
            )
            held = pd.read_csv(folder / "heldout.csv.gz")
            assert (held.input_sha256 == identity).all()
            observations.append(held.assign(case=slug))
            for (design, k), part in held.groupby(["design", "fold"]):
                np.testing.assert_array_equal(
                    np.sort(part.row_id), np.sort(expected[f"{design}-{k}"]["test"])
                )
                results.append(
                    dict(
                        case=slug,
                        design=design,
                        fold=k,
                        family=mode,
                        input_sha256=identity,
                        **score_events(part),
                    )
                )
            if mode == "original":
                for peer in peer_scores(record, held, identity, expected):
                    peer_events.append(peer.assign(case=slug, design="geographic"))
                    for k, part in peer.groupby("fold"):
                        published.append(
                            dict(
                                case=slug,
                                design="geographic",
                                fold=k,
                                family=part.family.iloc[0],
                                input_sha256=identity,
                                prediction_sha256=part.prediction_sha256.iloc[0],
                                fit_passed=part.fit_passed.iloc[0],
                                **score_events(part),
                            )
                        )
    measured = pd.concat(observations, ignore_index=True)
    measured.to_csv(out / "heldout.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.concat(peer_events, ignore_index=True).rename(columns={"data_sha256": "input_sha256"}).to_csv(
        out / "peer-heldout.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    blocks = pd.DataFrame(results + published)
    blocks.to_csv(out / "blocks.csv", index=False)
    summary = blocks.groupby(["case", "design", "family", "input_sha256"], as_index=False).agg(
        sites=("sites", "sum"),
        blocks=("fold", "count"),
        nll=("nll", "mean"),
        coverage50=("coverage50", "mean"),
        coverage95=("coverage95", "mean"),
    )
    summary.to_csv(out / "scores.csv", index=False)
    # Resample whole eruptions so repeated spatial deletions from one survey
    # do not masquerade as independent examples of method generalization.
    differences = []
    for design, part in summary.groupby("design"):
        tab = part.pivot(index="case", columns="family", values="nll")
        delta = (tab[candidate] - tab["original"]).to_numpy()
        picks = np.random.default_rng(74109).integers(len(delta), size=(10000, len(delta)))
        low, high = np.quantile(delta[picks].mean(axis=1), [0.025, 0.975])
        differences.append(
            dict(
                design=design,
                eruptions=len(delta),
                original=tab["original"].mean(),
                revised=tab[candidate].mean(),
                change=delta.mean(),
                paired_q025=low,
                paired_q975=high,
                improved=int((delta < 0).sum()),
            )
        )
    pd.DataFrame(differences).to_csv(out / "paired-summary.csv", index=False)
    kinds = measured.groupby(["case", "design", "continuation", "kind", "fold"], as_index=False).agg(
        observations=("row_id", "count"), mean_log_score=("log_score", "mean")
    )
    kinds["nll"] = -kinds.pop("mean_log_score")
    kinds.to_csv(out / "observation-kinds.csv", index=False)
    (out / "identities.json").write_text(json.dumps(receipts, indent=2, allow_nan=False) + "\n")


def preceding_ytt(path, out, candidate):
    """Match the existing three other global families on their exact 2 cm Malawi edition."""
    from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for

    data, meta = audited_data(path)
    peers = pd.read_csv(STUDY.parent / "global-volumes/ytt-matched-events.csv.gz")
    if not (peers.input_sha256 == meta["input_sha256"]).all():
        raise ValueError("The preceding YTT controls require their own audited input")
    source = source_for(meta, data)
    records = []
    for k, train, test in partitions(data, meta, path, "geographic"):
        _, _, values, _ = fit(
            train, meta["vent_lonlat"][1], source, target=test, continuation=candidate, refined_source=False
        )
        new = pd.DataFrame(values)
        records.append(dict(fold=k, family=candidate, **score_events(new)))
        for family, part in peers[(peers.fold == k) & (peers.design == "geographic")].groupby("family"):
            np.testing.assert_array_equal(np.sort(part.row_id), np.sort(test.row_ids))
            part = part.assign(log_score=-part.nll)
            records.append(dict(fold=k, family=family, **score_events(part)))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).assign(input_sha256=meta["input_sha256"]).to_csv(
        out / "preceding-ytt.csv", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--work", type=Path)
    group.add_argument("--preceding-ytt", type=Path)
    p.add_argument("--output", type=Path, default=STUDY)
    p.add_argument("--candidate", default="upwind-continuation")
    a = p.parse_args()
    if a.preceding_ytt:
        preceding_ytt(a.preceding_ytt, a.output, a.candidate)
    else:
        summarise(a.work, a.output, a.candidate)
