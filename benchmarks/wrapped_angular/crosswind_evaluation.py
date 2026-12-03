"""Pair current wrapped posteriors and the three geographic controls by physical held-out row."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.continuation_scores import score_events
from benchmarks.wrapped_angular.crosswind import EUROPE, STUDY, input_path
from benchmarks.wrapped_angular.source_continuation import STUDY as PREVIOUS
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.validation import partitions

CONTROL = "upwind-continuation"
FAMILIES = ("directional", "spherical-mixture", "nested-isopachs")
REVIEWED = (*EUROPE, "ytt")
EVENTS = [
    "row_id",
    "kind",
    "log_score",
    "cdf",
    "design",
    "fold",
    "family",
    "case",
    "input_sha256",
    "fit_passed",
]


def store_events(frame, path):
    frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})


def peer_events(root, slug, identity, train, test, fold):
    tables = []
    for family in FAMILIES:
        folder = root / f"geographic-{slug}-{family}-{fold}"
        payload = json.loads((folder / "evidence.json").read_text())
        assert payload["input_sha256"] == identity and payload["case"] == slug and payload["family"] == family
        assert payload["train"] == train.row_ids.tolist() and payload["test"] == test.row_ids.tolist()
        assert payload["events_sha256"] == sha256((folder / "events.csv").read_bytes()).hexdigest()
        assert payload["fit_sha256"] == sha256((folder / payload["fit_file"]).read_bytes()).hexdigest()
        table = pd.read_csv(folder / "events.csv").assign(
            design="geographic",
            fold=fold,
            family=family,
            case=slug,
            input_sha256=identity,
            fit_passed=payload["fit_passed"],
        )
        np.testing.assert_array_equal(table.row_id, test.row_ids)
        tables.append(table[EVENTS])
    return pd.concat(tables)


def archive_peers(root, output):
    """Keep the scored sites and every solver receipt from the three newly matched editions."""
    entries = []
    with ZipFile(output / "peer-diagnostics.zip", "w") as archive:
        for slug in REVIEWED:
            for family in FAMILIES:
                for fold in range(4):
                    folder = root / f"geographic-{slug}-{family}-{fold}"
                    evidence = json.loads((folder / "evidence.json").read_text())
                    prefix = f"{slug}/{family}/fold-{fold}/"
                    diagnostics = sorted((folder / "fits").rglob("*.json"))
                    for file in [folder / "events.csv", folder / "evidence.json", *diagnostics]:
                        entry = ZipInfo(prefix + file.relative_to(folder).as_posix())
                        entry.compress_type = ZIP_DEFLATED
                        archive.writestr(entry, file.read_bytes())
                    artifact = folder / ".zip-identity"
                    entries.append(
                        dict(
                            **evidence,
                            artifact=json.loads(artifact.read_text()) if artifact.is_file() else None,
                            diagnostic_file=prefix + evidence["fit_file"],
                            diagnostic_sha256=evidence["fit_sha256"],
                        )
                    )
    (output / "peer-receipts.json").write_text(json.dumps(entries, indent=2) + "\n")


def collect(work, peers, output, candidate):
    old = pd.read_csv(PREVIOUS / "heldout.csv.gz")
    old = old[old.continuation == CONTROL].rename(columns={"continuation": "family"})
    old_peers = pd.read_csv(PREVIOUS / "peer-heldout.csv.gz")
    checks = pd.read_csv(PREVIOUS / "fold-numerics.csv")
    old = old.merge(
        checks[checks["mode"] == CONTROL][["case", "design", "fold", "passed"]],
        on=["case", "design", "fold"],
        validate="many_to_one",
    ).rename(columns={"passed": "fit_passed"})
    frames, receipts, fits = [], [], []
    for record in datasets():
        slug = record["slug"]
        path = input_path(record)
        data, meta = audited_data(path)
        identity = meta["input_sha256"]
        deletions = {}
        for design in ("geographic", "quadrants", "distal"):
            for k, tr, te in partitions(data, meta, path, design):
                if tr is None or not len(tr.xy) or not len(te.xy):
                    continue
                deletions[f"{design}-{k}"] = dict(train=tr.row_ids.tolist(), test=te.row_ids.tolist())
                if design == "geographic" and slug in REVIEWED:
                    frames.append(peer_events(peers, slug, identity, tr, te, k))
        if slug not in REVIEWED:
            frames.append(old_peers.loc[old_peers.case == slug, EVENTS])
        for mode in (CONTROL, candidate):
            if mode == CONTROL and slug not in EUROPE:
                frames.append(old.loc[old.case == slug, EVENTS])
                continue
            folder = work / slug / mode
            receipt = json.loads((folder / "fit.json").read_text())
            assert receipt["input_sha256"] == identity and receipt["folds"] == deletions
            fits.append({k: v for k, v in receipt.items() if k != "folds"})
            events = (
                pd.read_csv(folder / "heldout.csv.gz")
                .rename(columns={"continuation": "family"})
                .assign(case=slug)
            )
            nums = receipt["fold_checks"]
            events["fit_passed"] = [nums[f"{d}-{k}"]["passed"] for d, k in zip(events.design, events.fold)]
            frames.append(events[EVENTS])
        receipts.append(dict(case=slug, input_sha256=identity, sites=len(data.xy), folds=deletions))
    events = pd.concat(frames, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    store_events(events, output / "heldout.csv.gz")
    (output / "partitions.json").write_text(json.dumps(receipts, indent=2) + "\n")
    (output / "fit-checks.json").write_text(json.dumps(fits, indent=2) + "\n")
    archive_peers(peers, output)
    return summarise(events, receipts, output, candidate)


def summarise(events, receipts, output, candidate):
    results = []
    for receipt in receipts:
        case = events[events.case == receipt["case"]]
        assert (case.input_sha256 == receipt["input_sha256"]).all()
        for key, blocks in receipt["folds"].items():
            design, k = key.rsplit("-", 1)
            part = case[(case.design == design) & (case.fold == int(k))]
            families = {candidate, CONTROL, *FAMILIES} if design == "geographic" else {candidate, CONTROL}
            assert set(part.family) == families
            for family, rows in part.groupby("family"):
                np.testing.assert_array_equal(np.sort(rows.row_id), np.sort(blocks["test"]))
                assert np.isfinite(rows[["log_score", "cdf"]]).all().all() and rows.cdf.between(0, 1).all()
                results.append(
                    dict(
                        case=receipt["case"],
                        design=design,
                        fold=int(k),
                        family=family,
                        passed=bool(rows.fit_passed.all()),
                        **score_events(rows),
                    )
                )
    blocks = pd.DataFrame(results)
    scores = blocks.groupby(["case", "design", "family"], as_index=False).agg(
        nll=("nll", "mean"),
        coverage50=("coverage50", "mean"),
        coverage95=("coverage95", "mean"),
        blocks=("fold", "size"),
        passed=("passed", "sum"),
        sites=("sites", "sum"),
    )
    pairs = []
    for design, part in scores.groupby("design"):
        tab = part.pivot(index="case", columns="family", values="nll")
        delta = (tab[candidate] - tab[CONTROL]).to_numpy()
        samples = np.random.default_rng(74109).choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        pairs.append(
            dict(
                design=design,
                previous=tab[CONTROL].mean(),
                candidate=tab[candidate].mean(),
                delta=delta.mean(),
                q025=lo,
                q975=hi,
                improved=int(sum(delta < 0)),
                cases=len(delta),
            )
        )
    blocks.to_csv(output / "blocks.csv", index=False)
    scores.to_csv(output / "scores.csv", index=False)
    pd.DataFrame(pairs).to_csv(output / "paired-summary.csv", index=False)
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--peers", required=True, type=Path)
    p.add_argument("--output", type=Path, default=STUDY)
    p.add_argument("--candidate", required=True)
    a = p.parse_args()
    collect(a.work, a.peers, a.output, a.candidate)
