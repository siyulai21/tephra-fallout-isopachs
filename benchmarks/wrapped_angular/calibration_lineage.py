"""Verify 29 report lineages using immutable Git objects. No imports of fitting code, no refits."""

from argparse import ArgumentParser
from collections import Counter
import csv
from io import StringIO
import json
import math
from pathlib import Path

from .calibration_lineage_source import (
    BASE, EXPANSION, INFERRED, PREFIX, STAGES, alternatives, digest, git, historical, identities, included,
    read_files, require, source, tree,
)

POLAR, LOCAL = "crosswind-polar", "local-direction"
PROTOCOL = {POLAR: "wrapped-angular-dilution-v3", LOCAL: "wrapped-angular-local-direction-v6"}
PACKET = "results/wrapped-angular-covariance"
ARTIFACTS = ("partitions.json", "heldout.csv.gz", "posterior.npz")


def default(files):
    geometry = files[PREFIX+"models/wrapped_angular/geometry.py"]
    definitions = [line for line in geometry.splitlines() if line.startswith(b"DEFAULT_CONTINUATION = ")]
    require(len(definitions) == 1, "Ambiguous continuation default")
    if definitions[0].endswith(b"LOCAL_DIRECTION"):
        require(b'LOCAL_DIRECTION = "local-direction"' in geometry.splitlines(), "Unrecognized local mode")
        return LOCAL
    require(definitions[0] == b'DEFAULT_CONTINUATION = "crosswind-polar"', "Unrecognized polar mode")
    return POLAR


def support(fit):
    mode = fit["continuation"]
    value = float(fit.get("directional_support", 0.))
    require(mode in PROTOCOL and math.isfinite(value) and 0. <= value <= 1. and (value > 0.) == (mode == LOCAL),
            "Directional support and recorded continuation disagree")
    return value


def partitions(slug, report, folds):
    """Use the actual recorded mode on each split, including fallback within a local survey."""
    full = report["fit"]
    base = full["continuation"]
    require(PROTOCOL[base] == report["protocol"], "Wrong full-survey protocol")
    ids = set(full["training_rows"])
    require(len(ids) == len(full["training_rows"]) > 0, "Duplicate or absent observations")
    cap = support(full)
    for split, v in sorted(folds.items()):
        train, test, fit = v["train"], v["test"], v["fit"]
        require(train and test and fit["training_rows"] == train and not set(train).intersection(test)
                and len(train)+len(test) == len(set(train+test)) and set(train+test) <= ids,
                f"Bad row identity {slug}/{split}")
        value = support(fit)
        require(value <= cap+1e-12 and (value == 0. or cap > 0.), "Support increased after deletion")
        yield dict(slug=slug, split=split, training=len(train), held_out=len(test),
                   excluded=len(ids)-len(train)-len(test), full_mode=base, split_mode=fit["continuation"],
                   support=value)


def packet(root, archive, name):
    fields = [name] + [name.removesuffix("report.json")+suffix for suffix in ARTIFACTS]
    contents = read_files(root, {p: archive[p] for p in fields})
    report = json.loads(contents[name])
    require(report["family"] == "wrapped-angular-covariance" and report["observation_model"] == "all-site",
            "Unexpected observation model")
    for path, artifact in zip(fields[1:], ARTIFACTS, strict=True):
        require(digest(contents[path]) == report["artifacts_sha256"][artifact], f"Changed {path}")
    return report, digest(contents[name]), json.loads(contents[fields[1]])


def table_record(record, tables, expected):
    """Identity is the catalogue entry. Report and fitting bytes may coincide."""
    fitted = "data/"+record["file"]
    reported = "data/"+record["reported_file"] if "reported_file" in record else ""
    require(reported or record["slug"] == "tambora", "Missing reported table")
    require(fitted != reported and digest(tables[fitted]) == expected, "Changed fitted table")
    matches = {path for path, payload in tables.items() if digest(payload) == expected}
    require(matches <= {fitted, reported}, "Unexpected input alias")
    return dict(input_path=fitted, input_sha256=expected, reported_path=reported,
                reported_sha256=digest(tables[reported]) if reported else "",
                same_bytes=int(tables[reported] == tables[fitted]) if reported else "")


def inventory(root):
    rosters = historical(root)
    ids = {ref: identities(files) for ref, files in rosters.items()}
    by_hash = {v["engine_sha256"]: ref for ref, v in ids.items()}
    entries = tree(root, BASE, "eruptions/")
    inputs = tree(root, BASE, "data/inputs/")
    tables = read_files(root, {p: v for p, v in inputs.items() if p.endswith(".csv")})
    catalogue = git(root, "show", BASE+":data/datasets.json")
    require(digest(catalogue) == "22479b413eb0311d014f1c89713550d82758c950da82f6cea6403aec987579e9",
            "Changed archive catalogue")
    datasets = json.loads(catalogue)["datasets"]
    records = {x["slug"]: x for x in datasets}
    require(len(records) == len(datasets) == 29, "Incomplete archive catalogue")
    edits, reports, splits = {}, [], []
    for path in sorted(entries):
        if not path.endswith("/"+PACKET+"/report.json"):
            continue
        slug = path.split("/")[1]
        require(path == f"eruptions/{slug}/{PACKET}/report.json", "Unexpected packet path")
        report, sha, folds = packet(root, entries, path)
        table = table_record(records[slug], tables, report["input_sha256"])
        matched = by_hash[report["engine_sha256"]]
        revision = git(root, "log", "-1", "--format=%H", BASE, "--", path).decode().strip()
        if revision not in edits:
            at_edit = source(root, revision)
            edits[revision] = by_hash[identities(at_edit)["engine_sha256"]]
            require(at_edit == rosters[edits[revision]], "Unrecognized report-edit source")
        require(digest(git(root, "show", revision+":"+path)) == sha, "Wrong report edit")
        actual = report["fit"]["continuation"]
        require(actual != LOCAL or default(rosters[matched]) == LOCAL, "Unexpected local mode")
        parts = list(partitions(slug, report, folds))
        splits.extend(parts)
        artifact = report["artifacts_sha256"]
        reports.append(dict(
            slug=slug, last_report_edit=revision, roster_at_edit=edits[revision], matched_roster=matched,
            matches_edit=int(edits[revision] == matched), matches_archive=int(matched == STAGES[-1]),
            protocol=report["protocol"], full_mode=actual, support=support(report["fit"]),
            observations=len(report["fit"]["training_rows"]), populated_splits=len(parts),
            local_splits=sum(p["split_mode"] == LOCAL for p in parts), engine_sha256=report["engine_sha256"],
            report_sha256=sha, **table,
            partitions_sha256=artifact["partitions.json"], heldout_sha256=artifact["heldout.csv.gz"],
            posterior_sha256=artifact["posterior.npz"],
        ))
    counts = Counter(r["matched_roster"] for r in reports)
    require(len(reports) == 29 and len(splits) == 245 and len(counts) == 7, "Wrong historical coverage")
    members, summary = [], []
    for ref, files in rosters.items():
        summary.append(dict(roster=ref, source_commit=EXPANSION if ref == INFERRED else ref,
                            evidence="reconstructed" if ref == INFERRED else "committed",
                            model_default=default(files), matching_reports=counts[ref], **ids[ref]))
        for path, data in sorted(files.items()):
            members.append(dict(roster=ref, path=path, engine=int(included(path)), python=int(path.endswith(".py")),
                                bytes=len(data), sha256=digest(data)))
    return {"rosters": summary, "members": members, "reports": reports, "splits": splits,
            "alternatives": alternatives(rosters[EXPANSION], rosters[INFERRED])}


def encode(rows):
    text = StringIO(newline="")
    writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def run(root, output, verify):
    records = inventory(root)
    if not verify:
        output.mkdir(exist_ok=True, parents=True)
    for key, rows in records.items():
        path = output/(key+".csv")
        contents = encode(rows)
        if verify:
            require(contents == path.read_bytes(), f"Changed {key} inventory")
        else:
            with path.open("xb") as f:
                f.write(contents)
    print("Verified 29 reports, input tables, split records, forecast and posterior archives")
    print("Matched 24 reports to historical digest rosters and 5 to an inferred roster")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."), help="Local Git clone with history through 61df518f")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Compare existing CSVs to Git objects")
    args = parser.parse_args()
    run(args.repo, args.output, args.verify)
