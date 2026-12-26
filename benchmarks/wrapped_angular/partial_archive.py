"""Read the registered partial-section forecasts without a live fit or numerical dependencies."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "comparisons/wrapped-angular-covariance"
HERE = BASE / "partial-exposure"
ENGINE = "4e300b4163de971313831be811a5fd9cfca8abf7d96df1abc9ec26512f74e571"
STUDY = {
    "partial_trial.py": "99009f4920af838e389b68b85f766ce1d77f62badd278f75d23743410a09706e",
    "partial_exposure.py": "1724b0863993ff8146d52f24daee7d5380b06650bc4a5c75c32e791d49a2c626",
}
CASES = {
    "mount-st-helens-1980": (
        "mount-st-helens-1980-reinspection",
        "abb47e6ee40811288e1a4537c7fdde727841125d92344cb4aac39d83bc4e28ca",
        206,
        20,
        "crosswind-polar",
    ),
    "tajogaite-2021": (
        "tajogaite-2021-field-surveys",
        "8a8cecf35cfec06baba2ceb60fc9f4d50d2214a2974dbc24b6c8d74705c48cfe",
        282,
        20,
        "local-direction",
    ),
    "chaiten-2008": (
        "chaiten-2008-composite",
        "ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b",
        328,
        36,
        "local-direction",
    ),
}
LAWS = "point", "threshold", "uniform", "high"
DESIGNS = {"geographic": 4, "quadrants": 4, "distal": 1}
EMPTY = ("mount-st-helens-1980", "quadrants-2")
ARCHIVE = "fits.jsonl.gz"


def folds():
    return ["all"] + [f"{d}-{i}" for d, n in DESIGNS.items() for i in range(n)]


def roster():
    return [(s, f, l) for s in CASES for f in folds() if (s, f) != EMPTY for l in LAWS]


def need(x, message):
    if not x:
        raise ValueError(message)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def filename(s, f, l):
    return Path(s) / "p12" / l / (f + ".json.gz")


def recorded(src):
    if src.is_dir():
        for key in roster():
            yield gzip.decompress((src / filename(*key)).read_bytes())
        return
    with gzip.open(src, "rb") as fh:
        for raw in fh:
            need(raw.endswith(b"\n"), "Truncated record")
            yield raw[:-1]


def decode(raw, key):
    s, f, l = key
    d = json.loads(raw)
    need(canonical(d) == raw and set(d) == {"data", "sha256"}, "Unexpected checkpoint format")
    need(digest(canonical(d["data"])) == d["sha256"], "Incorrect checkpoint digest")
    info = d["data"]["identity"]
    identity = dict(
        case=s,
        fold=f,
        law=l,
        backend="accelerated",
        power=12,
        continuation=CASES[s][4],
        input_sha256=CASES[s][1],
        engine_sha256=ENGINE,
        study=STUDY,
    )
    need(
        set(info) == set(identity) | {"training_rows", "target_rows"}
        and all(info[k] == v for k, v in identity.items()),
        "Wrong experiment, fit order or engine",
    )
    return d["data"]


def check_close(a, b, tolerance, message):
    err = abs(a - float(b))
    need(err < tolerance, f"{message} ({err})")
    return err


def references(slug):
    return (
        BASE / "chaiten-west/before"
        if slug == "chaiten-2008"
        else ROOT / "eruptions" / slug / "results/wrapped-angular-covariance"
    )


def evidence(slug):
    stem, sha, n, mins, _ = CASES[slug]
    file = ROOT / ("data/inputs" if slug == "mount-st-helens-1980" else "data/replay") / (stem + "-fitting.csv")
    need(digest(file.read_bytes()) == sha, "Input edition changed")
    with file.open(encoding="utf-8-sig", newline="") as fh:
        rows = dict(enumerate(csv.DictReader(fh), 2))
    need(
        len(rows) == n and sum(bool(r["Reported_lower_limit_cm"]) for r in rows.values()) == mins,
        "Survey roster",
    )
    return rows


def observation(row):
    kind = {"measurement": "point", "interval": "interval", "upper_limit": "upper"}[row["Kind"]]
    x = float(row[dict(point="Thickness", interval="Lower_cm", upper="Limit_cm")[kind]])
    if row["Reported_lower_limit_cm"]:
        need(kind == "point" and float(row["Reported_lower_limit_cm"]) == x, "Non-matching minimum")
        kind = "minimum"
    return kind, math.log(x)


def sources(slug):
    directory = references(slug)
    fit = json.loads((directory / "report.json").read_bytes())
    need(fit["input_sha256"] == CASES[slug][1], "Release edition changed")
    integral = json.loads((directory / "earth-integrals.json").read_bytes())
    tests = json.loads((directory / "partitions.json").read_bytes())
    expected = set(folds()) - {"all"}
    if slug == EMPTY[0]:
        expected.remove(EMPTY[1])
    need(set(tests) == expected, "Different split names")
    full = fit["fit"]["training_rows"]
    tests["all"] = {"fit": fit["fit"], "train": full, "test": full}
    predictions = {}
    for name in ("measured-sites", "heldout"):
        with gzip.open(directory / (name + ".csv.gz"), "rt", newline="") as fh:
            for r in csv.DictReader(fh):
                fold = "all" if name == "measured-sites" else r["design"] + "-" + r["fold"]
                k = fold, int(r["row_id"])
                need(k not in predictions, "Repeated baseline")
                predictions[k] = r
    return tests, predictions, integral


def compare_point(key, res, ref, members, checks, integral):
    slug, fold, _law = key
    pred = res["predictions"]
    peak = 0.0
    for j, i in enumerate(members["test"]):
        r = ref.pop((fold, i))
        kind = pred["kind"][j]
        need(r["kind"] == ("point" if kind == "minimum" else kind), "Baseline interpretation")
        for tag, col in (
            ("primary", "primary_median_cm"),
            ("bed", "bed_median_cm"),
            ("historical_score", "log_score"),
            ("cdf", "cdf"),
        ):
            wanted = float(r[col])
            if col.endswith("_cm"):
                wanted = math.log(wanted)
            peak = max(peak, check_close(pred[tag][j], wanted, 1e-7, f"{slug}/{fold}/{i}/{col}"))
    numeric = res["detail"]
    for k in ("proposed", "refined", "retained"):
        need(numeric[k] == members["fit"][k], f"Changed {slug} {fold} {k} counts")
    relative = None
    if fold == "all":
        relative = max(abs(a / b - 1) for a, b in zip(res["volumes"], integral["volumes_km3"], strict=True))
        need(relative < 1e-6, "Baseline map")
    checks.append(
        dict(
            case=slug,
            fold=fold,
            train=len(members["train"]),
            test=len(members["test"]),
            retained=numeric["retained"],
            max_abs_error=peak,
            max_relative_volume_error=relative,
        )
    )


def numerical(res):
    d = res["detail"]
    c = d["corrections"]
    ess = min(i["relative_ess"] for i in c)
    z = [i["log_evidence_correction"] for i in c]
    spread = max(z) - min(z)
    mass, r = d["screen_mass_retained"], d["max_ep_residual"]
    passed = mass >= 0.99998 and r < 3e-6 and ess >= 0.1 and spread < 0.1
    need(
        res["checks"]
        == dict(
            min_relative_ess=ess,
            screen_retained=mass,
            max_ep_residual=r,
            log_evidence_scramble_range=spread,
            passed=passed,
        ),
        "Inconsistent diagnostic",
    )
    if "volumes" in res:
        v = res["volumes"]
        need(0 < v[0] <= v[1] <= v[2], "Invalid quartile integral")
        for total, coarse, error in zip(
            v, zip(*res["maps"][-2], strict=True), res["refinement"], strict=True
        ):
            check_close(abs(math.fsum(coarse) / total - 1), error, 1e-11, "Integration refinement")
        need(res["map_passed"] == (max(res["refinement"]) < 0.01), "Map status")


def validate(key, record, source, rows, checks):
    slug, f, l = key
    info, res = record["identity"], record["result"]
    tests, refs, integral = source
    numerical(res)
    p = res["predictions"]
    members = tests[f]
    for a, b in (("training_rows", "train"), ("target_rows", "test")):
        ids = info[a]
        need(ids == members[b] and len(ids) == len(set(ids)) and set(ids) <= set(rows), "Sample membership")
    train, target = set(info["training_rows"]), info["target_rows"]
    need(train == set(rows) if f == "all" else not train.intersection(target), "Train/test separation")
    if f == "all":
        need(set(target) == set(rows) and len(res["volumes"]) == 3, "Full fit")
        for total, slabs in zip(res["volumes"], zip(*res["maps"][-1], strict=True), strict=True):
            check_close(math.fsum(slabs) / total, 1, 1e-10, "Map sum")
    numeric = set(p) - {"kind"}
    need(numeric == {"observed", "primary", "bed", "score", "historical_score", "cdf"}, "Prediction schema")
    need(
        all(len(v) == len(target) for v in p.values())
        and all(math.isfinite(x) for k in numeric for x in p[k]),
        "Invalid predictions",
    )
    for j, i in enumerate(target):
        kind, value = observation(rows[i])
        need(p["kind"][j] == kind, "Wrong qualification")
        check_close(p["observed"][j], value, 1e-10, "Observed log value")
        cdf, score = p["cdf"][j], p["score"][j]
        need(0 <= cdf <= 1 + 1e-12, "CDF outside range")
        if kind != "minimum":
            check_close(p["historical_score"][j], score, 1e-10, "Unexpected score change")
        if kind in ("minimum", "upper"):
            check_close(math.exp(score), 1 - cdf if kind == "minimum" else cdf, 1e-10, "Tail probability")
        if kind != "point":
            need(score < 1e-10, "Bound probability above one")
    if l == "point":
        compare_point(key, res, refs, members, checks, integral)


def read(src):
    all_refs = {s: sources(s) for s in CASES}
    rows = {s: evidence(s) for s in CASES}
    checks = []
    fits = {}
    for key, raw in zip(roster(), recorded(src), strict=True):
        x = decode(raw, key)
        validate(key, x, all_refs[key[0]], rows[key[0]], checks)
        fits[key] = x
    need(not any(t[1] for t in all_refs.values()), "Extra baseline forecasts")
    return fits, checks


def pack(fits):
    def row(key):
        data = fits[key]
        return canonical(dict(data=data, sha256=digest(canonical(data)))) + b"\n"

    return b"".join(map(row, roster()))


def restore(fits, path):
    path.mkdir(parents=True, exist_ok=False)
    for key, raw in zip(roster(), pack(fits).splitlines(), strict=True):
        target = path / filename(*key)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as fh:
            fh.write(gzip.compress(raw, mtime=0))
    need(read(path)[0] == fits, "Restored records differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=HERE / ARCHIVE, help="Archive or original fit directory"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--restore", type=Path, help="Extract verified fits to a new directory")
    group.add_argument("--save", type=Path, help="Create a new compressed archive")
    args = parser.parse_args()
    fits, checks = read(args.source)
    if args.restore:
        restore(fits, args.restore)
    if args.save:
        with args.save.open("xb") as stream:
            stream.write(gzip.compress(pack(fits), mtime=0))
        need(read(args.save)[0] == fits, "Saved records differ")
    print(
        f"Verified {len(fits)} fits, {len(checks)} baseline comparisons, "
        f"{sum(row['test'] for row in checks)} baseline predictions"
    )
    print("Uncompressed records SHA-256", digest(pack(fits)))


if __name__ == "__main__":
    main()
