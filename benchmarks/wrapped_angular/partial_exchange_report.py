"""Cross-check both Davis station controls and extract paired score and error effects."""

import argparse
import gzip
import json
import math
from pathlib import Path

from . import partial_archive as arch
from .partial_report import table, average, EXPERIMENT


CASE = "mount-st-helens-1980"
HERE = arch.HERE / "exchange"
JOB = "89c950829584c980368523eb401fb2da53fb4b6cce49bd9977b20eb0e2485652"
# The original JOB remains part of each archived identity. Only the trial
# module pin changed in the worker for the relocated input directories.
REPLAY_JOB = "758d3d4f8f99f258645980a40ec8fa4b0198a9f7dc492f9d978ccc676f2cfafe"
SETS = {"neither": [], "jd1": [96], "jd21": [115], "both": [96, 115]}
CONTROL = {"jd1": "distal-0", "jd21": "geographic-3"}
FIELDS = ("observed", "primary", "bed", "score", "historical_score", "cdf")


def design():
    path = arch.HERE / arch.ARCHIVE
    arch.need(arch.digest(gzip.decompress(path.read_bytes())) == EXPERIMENT, "Original records changed")
    arch.need(
        arch.digest(Path(__file__).with_name("partial_exchange.py").read_bytes()) == REPLAY_JOB, "Worker mismatch"
    )
    original, _ = arch.read(path)
    rows = arch.evidence(CASE)
    for k, site, depth in ((96, "MSH-JD1", "0.003"), (115, "MSH-JD21", "0.001")):
        arch.need((rows[k]["EvidenceID"], rows[k]["Thickness"]) == (site, depth), "Trace identity")
    reference = original[CASE, "all", "point"]["identity"]
    ids = reference["training_rows"]

    def indexed(f):
        return original[CASE, f, "point"]["identity"]

    common = set(indexed("geographic-3")["training_rows"]) & set(indexed("distal-0")["training_rows"])
    held = [i for i in ids if i not in common and i not in (96, 115)]
    arch.need(
        len(held) == 51 and len(common) == 153 and all(arch.observation(rows[i])[0] == "point" for i in held),
        "Unexpected measurement set",
    )
    for name, station in SETS.items():
        training = [i for i in ids if i in common or i in station]
        for law in arch.LAWS:
            info = dict(reference, fold=name, law=law, worker=JOB, training_rows=training, target_rows=held)
            old = None
            if name in CONTROL:
                old = original[CASE, CONTROL[name], law]
                z = old["identity"]
                arch.need(
                    z["training_rows"] == training and [i for i in z["target_rows"] if i in held] == held,
                    "Control members",
                )
            yield name, law, info, old, rows


def check(raw, info, ref, source):
    doc = json.loads(raw)
    arch.need(
        arch.canonical(doc) == raw
        and set(doc) == {"sha256", "data"}
        and doc["sha256"] == arch.digest(arch.canonical(doc["data"])),
        "Invalid receipt",
    )
    x = doc["data"]
    arch.need(x["identity"] == info, "Wrong exchange")
    res = x["result"]
    arch.need(set(res) == {"detail", "checks", "predictions"}, "Unexpected result fields")
    arch.numerical(res)
    arch.need(res["checks"]["passed"], "Numerical warning, withhold comparisons")
    d = res["detail"]
    arch.need(
        d["proposed"] == 225792 and 0 < d["retained"] <= d["refined"] <= d["proposed"],
        "Invalid screen counts",
    )
    p = res["predictions"]
    ids = info["target_rows"]
    arch.need(
        set(p) == {"kind", *FIELDS}
        and p["kind"] == ["point"] * len(ids)
        and all(len(p[k]) == len(ids) and all(map(math.isfinite, p[k])) for k in FIELDS),
        "Prediction schema",
    )
    for j, i in enumerate(ids):
        arch.need(
            abs(arch.observation(source[i])[1] - p["observed"][j]) < 1e-12
            and 0 <= p["cdf"][j] <= 1 + 1e-12
            and p["score"][j] == p["historical_score"][j],
            "Observation mismatch",
        )
    control = {}
    if ref is not None:
        compare = ref["result"]
        keys = ref["identity"]["target_rows"]
        arch.need(
            all(d[k] == compare["detail"][k] for k in ("retained", "refined", "proposed")),
            "Control screening",
        )
        for k in FIELDS:
            diff = max(abs(p[k][j] - compare["predictions"][k][keys.index(i)]) for j, i in enumerate(ids))
            arch.need(diff < 1e-7, "Failed control prediction")
            control[k] = diff
    return res, control


def single(p, j):
    y = p["observed"][j]
    return p["score"][j], abs(p["bed"][j] - y)


def read(folder):
    fits, controls, sites = [], [], []
    status = {}
    for name, law, info, original, rows in design():
        path = folder / (name + "-" + law + ".json.gz")
        r, ctl = check(gzip.decompress(path.read_bytes()), info, original, rows)
        if ctl:
            controls.append(dict(include=name, law=law, original=CONTROL[name], **ctl))
        p = r["predictions"]
        if law == "point":
            base = p
        ids = info["target_rows"]
        scores = []
        for j, i in enumerate(ids):
            s, e = single(p, j)
            b, h = single(base, j)
            scores.append((s, e, s - b, h - e))
            sites.append(
                dict(
                    include=name,
                    law=law,
                    row_id=i,
                    evidence_id=rows[i]["EvidenceID"],
                    observed_cm=rows[i]["Thickness"],
                    bed_log_cm=p["bed"][j],
                    cdf=p["cdf"][j],
                    log_score=s,
                    abs_log_error=e,
                    score_gain=s - b,
                    error_reduction=h - e,
                )
            )
        v, w, x, y = map(average, zip(*scores, strict=True))
        d = r["detail"]
        status[name, law] = (x, y)
        fits.append(
            dict(
                include=name,
                law=law,
                train=len(info["training_rows"]),
                test=len(ids),
                retained=d["retained"],
                **r["checks"],
                below=sum(q < 0.025 for q in p["cdf"]),
                above=sum(q > 0.975 for q in p["cdf"]),
                log_score=v,
                abs_log_error=w,
                score_gain=x,
                error_reduction=y,
            )
        )
    return fits, controls, sites, status


def effects(status):
    for law in arch.LAWS[1:]:
        for i, label in enumerate(("score_gain", "error_reduction")):
            neither, first, last, both = [status[k, law][i] for k in SETS]
            yield dict(
                law=law,
                metric=label,
                jd1_alone=first - neither,
                jd21_alone=last - neither,
                jd1_given_jd21=both - last,
                jd21_given_jd1=both - first,
                both_minus_neither=both - neither,
                interaction=math.fsum((both, -first, -last, neither)),
            )


def make(folder):
    overview, controls, sites, status = read(folder)
    return {
        key + ".csv": table(data)
        for key, data in dict(
            overview=overview, controls=controls, sites=sites, effects=list(effects(status))
        ).items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=HERE / "records")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    tables = make(args.records)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
    for name, data in tables.items():
        if args.export:
            (args.export / name).write_bytes(data)
        else:
            arch.need((HERE / name).read_bytes() == data, "Changed " + name)
        print(name, len(data.splitlines()) - 1)


if __name__ == "__main__":
    main()
