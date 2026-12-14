"""Enumerate partial and complete Makuiwa correspondences under a fixed geometry protocol."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
import re

from benchmarks.european_airfall import ROOT, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_hoei_miyaji import REVIEW, as_csv, require

OUT = REVIEW/"makuiwa-assignment"
PROTOCOL = OUT/"PROTOCOL.md"
DIGEST = "9460f5cb817a690d9581ad789c90a871bae0fca2cd4da228bfa14ad2e02269cf"
PRIOR = {"B060": "MK4", "B065": "MK5", "B067": "MK2"}
LABELS = ("MK1", "MK2", "MK3", "MK4", "MK5")
METRICS = ("squared_cm2", "absolute_cm", "maximum_cm", "shape_cm")
SUBSETS = tuple(s for n in range(4) for s in combinations(PRIOR, n))
SOURCE = ("exclude_2500", "leave_self", "graticule", "all_ties")
TARGET = ("GSI", "GLO30", "KML", "1985_NW", "1985_SE")


def read():
    require(sha256(PROTOCOL.read_bytes()).hexdigest() == DIGEST, "Protocol changed")
    items = re.findall(r"\| `([^`]+\.csv)` \| `([a-f0-9]{64})` \|", PROTOCOL.read_text(encoding="utf8"))
    require(len(items) == 5, "Review preregistered inputs")
    inputs = {}
    for name, digest in items:
        path = ROOT/"data/audits"/name
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Review {name}")
        inputs[name.split("/", 1)[1]] = read_csv(path)
    return inputs


def ll(r, prefix=""):
    a, b = ("longitude", "latitude") if not prefix else (prefix+"_lon", prefix+"_lat")
    return float(r[a]), float(r[b])


def frames(inputs):
    positions = inputs["station-registration/positions.csv"]
    sources = {}
    for name, prefix in zip(SOURCE, ("block", "", "original", "all"), strict=True):
        sources[name] = {s["mark"]: ll(s, prefix) for s in positions if s["mark"] in PRIOR}
        require(set(sources[name]) == set(PRIOR), "Check source labels")
    published = {s["site"]: ll(s) for s in inputs["layer-table.csv"]
                 if int(s["loc_id"]) in (40, 60, 61, 62)}
    require("C（FJ340_MK4)" in published and len(published) == 4, "KML names")
    published["MK4"] = published.pop("C（FJ340_MK4)")
    gsi = {s["symbol"]: ll(s) for s in inputs["baba-2022/symbols.csv"]}
    glo = {s["symbol"]: ll(s) for s in inputs["opening-relief/symbols.csv"]
           if s["geometry"] == "similarity" and s["region"] == "all"}
    forest = {s["place"]: ll(s) for s in inputs["makuiwa/registration.csv"]}
    require(forest["MK2"] == published["MK2"], "1985 survey origin")
    target = {}
    for name, points, fourth in (
            ("GSI", gsi, "MK4"), ("GLO30", glo, "MK4"), ("KML", published, "MK4"),
            ("1985_NW", forest, "MK4_northwest"), ("1985_SE", forest, "MK4_southeast")):
        target[name] = dict(MK1=published["MK1"], MK2=points["MK2"], MK3=published["MK3"],
                            MK4=points[fourth], MK5=points.get("MK5", forest["MK5"]))
    require(tuple(target) == TARGET and all(tuple(t) == LABELS for t in target.values()),
            "Check destination labels")
    return sources, target


def distance(x, y):
    """WGS84 inverse geodesic rounded to integer centimetres, ties to even."""
    return round(100*GEOD.inv(*x, *y)[2])


def code(pairs):
    return "/".join(pairs.get(key, "-") for key in PRIOR)


def fit_assignment(src, dst, subset, labels):
    paired = dict(zip(subset, labels, strict=True))
    delta = {k: distance(src[k], dst[j]) for k, j in paired.items()}
    mismatch = [abs(distance(src[a], src[b])-distance(dst[paired[a]], dst[paired[b]]))
                for a, b in combinations(subset, 2)]
    return dict(code=code(paired), proposed=all(v == PRIOR[k] for k, v in paired.items()) if paired else "",
                B060_cm=delta.get("B060", ""), B065_cm=delta.get("B065", ""),
                B067_cm=delta.get("B067", ""),
                squared_cm2=sum(d*d for d in delta.values()) if delta else "",
                absolute_cm=sum(delta.values()) if delta else "",
                maximum_cm=max(delta.values()) if delta else "",
                shape_cm=sum(mismatch) if mismatch else "")


def best(rows, metric):
    score = min(row[metric] for row in rows)
    return score, " ".join(row["code"] for row in rows if row[metric] == score)


def ranks(rows, metric):
    costs = [r[metric] for r in rows]
    return {r["code"]: 1+sum(score < r[metric] for score in costs) for r in rows}


def enumerate_one(sname, dname, source, target, subset):
    base = dict(source=sname, destination=dname, subset="+".join(subset) or "empty")
    rows = [{**base, **fit_assignment(source, target, subset, names)}
            for names in permutations(LABELS, len(subset))]
    summaries, omissions = [], []
    for metric in METRICS:
        if rows[0][metric] == "":
            for r in rows:
                r["rank_"+metric] = ""
            continue
        rank = ranks(rows, metric)
        for r in rows:
            r["rank_"+metric] = rank[r["code"]]
        score, preferred = best(rows, metric)
        rival, others = best([r for r in rows if not r["proposed"]], metric)
        trial = next(r for r in rows if r["proposed"])
        summaries.append(dict(**base, metric=metric, proposed=trial["code"], cost=trial[metric],
                              proposed_rank=rank[trial["code"]], best=score, winners=preferred,
                              best_other=rival, other_winners=others, gap=trial[metric]-score))
        for label in LABELS:
            reduced = [r for r in rows if label not in r["code"].split("/")]
            cost, winners = best(reduced, metric)
            omissions.append(dict(**base, metric=metric, forbidden=label, remaining=len(reduced),
                                  best=score, restricted_cost=cost, penalty=cost-score, winners=winners))
    return rows, summaries, omissions


def restricted(rows):
    out = [r.copy() for r in rows if r["code"].startswith("MK4/") and r["code"].endswith("/MK2")
           and "/-/" not in r["code"]]
    require(len(out) == 3, "Conditional triple")
    for metric in METRICS:
        conditional = ranks(out, metric)
        for r in out:
            r["conditional_rank_"+metric] = conditional[r["code"]]
    return out


def evaluate(inputs):
    sources, targets = frames(inputs)
    coordinates = [dict(frame=name, label=key, longitude=xy[0], latitude=xy[1])
                   for name, layer in [*sources.items(), *targets.items()] for key, xy in layer.items()]
    assignments, summaries, omissions, fixed = [], [], [], []
    for (sname, src), (dname, dst) in product(sources.items(), targets.items()):
        for subset in SUBSETS:
            rows, summary, losses = enumerate_one(sname, dname, src, dst, subset)
            assignments.extend(rows)
            summaries.extend(summary)
            omissions.extend(losses)
            if len(subset) == 3:
                fixed.extend(restricted(rows))
    require(len(assignments) == 20*136 and len(summaries) == 20*25 and len(fixed) == 60,
            "Incomplete assignment inventory")
    return {"positions.csv": coordinates, "assignments.csv": assignments, "scores.csv": summaries,
            "forbidden.csv": omissions, "fixed-endpoints.csv": fixed}


def build():
    outputs = evaluate(read())
    files = {key: as_csv(rows) for key, rows in outputs.items()}
    files["receipt.json"] = json_bytes({
        "protocol_sha256": DIGEST, "frames": len(SOURCE)*len(TARGET),
        "inputs": "See the protocol for five fixed input hashes.",
        "counts": {key: len(rows) for key, rows in outputs.items()},
        "by_subset": dict(Counter(r["subset"] for r in outputs["assignments.csv"])),
        "sha256": {key: sha256(data).hexdigest() for key, data in files.items()},
    })
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, data in build().items():
        if args.verify:
            require((OUT/name).read_bytes() == data, f"Review {name}")
        else:
            (OUT/name).write_bytes(data)
    print("Makuiwa geometry, 136 partial and complete assignments in each of 20 frames.")


if __name__ == "__main__":
    main()
