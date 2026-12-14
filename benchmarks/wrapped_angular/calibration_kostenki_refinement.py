"""One additional deterministic resolution for two earlier K14 comparisons."""

import argparse
import csv
import json
from pathlib import Path
import warnings

from . import calibration_kostenki_bounds as bounds
from . import calibration_kostenki_report as old
from . import calibration_kostenki_unscreened_report as full
from .calibration_receipts import require
from .calibration_runs import digest, write_json

BASE = old.archive.DESTINATION
DESTINATION = BASE/"refinement"
PLAN = "b2156c2d0d0d5faadd53cc5318c2e6d9c2eff4066d016854a6a731bf493a3586"
ARCHIVED = "f3fe7eec512e5ccbd9015fc2ab019800d833ec1adff355b587522af0f02ad95b"
UNSCREENED = "599a7d17e5c1cf03420ab3f4a38d917727ebdd262e4f886f2e64f7ac2cb701ec"
COARSE, FINE = 8192, 16384
LEVELS = (1.35, 1.4)


def authenticated(root, expected, implementation):
    path = root/"receipt.json"
    require(digest(path) == expected, "Changed previous receipt")
    data = json.loads(path.read_text())
    require(data["implementation"] == digest(Path(implementation.__file__))
            and all(digest(root/k) == v for k, v in data["files"].items()), "Different earlier study")
    return data


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(reference, original, fine):
    """Subtract the new widened quadrature bracket from the original simulation bracket."""
    require(reference["quantity"] == "plus" and reference["sign"] == "unresolved",
            "Wrong question for refinement")
    t = float(reference["thickness_cm"])
    require(t in LEVELS and float(original["thickness_cm"]) == t and int(original["cells"]) == COARSE,
            "Threshold or original cell count changed")
    p, r = map(float, (reference["p_low"], reference["p_high"]))
    q, s = bounds.widened(float(original["plus_left"]), float(original["plus_right"]))
    lo, hi = map(float, (reference["difference_low"], reference["difference_high"]))
    require(0. <= p <= r <= 1. and lo <= 0. <= hi and q == float(reference["q_low"])
            and s == float(reference["q_high"]) and p-s == lo and r-q == hi, "Original brackets changed")
    a, b = bounds.widened(fine["plus_left"], fine["plus_right"])
    lower, upper = p-b, r-a
    require(q-bounds.TOL <= a <= b <= s+bounds.TOL
            and lo-bounds.TOL <= lower <= upper <= hi+bounds.TOL, "Unnested refinement")
    sign = "negative" if upper < 0. else "positive" if lower > 0. else "unresolved"
    return dict(thickness_cm=t, p_low=p, p_high=r, earlier_q_low=q, earlier_q_high=s,
                q_low=a, q_high=b, earlier_difference_low=lo, earlier_difference_high=hi,
                earlier_sign=reference["sign"], difference_low=lower, difference_high=upper, sign=sign)


def check_indices(checks):
    prior = [r for r in rows(BASE/"controls.csv") if float(r["thickness_cm"]) in LEVELS]
    require(len(checks) == len(prior) == 8, "Missing original controls")
    for saved, new in zip(prior, checks, strict=True):
        require(int(saved["packet_index"]) == new["packet_index"] and saved["sign"] == new["sign"]
                and float(saved["thickness_cm"]) == new["thickness_cm"]
                and abs(float(saved["normal_integral"])-new["normal_integral"]) <= bounds.TOL,
                "Changed original control")


def tables():
    require(digest(DESTINATION/"PLAN.md") == PLAN and bounds.TOL == 1.e-9, "Different protocol")
    earlier = authenticated(BASE, ARCHIVED, old)
    require(earlier["plan"] == old.archive.protocol(), "Changed quadrature method")
    authenticated(BASE/"unscreened", UNSCREENED, full)
    law, a = old.load(BASE)
    require(len(law.weight) == COARSE, "Missing components")
    selected = old.control_indices(law.weight, a["noise"], a["fraction"])
    original = rows(BASE/"survival.csv")
    target = [v for v in rows(BASE/"unscreened"/"comparisons.csv") if v["quantity"] == "plus"]
    require(tuple(float(v["thickness_cm"]) for v in target) == LEVELS, "Unexpected upper limits")
    grids, checks, decisions = [], [], []
    for t, ref in zip(LEVELS, target, strict=True):
        first, = [r for r in original if float(r["thickness_cm"]) == t]
        base = law.benchmarks(t)
        coarse, initial = law.brackets(t, COARSE, base)
        for key, v in initial.items():
            require(abs(v-float(first[key])) <= bounds.TOL, "Earlier integration differs")
        fine, updated = law.brackets(t, FINE, base)
        bounds.check_nested(coarse, fine)
        bounds.check_nested(initial, updated)
        grids.extend([dict(thickness_cm=t, cells=n, **q, iid_limit=base["iid_limit"])
                      for n, q in ((COARSE, initial), (FINE, updated))])
        checks.extend(law.controls(t, fine, selected))
        decisions.append(compare(ref, first, updated))
    check_indices(checks)
    require(len(decisions) == 2, "Missing refined decisions")
    return dict(grids=grids, controls=checks, comparisons=decisions)


def run(destination, verify):
    if not verify:
        destination.mkdir(parents=True, exist_ok=False)
    try:
        with warnings.catch_warnings(record=True) as alerts:
            warnings.simplefilter("always")
            result = tables()
        hashes = {}
        for name, table in result.items():
            p = destination/(name+".csv")
            body = old.encode(table)
            if not verify:
                p.write_bytes(body)
            require(p.read_bytes() == body, f"Changed {name}")
            hashes[p.name] = digest(p)
        receipt = dict(plan=PLAN, archive=ARCHIVED, full=UNSCREENED, implementation=digest(Path(__file__)),
                       files=hashes, counts={k: len(v) for k, v in result.items()},
                       warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in alerts])
        path = destination/"receipt.json"
        if not verify:
            write_json(path, receipt)
        require(json.loads(path.read_text()) == receipt, "Changed refinement receipt")
        return result["comparisons"]
    except Exception as exc:
        if not verify:
            write_json(destination/"failure.json", dict(status="unresolved", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--produce", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for row in run(args.output, args.verify):
        print("K14", row)
