"""Check the stored area ranks, predictions and losses against field records without refitting."""

import argparse
import csv
import io
import json
from collections import Counter
from hashlib import sha256
from math import exp, isclose, log
from pathlib import Path
from statistics import mean, median

from benchmarks.wrapped_angular.field_validation import depth_interval, input_kinds

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "comparisons/distal-tails"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


CATALOGUE = "c897c1c606a274b4754ac311099af2300491dc23092285040a232805bde9a867"
# Freeze membership independently of the experiment outputs at 24e9d953.
DISTAL_CASES = frozenset("""
aira-osumi aniakchak-1931-t1 askja-1875 aso-4 b-tm calbuco-2015 campanian-ignimbrite
cordon-caulle-2011 el-chichon-1982 fuji-1707 hudson-1991 hunga-2022 ilopango-tbj kikai-akahoya
laacher-see mazama minoan mocho-enco mocho-huilo mocho-neltume mocho-pirehueico
mount-st-helens-1980 novarupta-1912 pinatubo-1991-layer-c sakurajima-anei sakurajima-bunmei
sakurajima-satsuma shikotsu-1 tajogaite-2021 tambora taupo-232 toya veidivotn-1477
vesuvius-pollena-472 ytt
""".split())


def study_roster():
    """Permit new catalogue rows only if the original CSV is recoverable byte for byte."""
    with (ROOT / "comparisons/principal-volumes.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        original = io.StringIO(newline="")
        writer = csv.DictWriter(original, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        cases = {}
        for row in reader:
            if row["eruption"] in DISTAL_CASES:
                cases[row["eruption"]] = row["input_sha256"]
                writer.writerow(row)
    if len(cases) != 35 or sha256(original.getvalue().encode()).hexdigest() != CATALOGUE:
        raise ValueError("Use the catalogue identified in comparisons/distal-tails/PLAN.md")
    return cases


def check(row, expected):
    if expected is None:
        if row != "":
            raise ValueError(f"Expected a blank, got {row}")
    elif not isclose(float(row), expected, abs_tol=1.e-8, rel_tol=1.e-8):
        raise ValueError(f"Expected {expected}, got {row}")


def check_site(site, law, raw, kind):
    if site["kind"] != kind:
        raise ValueError("Field qualifier changed")
    lo, hi = depth_interval(raw, "point" if kind == "measured" else kind)
    check(site["reaches_1cm"], 1 if lo >= 1 else 0 if hi is not None and hi < 1 else None)
    direct = float(site["direct_log_cm"])
    other = None
    if law["screen"] != "unavailable":
        anchor = log(float(law["anchor_cm"]))
        other = direct
        if direct < anchor:
            travel = float(site["outer_sqrt_km"]) - float(law["anchor_sqrt_km"])
            if travel < 0 or float(law["rate_per_km"]) <= 0:
                raise ValueError("Invalid area rank or rate")
            other = anchor - travel * float(law["rate_per_km"])
        else:
            check(site["outer_sqrt_km"], None)
    else:
        check(site["outer_sqrt_km"], None)
    check(site["exponential_log_cm"], other)
    errors = []
    for method, predicted in [("direct", direct), ("exponential", other)]:
        signed = satisfies = None
        if predicted is not None:
            if kind == "measured":
                signed = predicted - log(lo)
                errors.append(abs(signed))
            else:
                satisfies = int((not lo or predicted >= log(lo)) and (hi is None or predicted <= log(hi)))
        check(site[method + "_signed_error"], signed)
        check(site[method + "_satisfies"], satisfies)
    delta = errors[1] - errors[0] if len(errors) == 2 else None
    check(site["delta"], delta)
    return delta


def site_line(site, raw, kind):
    lo, hi = depth_interval(raw, "point" if kind == "measured" else kind)
    if hi is None:
        observed = f"≥{float(lo):g}"
    elif not lo:
        observed = f"≤{float(hi):g}"
    elif lo != hi:
        observed = f"{float(lo):g}–{float(hi):g}"
    else:
        observed = f"{float(lo):g}"
    direct = f"{exp(float(site['direct_log_cm'])):.4g}"
    other = f"{exp(float(site['exponential_log_cm'])):.4g}" if site["exponential_log_cm"] else "—"
    return [site["row_id"], raw.get("EvidenceID", ""), raw.get("Site", ""), observed, direct, other]


def summarize(laws, sites, means):
    """Include ties and keep censored records out of the loss."""
    paired = [s for s in sites if s["exponential_log_cm"]]
    points = [s for s in paired if s["kind"] == "measured"]
    print("Survey counts favouring direct / within 0.05 / favouring exponential",
          sum(d > .05 for d in means), sum(abs(d) <= .05 for d in means), sum(d < -.05 for d in means))
    leave_one = [(sum(means) - d) / (len(means) - 1) for d in means]
    print("Survey median, then minimum and maximum leave-one-out means", median(means),
          min(leave_one), max(leave_one))
    for method in ("direct", "exponential"):
        errors = [float(s[method + "_signed_error"]) for s in points]
        loss = mean(float(q[method + "_mae"]) for q in laws if q["delta"])
        print(method, "equal surveys, error factor, pooled, bias, underpredicted",
              loss, exp(loss), mean(map(abs, errors)), mean(errors), sum(e < 0 for e in errors))
    for kind in ("minimum", "interval", "upper"):
        records = [s for s in paired if s["kind"] == kind]
        print(kind, "direct, exponential, total",
              *(sum(int(s[m + "_satisfies"]) for s in records) for m in ("direct", "exponential")),
              len(records))
    changed = [s for s in paired if (float(s["direct_log_cm"]) >= 0) != (float(s["exponential_log_cm"]) >= 0)]
    print("1 cm disagreements by kind, direct reaches, field reaches",
          Counter((s["kind"], float(s["direct_log_cm"]) >= 0, s["reaches_1cm"] or "unknown") for s in changed))
    for label, subset in [
        ("Below anchor", [s for s in points if s["outer_sqrt_km"]]),
        ("Both below 1 cm", [s for s in points if max(float(s["direct_log_cm"]),
                                                       float(s["exponential_log_cm"])) < 0]),
    ]:
        groups = {s["eruption"] for s in subset}
        print(label, "surveys, beds, field reaches, equal surveys, pooled", len(groups), len(subset),
              sum(int(s["reaches_1cm"]) for s in subset),
              mean(mean(float(s["delta"]) for s in subset if s["eruption"] == k) for k in groups),
              mean(float(s["delta"]) for s in subset))


def replay(folder, geographic=False, show=None):
    records = {r["slug"]: r for r in json.loads((ROOT / "data/datasets.json").read_bytes())["datasets"]}
    laws = rows(folder / ("geographic.csv" if geographic else "surveys.csv"))
    sites = rows(folder / ("geographic-sites.csv" if geographic else "sites.csv"))
    key = "block" if geographic else "eruption"
    expected = set("0123") if geographic else set(study_roster())
    if Counter(q[key] for q in laws) != Counter(expected) or {q[key] for q in sites} != expected:
        raise ValueError("Incomplete survey or block roster")
    means, all_deltas, display = [], [], []
    for law in laws:
        slug = law["eruption"]
        if law["passed"] != "True" or float(law["max_log_archive_gap"]) > .001:
            print("Check solver or archived predictions", slug, law[key])
        if law["delta"]:
            original = float(law["delta"])
            for sensitivity in ("native_delta", "refined_delta"):
                alternative = float(law[sensitivity])
                if abs(original - alternative) > .01 or original * alternative < 0:
                    print("Check numerical sensitivity", slug, law[key], sensitivity, original, alternative)
        path = ROOT / "data" / records[slug]["file"]
        masks = ROOT / "eruptions" / slug / "results/wrapped-angular-covariance/partitions.json"
        for source, digest in [(masks, "partitions_sha256"), (path, "input_sha256")]:
            if sha256(source.read_bytes()).hexdigest() != law[digest]:
                raise ValueError(f"Changed {source}. Use the study edition.")
        fields = dict(enumerate(rows(path), 2))
        kinds = input_kinds(path.read_bytes())
        splits = json.loads(masks.read_bytes())
        split = splits["geographic-" + law["block"] if geographic else "distal-0"]
        group = [s for s in sites if s[key] == law[key]]
        target = set(split["test"]) & set(splits["distal-0"]["test"])
        if (Counter(int(s["row_id"]) for s in group) != Counter(target)
                or any(s["eruption"] != slug for s in group)
                or (geographic and slug != "novarupta-1912") or target.intersection(split["train"])):
            raise ValueError(f"Wrong targets for {slug}")
        check(law["training"], len(split["train"]))
        check(law["held"], len(split["test"]))
        # A numerical area integral can miss a narrow trough, even without plateaus.
        ranked = sorted({(float(s["direct_log_cm"]), float(s["outer_sqrt_km"]))
                         for s in group if s["outer_sqrt_km"]})
        if any(b[1] >= a[1] for a, b in zip(ranked, ranked[1:])):
            raise ValueError(f"Unresolved or reversed site ranks in {slug}")
        deltas = []
        for site in group:
            i = int(site["row_id"])
            event, minimum = kinds[i]
            kind = "minimum" if minimum else "measured" if event == "point" else event
            delta = check_site(site, law, fields[i], kind)
            if show == slug:
                display.append(site_line(site, fields[i], kind))
            if delta is not None:
                deltas.append(delta)
        check(law["measured"], sum(s["kind"] == "measured" for s in group))
        check(law["delta"], mean(deltas) if deltas else None)
        points = [s for s in group if s["kind"] == "measured"]
        for method in ("direct", "exponential"):
            errors = [abs(float(s[f"{method}_signed_error"])) for s in points if s[f"{method}_signed_error"]]
            check(law[f"{method}_mae"], mean(errors) if errors else None)
        if deltas:
            tail = [float(s["delta"]) for s in points if s["outer_sqrt_km"]]
            check(law["tail_measured"], len(tail))
            check(law["tail_delta"], mean(tail) if tail else None)
            check(law["improved"], sum(d < -1.e-9 for d in deltas))
            check(law["worsened"], sum(d > 1.e-9 for d in deltas))
            means.append(mean(deltas))
            all_deltas.extend(deltas)
    if show:
        if not display:
            raise ValueError(f"Unknown survey {show}")
        print(show, "geographic" if geographic else "distal", "predictions in cm")
        table = [["Row", "ID", "Site", "Field", "Direct", "Exponential"], *display]
        widths = [max(map(len, column)) for column in zip(*table, strict=True)]
        for row in table:
            print("  ".join(value.ljust(w) for value, w in zip(row, widths, strict=True)))
    print(len(laws), "groups,", len(sites), "rows,", len(all_deltas), "paired measurements")
    print("Mean difference across groups and across measured beds", mean(means), mean(all_deltas))
    if not geographic:
        summarize(laws, sites, means)


def challenge():
    """Perturb each held report before the buffer and partition decisions, one at a time."""
    import numpy as np
    from benchmarks.distal_maps import NOVARUPTA, fold, roster
    from benchmarks.wrapped_angular.holdout_response import CHANGES, intervention
    from src.empirical_isopach.core.audit import audited_data
    from src.empirical_isopach.core.catalog import resolve_dataset
    from src.empirical_isopach.models.wrapped_angular.validation import partitions

    count = Counter()
    for slug, expected in roster().items():
        path = resolve_dataset(slug)
        data, meta = audited_data(path)
        _, outer, distant, _, _ = fold(slug, expected)
        groups = [("distal", 0, outer, distant)]
        if slug == NOVARUPTA:
            groups += [("geographic", k, tr, te) for k, tr, te in partitions(data, meta, path)]
        for design, block, train, test in groups:
            for i in np.flatnonzero(np.isin(data.row_ids, np.intersect1d(distant.row_ids, test.row_ids))):
                for change in CHANGES:
                    changed = intervention(data, i, change)
                    after, held = next((tr, te) for k, tr, te in partitions(changed, meta, path, design)
                                       if k == block)
                    if (after is None or sorted(held.row_ids) != sorted(test.row_ids)
                            or any(not np.array_equal(value, getattr(after, key), equal_nan=True)
                                   for key, value in vars(train).items())):
                        raise ValueError(f"Changed split or training array: {slug} {design} {data.row_ids[i]} {change}")
                    count[design, change] += 1
    print("Unchanged training data and held groups", dict(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=TABLES)
    parser.add_argument("--perturb", action="store_true", help="Also check selection with the model installed")
    parser.add_argument("--show", metavar="SLUG", help="Print one survey's distal predictions in centimetres")
    args = parser.parse_args()
    if args.perturb:
        challenge()
    replay(args.folder, show=args.show)
    replay(args.folder, geographic=True, show=args.show if args.show == "novarupta-1912" else None)
