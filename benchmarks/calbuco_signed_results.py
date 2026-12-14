"""Verify the six frozen Calbuco fits and reduce their summaries without the fitting stack.

Contains data supplied by UKRI. See comparisons/wrapped-angular-covariance/
calibration/calbuco-2015/sources for the station editions and attribution.
"""

import argparse
import csv
from decimal import Decimal as D, localcontext
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers"
LEDGER = STUDY.parent / "ledger/decisions.csv"
HISTORICAL = ROOT / "data/audits/calbuco-2015/wrapped-sensitivity.csv"
CASES = {
    "inherited": ([145, 0, 0, 60], "290e74709da3612f3bdb868fb466fe3c0739cec75cec35ab1797e5c34b061519"),
    "upper": ([141, 4, 0, 60], "de4ae69ec5d21bd49217f39935b09ce24511066c80c13446652ba804f81aba31"),
    "lower": ([141, 0, 4, 60], "421a44f50647e9003ca4f9795e4360157f750427a66b83540b0c6d2257ed0605"),
    "signed": ([137, 4, 4, 60], "97cc1ee3c83815674fc25cf80c3e7f810ad2254f90b4d1cd78fde6edf4d907de"),
    "extra": ([137, 6, 4, 60], "78f7f5744f5edda7ac69181438c3054fa1612961be7bcaa278695b09728498a6"),
    "extra-public": ([141, 6, 0, 60], "c56bd6960273a5dfe87f59acbf68154bd64e0b62ccc94bcf2582a7b64057751d"),
}
PAIRS = (
    ("inherited", "signed"),
    ("inherited", "upper"),
    ("inherited", "lower"),
    ("lower", "signed"),
    ("upper", "signed"),
    ("signed", "upper"),
    ("signed", "extra"),
    ("extra", "extra-public"),
)
MAPS = ("q25_map_km3", "median_map_km3", "q75_map_km3")
RAY_KEYS = tuple(
    f"{k}_{level}cm_last_km" for k in ("junin", "puerto_montt", "concepcion") for level in ("1", "0.1")
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "Unexpected edition " + path.name)
    return raw.decode("utf-8")


def entities():
    source = read(LEDGER, "86293c0f057f6dbf2e57ce1b4ca75266c7320c33a575f3add6ef3559819409a5")
    records = [
        r
        for r in csv.DictReader(StringIO(source))
        if r["s3_row"] in {"11", "19", "20", "21", "22", "23", "27", "32", "48", "53"}
    ]
    require(len(records) == len({r["evidence_id"] for r in records}) == 10, "Wrong S3 row set")
    return sorted(records, key=lambda r: int(r["s3_row"]))


def ordered(q):
    return len(q) == 3 and all(isfinite(v) for v in q) and 0 < q[0] <= q[1] <= q[2]


def verify(name, r):
    ident = r["identity"]
    require(
        ident["case"] == name
        and ident["events"] == CASES[name][0]
        and ident["transport"] == "crosswind-polar"
        and ident["power"] == 12
        and ident["backend"] == "accelerated"
        and ident["covariance"] == "wrapped",
        "Case identity",
    )
    require(r["passed"] is True and r["retained"] > 0, "Fit failure")
    n = r["numerics"]
    correction = r["corrections"]
    require([(c["power"], c["seed"]) for c in correction] == [(12, 176989), (12, 817849)], "Scrambles")
    ess = min(c["relative_ess"] for c in correction)
    a, b = (c["log_evidence_correction"] for c in correction)
    spread = abs(a - b)
    require(
        n["passed"] is True
        and D(".99998") <= n["screen_retained"] <= 1
        and 0 <= n["max_ep_residual"] < D("3e-6")
        and D(".1") <= ess == n["min_relative_ess"] <= 1
        and spread < D(".1")
        and abs(spread - n["log_evidence_scramble_range"]) < D("1e-15"),
        "Regional check",
    )
    require(r["completion"]["population"] == 8192, "Missing completions")
    margins = r["completion"]["minimum_margin_log_cm"]
    for typ, count in zip(
        ("upper", "lower", "interval_low", "interval_high"), ident["events"][1:] + [60], strict=True
    ):
        value = margins[typ]
        require(
            (count == 0 and value is None) or (count and value is not None and value >= D("-1e-10")),
            "Completion margins",
        )
    m = r["maps"]
    edges = m["annulus_edges_km"]
    rings = m["annulus_maps_km3"]
    q = m["quartile_maps_km3"]
    err = m["relative_refinement"]
    require(m["passed"] is True and len(err) == 3 and 0 <= min(err) <= max(err) < D(".01"), "Refinement")
    require(
        len(edges) == len(rings) + 1 == 6
        and edges[0] == 0
        and edges[-2] == m["survey_radius_km"]
        and all(a < b for a, b in zip(edges, edges[1:]))
        and ordered(q)
        and all(ordered(row) for row in rings),
        "Integral grid",
    )
    for j, v in enumerate(q):
        require(abs(sum(row[j] for row in rings) - v) < D("1e-12") * v, "Annular closure")
    p = r["profiles"]
    rays = p["ray_status"]
    old = p["legacy"]
    require(
        set(rays) == set(RAY_KEYS)
        and len(old) == 20
        and all(old[k] > 0 for k in old if k.endswith("_median_cm")),
        "Probe list",
    )
    for key in RAY_KEYS:
        km = old[key]
        require(km == -1 or (0 <= km <= 1500 and km % 5 == 0), "Ray grid")
        expected = {-1: "no exceedance", 1500: "at search limit"}.get(km, "interior")
        require(rays[key] == expected, "Endpoint flag")
    for station, curve in p["signed_sites_cm"].items():
        require(ordered(curve), "Site quartiles")
        if station + "_median_cm" in old:
            require(abs(old[station + "_median_cm"] / curve[1] - 1) < D("1e-8"), "Repeated prediction")
    if name == "inherited":
        raw = read(HISTORICAL, "9bfc54422e761f44da59715023510b36adc09c4fb1b019b880bbe274cd2e21bd")
        history = next(csv.DictReader(StringIO(raw)))
        require(
            history["scenario"] == "principal" and history["input_sha256"] == ident["input_sha256"], "Control"
        )
        for k, v in {**old, **dict(zip(MAPS, q, strict=True))}.items():
            ref = D(history[k])
            require(
                v == ref if k in rays else abs(v - ref) <= D(".00001") * abs(ref),
                "Historical disagreement " + k,
            )


def load_records():
    cases = {}
    for name, (_, digest) in CASES.items():
        raw = read(STUDY / "fits" / f"{name}-p12.json", digest)
        # The writer seals a pretty-printed JSON object with one trailing LF.
        document = json.loads(raw)
        content = json.dumps(document["record"], indent=2, sort_keys=True, allow_nan=False) + "\n"
        require(sha256(content.encode()).hexdigest() == document["sha256"], "Inner checksum")
        data = json.loads(raw, parse_float=D)["record"]
        verify(name, data)
        cases[name] = data
    base = cases["inherited"]
    for r in cases.values():
        for field in (
            "engine_sha256",
            "methods",
            "model_sha256",
            "packages",
            "seeds",
            "threads",
            "vent",
            "proj",
            "python",
        ):
            require(r["identity"][field] == base["identity"][field], "Mismatched " + field)
        require(r["maps"]["annulus_edges_km"] == base["maps"]["annulus_edges_km"], "Changed radial partition")
    return cases


def change(before, after):
    return 100 * (after - before) / before


def contrast(cases):
    volume = {k: r["maps"]["quartile_maps_km3"][1] for k, r in cases.items()}
    delta = {pair: change(volume[pair[0]], volume[pair[1]]) for pair in PAIRS}
    # Product of the diagonal cells, checked against the direct four-log form.
    ratio = volume["signed"] * volume["inherited"] / (volume["lower"] * volume["upper"])
    interaction = ratio.ln()
    direct = sum(
        volume[k].ln() * (1 if k in ("inherited", "signed") else -1)
        for k in ("inherited", "upper", "lower", "signed")
    )
    require(abs(interaction - direct) < D("1e-24"), "Factorial interaction")
    return delta, interaction


def table(header, rows):
    s = StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow(header)
    for row in rows:
        require(len(row) == len(header), "Wrong row length")
        w.writerow([format(v, ".12f") if isinstance(v, D) else v for v in row])
    return s.getvalue().encode()


def beyond(row, values):
    if row["candidate_kind"] == "lower":
        return values[2] < D(row["lower_cm"])
    require(row["candidate_kind"] == "upper", "Unknown relation")
    return values[0] > D(row["upper_cm"])


def reduce(cases):
    main, probes, rings, legacy = [], [], [], []
    for name, r in cases.items():
        m = r["maps"]
        q = m["quartile_maps_km3"]
        ratio = 100 * m["annulus_maps_km3"][-1][1] / q[1]
        main.append([name, *r["identity"]["events"], *q, ratio, r["retained"], max(m["relative_refinement"])])
        for j, values in enumerate(m["annulus_maps_km3"]):
            rings.append([name, *m["annulus_edges_km"][j : j + 2], *values])
        p = r["profiles"]
        legacy.extend([name, k, v, p["ray_status"].get(k, "")] for k, v in sorted(p["legacy"].items()))
        positions = entities()
        require({d["evidence_id"] for d in positions} == set(p["signed_sites_cm"]), "Site mismatch")
        for row in positions:
            key = row["evidence_id"]
            kind = row["candidate_kind"]
            fit = "point"
            if row["prior_kind"] == "":
                fit = "upper" if name.startswith("extra") else "absent"
            elif name in ("signed", "extra", kind) or (kind == "upper" and name == "extra-public"):
                fit = kind
            v = p["signed_sites_cm"][key]
            probes.append([name, key, row["s3_row"], kind, row[kind + "_cm"], fit, *v, int(beyond(row, v))])
    delta, interaction = contrast(cases)
    compare = [[a, b, x, int(abs(x) >= 10)] for (a, b), x in delta.items()]
    return {
        "cases.csv": table(
            [
                "case",
                "point",
                "upper",
                "lower",
                "interval",
                *MAPS,
                "outer_share_pct",
                "retained",
                "max_relative_refinement",
            ],
            main,
        ),
        "rings.csv": table(["case", "from_km", "to_km", *MAPS], rings),
        "probes.csv": table(
            [
                "case",
                "site",
                "s3_row",
                "source",
                "bound_cm",
                "model",
                "q25_cm",
                "median_cm",
                "q75_cm",
                "opposite_iqr",
            ],
            probes,
        ),
        "historical.csv": table(["case", "probe", "value", "ray_status"], legacy),
        "contrasts.csv": table(["base", "alternative", "median_map_change_pct", "power13_trigger"], compare),
        "interaction.csv": table(["log_interaction", "ratio_of_ratios"], [[interaction, interaction.exp()]]),
    }


def graphic(probes):
    """Put field thresholds and pointwise quartiles on separate tracks."""
    import math
    from html import escape

    entries = list(csv.DictReader(StringIO(probes.decode())))
    groups = [
        [r for r in entries if r["case"] == name and (r["s3_row"] in {"20", "27"}) == extra]
        for name, extra in [("signed", False), ("extra", True)]
    ]
    require([len(g) for g in groups] == [8, 2], "Panel rows")
    navy, gray, orange, teal = "#122f43", "#506578", "#a94616", "#00695f"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1152 784" width="1152" height="784" role="img" aria-labelledby="title desc">',
        '<title id="title">Calbuco observations and smooth regional thickness</title>',
        '<desc id="desc">Inequality arrows show reported directions. At seven of eight fitted principal stations the field quartiles are entirely on the opposite side. The two additional upper limits lie above the quartiles.</desc>',
        '<rect width="1152" height="784" fill="white"/>',
        '<g font-family="DejaVu Sans,sans-serif">',
    ]

    def text(x, y, message, size=16, color=navy, bold=False, anchor="start"):
        lines.append(
            f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(message)}</text>'
        )

    def stroke(x, y, u, v, color, width=2):
        lines.append(
            f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    def scale(value):
        return 235 + 205 * math.log10(float(value) / 0.005)

    def band(x, y, u, m):
        stroke(x, y, u, y, teal, 6)
        lines.append(f'<circle cx="{m:.2f}" cy="{y}" r="6" fill="{teal}" stroke="white" stroke-width="1.6"/>')

    def direction(x, y, step):
        stroke(x, y - 5, x, y + 5, orange, 2.5)
        stroke(x, y, x + 24 * step, y, orange, 2.5)
        for offset in (-5, 5):
            stroke(x + 17 * step, y + offset, x + 24 * step, y, orange, 2.5)

    text(34, 40, "Calbuco   /   Field limits and smooth thickness", 26, navy, True)
    text(
        34,
        70,
        "The arrow points to the side allowed by the report. It does not give a second endpoint.",
        16,
        gray,
    )
    band(35, 104, 79, 57)
    text(95, 110, "Median and middle 50% of the regional field", 16, teal, True)
    direction(548, 104, 1)
    text(590, 110, "Field threshold and direction", 16, orange, True)
    ticks = (0.005, 0.01, 0.03, 0.1, 0.3, 1, 3)
    for t in ticks:
        x = scale(t)
        stroke(x, 167, x, 709, "#e1e9ed", 1.5)
        text(x, 157, f"{t:g}", 14, gray, False, "middle")
    text(34, 157, "Station", 15, gray, True)
    text(980, 157, "Report", 15, gray, True, "end")
    text(1115, 157, "Median", 15, gray, True, "end")
    for top, rows, title in [
        (169, groups[0], "Eight principal limits   /   205 sites"),
        (585, groups[1], "Two additional limits   /   207 sites"),
    ]:
        lines.append(f'<rect x="30" y="{top}" width="1092" height="32" fill="#edf3f5"/>')
        text(43, top + 22, title, 15, navy, True)
        for i, r in enumerate(rows):
            y = top + 55 + 47 * i
            text(34, y + 6, r["site"], 16, navy, True)
            lo, mid, hi = [scale(r[k + "_cm"]) for k in ("q25", "median", "q75")]
            band(lo, y - 6, hi, mid)
            step = 1 if r["source"] == "lower" else -1
            direction(scale(r["bound_cm"]), y + 7, step)
            text(980, y + 6, (">" if step == 1 else "<") + r["bound_cm"], 16, orange, True, "end")
            text(1115, y + 6, format(float(r["median_cm"]), ".4f"), 16, teal, True, "end")
            stroke(32, y + 23, 1122, y + 23, "#e8edef", 1)
    text(
        34,
        738,
        "Thickness in cm on a logarithmic scale. Quartiles refer to the smooth field at each station.",
        15,
        gray,
    )
    text(
        34,
        762,
        "Van Eaton et al. (2016), Table S3. Contains data supplied by UKRI. Both fits use the source signs.",
        14,
        gray,
    )
    lines.extend(["</g>", "</svg>"])
    return ("\n".join(lines) + "\n").encode()


def reproduce():
    with localcontext() as ctx:
        ctx.prec = 50
        tables = reduce(load_records())
        tables["limits.svg"] = graphic(tables["probes.csv"])
        return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-new", type=Path, help="Write a new directory outside the released results")
    parser.add_argument("--tables-only", action="store_true", help="Check only the numbers in a short handover")
    args = parser.parse_args()
    target = args.write_new
    results = reproduce()
    if target is not None:
        target.mkdir(parents=True, exist_ok=False)
    for name, content in results.items():
        if args.tables_only and not name.endswith(".csv"):
            continue
        if target is None:
            require((STUDY / name).read_bytes() == content, "Changed summary " + name)
        else:
            (target / name).write_bytes(content)
        if name.endswith(".csv"):
            print(name, content.count(b"\n") - 1, "rows")
        else:
            print(name, "verified" if target is None else "written")
    print(results["contrasts.csv"].decode().strip())


if __name__ == "__main__":
    main()
