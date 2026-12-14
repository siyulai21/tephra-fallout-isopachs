"""Check the Chaitén β and forest outcomes against the signed 328-site baseline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from benchmarks import andes_chaiten_challenge as archive
from benchmarks import andes_chaiten_supplementary as study


OUT = study.OUT
TABLE = OUT / "wrapped-sensitivity.csv"
PUBLISHED = "0c37a027af00abbae98a2078d5ad0240502e87e0ce1847abecad65b643d3a746"
BEFORE = study.ROOT / "comparisons/wrapped-angular-covariance/chaiten-west/before"
RECEIPT = "76c93b18b66f53a99bba5f83155f56ece78ed4edc925cde264b1bd2303d7cc6d"
MAP = ("q25_map_km3", "median_map_km3", "q75_map_km3")
SITES = {
    "F23-sheet": "F23", "AC-F24": "F24", "F43-sheet": "F43", "AR-F09": "F09",
    "S-TB02-2012": "TB02", "VR1": "VR1", "S-TF01+02": "TF01+02",
}
LABELS = ("328 sites", "Both, workbook", "Both, F43 Fig. 6d", "Both, F23 SM1.A",
          "Both, F43 Fig. 1b", "F23 alone", "F43 alone", "VR1 added", "VR1 replaces TF")


def read_table(path):
    """Rebuild input identities, verify the linked baseline and check all saved controls."""
    rows = study.run(path, BEFORE, None, verify=True)
    raw = (BEFORE / "artifacts.json").read_bytes()
    if sha256(raw).hexdigest() != RECEIPT:
        raise ValueError("Unexpected baseline receipt")
    report = json.loads(raw)
    identity = report["identity"]
    payloads = report["artifacts_sha256"]
    for name in ("earth-integrals.json", "posterior.npz"):
        if sha256((BEFORE / name).read_bytes()).hexdigest() != payloads[name]:
            raise ValueError(f"Unexpected baseline {name}")
    if (payloads["posterior.npz"] != archive.PACKET or identity["engine_sha256"] != archive.ENGINE
            or any(rows[0][k] != identity[k] for k in
                   ("input_sha256", "engine_sha256", "protocol", "continuation", "numerical_backend"))):
        raise ValueError("Expected the signed 328-site all-site field")
    base = json.loads((BEFORE / "earth-integrals.json").read_bytes())
    if [float(rows[0][k]) for k in MAP] != base["volumes_km3"] or not base["passed"]:
        raise ValueError("Baseline volumes disagree")
    for row in rows:
        if (row["engine_sha256"] != archive.ENGINE or row["regional_numerics_passed"] != "True"
                or row["integration_passed"] != "True"
                or not 0 < int(row["retained"]) <= int(row["refined"]) <= int(row["proposed"])
                or not 0 <= float(row["max_ep_residual"]) < 3e-6
                or not 0 <= float(row["max_relative_refinement"]) < .01
                or not 0 < float(row["screen_retained"]) <= 1
                or not 0 < float(row["min_relative_ess"]) <= 1
                or not 0 <= float(row["log_evidence_scramble_range"]) < .1):
            raise ValueError(f'Unverified numerical status in {row["scenario"]}')
    return rows


def compare(published, replay):
    keys = [k for k in published[0] if k.endswith(("_cm", "_km3"))]
    if len(keys) != 33:
        raise ValueError("Expected three integrals and ten sets of three local quartiles")
    for one, two in zip(published, replay, strict=True):
        if one["scenario"] != two["scenario"] or one["input_sha256"] != two["input_sha256"]:
            raise ValueError("Different case order or input")
        if not np.allclose([float(one[k]) for k in keys], [float(two[k]) for k in keys], rtol=1e-6, atol=0):
            raise ValueError(f'Different field values in {one["scenario"]}')


def shade(change):
    """One continuous blue–white–orange scale, clipped at 15 percentage points."""
    base = np.array([246, 248, 249])
    end = np.array([90, 167, 205] if change < 0 else [245, 159, 86])
    colour = np.rint(base + (end - base) * min(1., abs(change) / 15.)).astype(int)
    return "#%02x%02x%02x" % tuple(colour)


def legend(value):
    if not value:
        return "0"
    pattern = "+.3f" if abs(value) < .005 else "+.2f"
    return format(value, pattern).replace("-", "−")


def plot(rows):
    """Columns are fixed geographical probes. Moving input sites never moves the probes."""
    sites = tuple(name + "_median_cm" for name in SITES)
    keys = MAP + sites
    cells = [234 + i*95 + 20*(i >= 3) for i in range(len(keys))]
    a = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 594" width="1200" height="594" '
         'role="img" aria-labelledby="title desc">',
         '<title id="title">Chaitén field sensitivity to two inferred β minima and a forest plot</title>',
         '<desc id="desc">Percentage changes in three integrals of quartile maps and field medians at '
         'seven fixed positions, all relative to the 328-site fit. Changes from the forest interpretation '
         'are larger in the median integral than the changes from the reconstructed minima.</desc>',
         '<rect width="1200" height="594" fill="white"/>',
         '<g fill="#172739" font-family="DejaVu Sans,Arial,sans-serif">']

    def text(x, y, label, size=16, weight=400, align="middle"):
        a.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                 f'text-anchor="{align}">{escape(label)}</text>')

    text(30, 38, "Chaitén   /   Effects of two β minima and a forest plot", 24, 700, "start")
    text(30, 70, "Change from the 328-site field (%)     •     Evaluate each fit at the same positions", 17, 400, "start")
    text(cells[1], 111, "Earth integrals (km³)", 18, 700)
    text(cells[6], 111, "Field medians at fixed positions (cm)", 18, 700)
    text(30, 143, "Survey", 16, 700, "start")
    for x, lab in zip(cells, ("Q25", "Q50", "Q75", *SITES.values()), strict=True):
        text(x, 143, lab, 16, 700)
    for i, (row, title) in enumerate(zip(rows, LABELS, strict=True)):
        y = 178 + 39*i + 13*(i > 0) + 13*(i > 6)
        text(30, y, title, 16, 700 if i == 0 else 400, "start")
        for x, key in zip(cells, keys, strict=True):
            v, ref = float(row[key]), float(rows[0][key])
            if i == 0:
                text(x, y, f"{v:.4f}" if key in MAP else f"{v:.2f}", 16, 700)
                continue
            change = 100 * (v/ref - 1)
            a.append(f'<rect x="{x-46}" y="{y-23}" width="92" height="36" rx="2" fill="{shade(change)}"/>')
            text(x, y, legend(change), 16)
    text(30, 555, "Q25, Q50 and Q75 integrate pointwise quartiles. The baseline row shows absolute values.", 15, 400, "start")
    text(30, 579, "Blue indicates a decrease. Orange indicates an increase. Colour saturates at ±15%. F23 and F43 use workbook positions.", 15, 400, "start")
    a.append("</g></svg>")
    return ("\n".join(a) + "\n").encode()


def run(replay=None, *, verify=True):
    if sha256(TABLE.read_bytes()).hexdigest() != PUBLISHED:
        raise ValueError("Changed published field table")
    rows = read_table(TABLE)
    if replay is not None:
        compare(rows, read_table(replay))
    body = plot(rows)
    path = OUT / "relative.svg"
    if verify:
        if path.read_bytes() != body:
            raise ValueError("Changed relative field plot")
    else:
        path.write_bytes(body)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Independent output CSV from andes_chaiten_supplementary")
    parser.add_argument("--write", action="store_true", help="Write the plot from the checked survey table")
    args = parser.parse_args()
    run(args.replay, verify=not args.write)
