"""Post-freeze comparison of the Chaitén section scales, cap thicknesses and published map values.

All source numbers are factual picks. Native vector replay is optional and needs PyMuPDF 1.26.6.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/chaiten-2008"
AUDIT = ROOT / "data/audits/chaiten-2008"
DIR = AUDIT / "sections"

# Original one-based PDF stroke and segment numbers. Top and bottom are the
# two horizontal marks near the ends of the vertical outline. The cap contact
# is the basal edge of the named upper package. A dash for M or χ–ν means
# there is no distinct late cap above these layers in this schematic section.
# The last two selections are the top of β and the top of α, where resolved.
PICKS = {
    #        top        base        cap name    cap base     β top       α top
    "RA05": ("8497.1", "8495.3", "N–O", "8496.4", "", ""),
    "RA06": ("9269.1", "9267.3", "N–O", "9268.11", "", ""),
    "RA07": ("11944.1", "10467.3", "N–O", "10468.6", "", ""),
    "RA10": ("11954.1", "11952.3", "J–O", "11953.8", "", ""),
    "RA12": ("12920.1", "12918.3", "I–O", "12919.4", "", ""),
    "RM03": ("17180.1", "17178.3", "N–O", "17179.4", "", ""),
    "RM06": ("16166.1", "16164.3", "M", "", "", ""),
    "RM08": ("15377.1", "15375.3", "N–O", "15378.1", "", ""),
    "RM13": ("14242.1", "14240.3", "N–O", "14241.4", "", ""),
    "RM20": ("13303.1", "13301.3", "J–O", "13302.3", "", ""),
    "CH73": ("8462.4", "8462.3", "χ–ν", "", "", ""),
    "D16": ("8886.1", "8884.3", "χ–ν", "", "8885.1", ""),
    "D18": ("9575.1", "9573.3", "ο", "9574.2", "9574.1", ""),
    "F09": ("10763.1", "10761.3", "θ + ο", "10762.2", "10762.1", ""),
    "F42": ("12027.1", "12023.3", "ο", "12026.1", "12024.1", "12024.2"),
    "F16": ("13224.1", "13222.3", "ρ + θ + ο", "13223.5", "13223.2", "13223.1"),
    "F14": ("14299.1", "14297.3", "ο", "14298.15", "14298.2", "14298.1"),
    "F24": ("14935.1", "14933.3", "θ + ο", "14934.2", "14934.1", ""),
    "D09": ("15753.1", "15751.3", "θ", "15752.2", "15752.1", ""),
    "D19": ("16813.1", "16811.3", "λ–ν–ο", "16812.1", "16812.1", ""),
    "F04": ("17767.1", "17765.3", "ο", "17766.3", "17766.1", ""),
    "D06": ("18119.1", "18117.3", "ο", "18118.2", "", ""),
}
ITEMS = ("top", "base", "cap_base", "beta_top", "alpha_top")
GROUPED = {"I–O", "J–O", "λ–ν–ο"}
RULER_STROKES = {"2": (17215, .646), "3": (18129, .642)}


def read(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def render(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def assign():
    for mark in read(SOURCE / "Alfano-bars.csv"):
        station = mark["code"].replace("F9", "F09")
        top, base, name, lower, beta, alpha = PICKS[station]
        picks = list(zip(ITEMS, (top, base, lower, beta, alpha), strict=True))
        if station == "RA06":
            picks.extend([("C_top", "9268.2"), ("B_top", "9268.1"), ("A_top", "10459.1")])
        for item, path in picks:
            if path:
                yield dict(station=station, panel=mark["panel"], unit=name, item=item, segment=path)


def extract(original):
    import pymupdf as pdf

    edition = next(r for r in read(SOURCE / "originals.csv") if r["id"] == "A11")
    if sha256(original.read_bytes()).hexdigest() != edition["sha256"]:
        raise ValueError("Different Alfano article")
    with pdf.open(original) as doc:
        panels = {"2": doc[4].get_drawings(), "3": doc[6].get_drawings()}
        for k, (path, width) in RULER_STROKES.items():
            if abs(panels[k][path-1]["width"]-width) > .00001:
                raise ValueError("Unexpected 5 cm ruler width")
        for r in assign():
            path, j = map(int, r["segment"].split("."))
            d = panels[r["panel"][0]][path-1]
            typ, u, v = d["items"][j-1]
            if d["type"] != "s" or typ != "l" or abs(u.y-v.y) > .1:
                raise ValueError("Unexpected contact orientation")
            yield dict(**r, x1=round(u.x, 4), y1=round(u.y, 4), x2=round(v.x, 4), y2=round(v.y, 4),
                       stroke_pt=round(d["width"], 4))


def fmt(x):
    return "" if x is None else f"{x:.4f}"


def compare(contacts):
    references = {r["station"]: r for r in read(AUDIT / "proximal.csv")}
    by_station = {k: {} for k in PICKS}
    for data, expect in zip(contacts, assign(), strict=True):
        if any(data[k] != val for k, val in expect.items()):
            raise ValueError("Changed contact identity")
        by_station[data["station"]][data["item"]] = data
    for bar in read(SOURCE / "Alfano-bars.csv"):
        station = bar["code"].replace("F9", "F09")
        r = references[station]
        x = float(bar["x"])
        scale = float(bar["ruler_cm"]) / (float(bar["ruler_base"])-float(bar["ruler_top"]))
        tips = {}
        for key, t in by_station[station].items():
            u, v, a, b = (float(t[k]) for k in ("x1", "y1", "x2", "y2"))
            if not (9 < abs(u-a) < 13 and abs((u+a)/2-x) < .6 and abs(v-b) < .1):
                raise ValueError(f"Bad contact in {station} {key}")
            tips[key] = (v + b) / 2
        top, base = tips["top"], tips["base"]
        if any(abs(float(bar[k])-tips[k]) > float(bar["stroke_width"]) for k in ("top", "base")):
            raise ValueError(f"Outer edge and centre differ by more than one stroke at {station}")
        if any(q < top or q > base for q in tips.values()):
            raise ValueError("Boundary falls outside section")
        unit = PICKS[station][2]
        group = "absent" if "cap_base" not in tips else "grouped" if unit in GROUPED else "resolved"
        full = (base-top)*scale
        below = (base-tips["cap_base"])*scale if group != "absent" else None
        label = float(r["total_label_cm"]) if r["total_label_cm"] else None
        delta = full-label if label else None
        alt = below-label if label and below else None
        outcome = "none"
        ruler_path, width = RULER_STROKES[bar["panel"][0]]
        if int(bar["ruler_path"]) != ruler_path:
            raise ValueError("Unexpected ruler")
        margin = None
        if alt is not None:
            outcome = "complete" if abs(delta) < abs(alt) else "below"
            # H and B share a base and ruler. H is always greater than B.
            # Compare the map to their midpoint, moving each labelled path
            # to either edge of its stroke. ±0.05 cm is a display-precision
            # check for the one-decimal labels, not a field error model.
            midpoint_pt = base - (top + tips["cap_base"])/2
            wiggle = sum(float(by_station[station][k]["stroke_pt"])*w
                         for k, w in (("base", .5), ("top", .25), ("cap_base", .25)))
            small = (midpoint_pt-wiggle)*5/(5/scale + width)
            large = (midpoint_pt+wiggle)*5/(5/scale - width)
            margin = max(small-label, label-large) - .05
        alpha = (base-tips["alpha_top"])*scale if "alpha_top" in tips else None
        beta = (tips.get("alpha_top", base)-tips["beta_top"])*scale if "beta_top" in tips else None
        if ((alpha is None) != (r["phase_alpha_cm"] == "") or (beta is None) != (r["phase_beta_cm"] == "")):
            raise ValueError(f"Unpaired α or β in {station}")
        yield dict(station=station, panel=bar["panel"], x_pt=bar["x"], top_unit=unit, contact=group,
                   printed_ruler_cm=bar["ruler_cm"], pt_per_cm=fmt(1/scale), outline_cm=r["log_cm"],
                   whole_cm=fmt(full), top_cm=fmt(full-below if below else None), below_cm=fmt(below),
                   mapped_cm=r["total_label_cm"], whole_minus_map_cm=fmt(delta), below_minus_map_cm=fmt(alt),
                   closer=outcome, stroke_margin_cm=fmt(margin), mapped_A_M_cm=r["phase_A_M_cm"], drawn_alpha_cm=fmt(alpha),
                   mapped_alpha_cm=r["phase_alpha_cm"], drawn_beta_cm=fmt(beta), mapped_beta_cm=r["phase_beta_cm"],
                   principal_id=r["accepted_id"], principal_cm=r["accepted_cm"])


def graphic(rows):
    """Publish an independent comparison of thicknesses, with no source artwork."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1130" height="1018" viewBox="0 0 1130 1018">',
             '<rect width="1130" height="1018" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif">']
    ink, full, below, muted = "#153543", "#006e78", "#ac391f", "#52696e"
    def label(x, y, value, size=15, colour=ink, weight=400, anchor="start"):
        parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{colour}" text-anchor="{anchor}">{value}</text>')

    def dot(x, y, colour, filled=True):
        face = colour if filled else "white"
        parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="6.2" fill="{face}" stroke="{colour}" stroke-width="2"/>')

    def segment(x, y, u, v, tint, width=1):
        parts.append(f'<line x1="{x:g}" y1="{y:g}" x2="{u:g}" y2="{v:g}" stroke="{tint}" stroke-width="{width}"/>')

    def diamond(x, y):
        parts.append(f'<path d="M{x:g},{y-8:g} l8,8 -8,8 -8,-8 z" fill="{ink}"/>')

    label(32, 41, "Which part of the column agrees with the map?", 27, ink, 700)
    label(32, 72, "Chaitén 2008    /    Alfano et al. (2011), Figs. 2, 3 and 5c    /    Thickness in centimetres", 17, muted)
    dot(41, 110, full)
    label(56, 116, "Whole column", 16, full, 600)
    dot(234, 110, below)
    label(249, 116, "Below upper package", 16, below, 600)
    dot(497, 110, below, False)
    label(512, 116, "Upper package includes earlier units", 16, below, 600)
    diamond(904, 110)
    label(921, 116, "Map label", 16, ink, 600)
    def xpos(t):
        return 255 + float(t)*29
    for i in range(0, 26, 5):
        x = xpos(i)
        segment(x, 153, x, 926, "#e1e9eb")
        label(x, 146, i, 15, muted, anchor="middle")
    label(32, 146, "Site", 14, muted)
    label(126, 146, "Upper unit", 14, muted)
    label(1087, 146, "Closer", 14, muted, anchor="end")
    for i, r in enumerate(rows):
        y = 209+31*i + (52 if i >= 10 else 0)
        if i in {0, 10}:
            title = "Southeast   /   Fig. 2" if i == 0 else "North   /   Fig. 3"
            parts.append(f'<rect x="26" y="{y-52}" width="1073" height="31" fill="#edf3f3"/>')
            label(32, y-30, title, 16, ink, 700)
        label(32, y+5, r["station"], 15, ink, 600)
        label(126, y+5, r["top_unit"], 15, muted)
        a = xpos(r["whole_cm"])
        if r["below_cm"]:
            b = xpos(r["below_cm"])
            segment(a, y-4, b, y-4, "#b8cace", 4)
            dot(b, y-4, below, r["contact"] != "grouped")
        dot(a, y-4, full)
        if r["mapped_cm"]:
            diamond(xpos(r["mapped_cm"]), y+6)
        colour = {"complete": full, "below": below, "none": muted}[r["closer"]]
        result = {"complete": "whole", "below": "below", "none": "—"}[r["closer"]]
        label(1087, y+5, result, 15, colour, 600, "end")
    label(32, 954, "The shorter estimate excludes the entire upper package. Its lower contact is distinct on 15 logs.", 16, muted)
    label(32, 980, "F24 has no mapped total. CH73, D16 and RM06 have no separately drawn late package.", 16, muted)
    return ("\n".join(parts) + "\n</g></svg>\n").encode()


def summarize(rows):
    for region in ("2", "3"):
        group = [x for x in rows if x["panel"].startswith(region)]
        for definition in ("resolved", "grouped"):
            comp = [x for x in group if x["contact"] == definition and x["mapped_cm"]]
            mae = [median(abs(float(x[k + "_minus_map_cm"])) for x in comp) for k in ("whole", "below")]
            print(f"Fig. {region} {definition}, n={len(comp)}, complete closer at "
                  f"{sum(x['closer']=='complete' for x in comp)}, median absolute errors "
                  f"{mae[0]:.3f}, {mae[1]:.3f} cm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    def emit(name, content):
        path = SOURCE / name if name.startswith("Alfano") else DIR / name
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Changed section check {name}")
        else:
            DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    if args.original:
        emit("Alfano-contacts.csv", render(list(extract(args.original))))
    results = list(compare(read(SOURCE / "Alfano-contacts.csv")))
    emit("comparison.csv", render(results))
    emit("comparison.svg", graphic(results))
    summarize(results)
