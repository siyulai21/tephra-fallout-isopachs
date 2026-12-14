"""A replayable graphic of the single-contact SHCal20 ordering fractions."""
import argparse
from xml.sax.saxutils import escape

from benchmarks import andes_reclus_ages as ages


OUT = ages.OUT / "ordering.svg"
GROUPS = (
    ("Estancia Otway and Río Tres Brazos · 2018 sections", (
        ("EO-2A", "EO-2A · below"), ("EO-2C", "EO-2C · above"), ("RTB-2A", "RTB-2A · below"))),
    ("Stern et al. · limits and alternative readings", (
        ("JA-60", "Juni Aike · below, σ 60"), ("JA-100", "Juni Aike · below, σ 100"),
        ("DL-below", "Dos Lagunas · below"), ("LD-below", "Lago Dorotea · below"),
        ("LD-above", "Lago Dorotea · above"), ("VB-25", "Vega Benítez · below, σ 25"),
        ("VB-35", "Vega Benítez · below, σ 35"), ("VB-above", "Vega Benítez · above"),
        ("LA-below", "Lago Arauco · below"), ("PD-below", "Dumestre · below"),
        ("PD-above", "Dumestre · above"))),
    ("Chorrillo Rosario · alternative readings of QL-4294", (
        ("QL-4293", "QL-4293 · above"), ("QL-4294", "QL-4294 · below, 12,060"),
        ("QL-4294-alt", "QL-4294 · below, 12,600"))),
    ("Younger control and supplementary 1992 limits", (
        ("LA-1A", "Laguna de los Cisnes · below"), ("90-1", "90-1 · below"),
        ("90-02-lower", "90-02 · below"), ("90-02-upper", "90-02 · above"))),
)


def label(value):
    if value < .001:
        return "<0.1"
    if value > .999:
        return ">99.9"
    return f"{100*value:.1f}"


def svg():
    table = {r["key"]: r for r in ages.read_csv(ages.OUT/"directions.csv") if r["curve"] == "SHCal20"}
    keys = [k for _, rows in GROUPS for k, _ in rows]
    if sorted(keys) != sorted(table):
        raise ValueError("Omitted or duplicated age reading")
    markup = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="867" viewBox="0 0 1000 867" '
        'role="img" aria-labelledby="title description">',
        '<title id="title">How much calibrated age density allows this ordering?</title>',
        '<desc id="description">Percentage of each dated material’s calendar-age density older '
        'than an event when below its bed, younger when above. Values under 2.5 percent are highlighted.'
        ' These are individual contact checks, not probabilities for the eruption age.</desc>',
        '<rect width="1000" height="867" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#1b3242">',
    ]
    def add(x, y, text, size=14, bold=False, anchor="start", fill="#1b3242"):
        weight = 700 if bold else 400
        markup.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                      f'font-weight="{weight}" fill="{fill}">{escape(text)}</text>')

    add(18, 32, "Does the dated material allow this event age?", 23, True)
    add(18, 59, "SHCal20   ·   share of the sample’s calibrated density on the required side, in percent", 16)
    add(18, 85, "Below the bed requires older material. Above the bed requires younger material.", 14)
    x0, dx = 297, 98
    add(18, 116, "Candidate age (cal BP)", 14, True)
    for j, event in enumerate(ages.EVENTS):
        add(x0+j*dx+48, 116, f"{event:,}", 15, True, "middle")
    y = 127
    for heading, rows in GROUPS:
        markup.append(f'<rect x="14" y="{y}" width="970" height="26" fill="#dce7ed"/>')
        add(20, y+18, heading, 14, True)
        y += 28
        for k, name in rows:
            add(20, y+18, name)
            for j, age in enumerate(ages.EVENTS):
                value = float(table[k][f"at_{age}"])
                low = value < .025
                fill = "#974426" if low else "#e4f1ed" if value >= .5 else "#f2f3ef"
                x = x0+j*dx
                markup.append(f'<rect x="{x}" y="{y}" width="96" height="24" fill="{fill}"/>')
                add(x+48, y+17, label(value), 14, low, "middle", "#fff" if low else "#1b3242")
            y += 26
    add(18, y+27, "Dark cells fall below 2.5%. Each row is a separate diagnostic. Repeated readings are alternatives.", 14)
    add(18, y+50, "Agreement cannot date a bed or identify the volcano. See directions.csv for exact comparisons.", 14)
    markup.append("</g></svg>")
    return ("\n".join(markup)+"\n").encode()


def run(write=False):
    ages.verify()
    content = svg()
    if write:
        OUT.write_bytes(content)
    elif OUT.read_bytes() != content:
        raise ValueError("Changed contact plot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
