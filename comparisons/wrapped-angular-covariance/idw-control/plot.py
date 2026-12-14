"""Draw the original cohort's signed log-error differences from scores.csv."""
import argparse
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESIGNS = {"geographic": "Geographic", "quadrants": "Quadrants", "distal": "Distal"}
NAMES = {
    "aira-osumi": "Aira, Ōsumi", "askja-1875": "Askja 1875", "aso-4": "Aso-4", "b-tm": "B-Tm",
    "campanian-ignimbrite": "Campanian Ignimbrite", "cordon-caulle-2011": "Cordón Caulle 2011",
    "el-chichon-1982": "El Chichón 1982", "fuji-1707": "Fuji 1707", "hudson-1991": "Hudson 1991",
    "ilopango-tbj": "Ilopango TBJ", "kikai-akahoya": "Kikai-Akahoya", "laacher-see": "Laacher See",
    "mazama": "Mazama", "minoan": "Minoan", "mocho-enco": "Mocho, Enco", "mocho-huilo": "Mocho, Huilo",
    "mocho-neltume": "Mocho, Neltume", "mocho-pirehueico": "Mocho, Pirehueico",
    "mount-st-helens-1980": "St. Helens 1980 (180 sites)", "pinatubo-1991-layer-c": "Pinatubo 1991, C",
    "sakurajima-anei": "Sakurajima, An’ei", "sakurajima-bunmei": "Sakurajima, Bunmei",
    "sakurajima-satsuma": "Sakurajima, Satsuma", "shikotsu-1": "Shikotsu-1", "tambora": "Tambora",
    "taupo-232": "Taupō 232", "toya": "Tōya", "vesuvius-pollena-472": "Vesuvius, Pollena 472",
    "ytt": "Youngest Toba Tuff", "all": "Equal-case mean",
}


def shade(value):
    neutral = (248, 248, 245)
    end = (91, 174, 193) if value < 0 else (234, 148, 77)
    fraction = min(1., abs(value))
    return "#" + "".join(f"{round(a + fraction*(b-a)):02x}" for a, b in zip(neutral, end))


def draw():
    with (HERE / "scores.csv").open() as source:
        selected = {(r["slug"], r["design"]): r for r in csv.DictReader(source)
                    if r["scope"] == "clean" and r["policy"] == "fitted"}
    if set(selected) != {(s, d) for s in NAMES for d in DESIGNS}:
        raise ValueError("Unexpected cohort")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1070" height="1176" '
           'viewBox="0 0 1070 1176" role="img" aria-labelledby="title desc">',
           '<title id="title">Mean absolute log depth error of wrapped bed minus IDW</title>',
           '<desc id="desc">29 cases and three holdout designs. Negative favours wrapped bed, '
           'positive favours inverse distance weighting. Values and counts are in scores.csv.</desc>',
           '<rect width="1070" height="1176" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#122a38">']

    def label(x, y, text, *, center=False, bold=False, size=15, tone="#122a38"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{"middle" if center else "start"}" '
                   f'font-weight="{"bold" if bold else "normal"}" fill="{tone}" font-size="{size}">'
                   f'{escape(str(text))}</text>')

    def stripe(x, y, width, height, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')

    label(20, 34, "Where does the wrapped bed predict measured thickness better?", size=24, bold=True)
    label(20, 61, "Difference in mean absolute log error  •  wrapped bed minus IDW  •  one vote per scored fold",
          size=16, tone="#3a5461")
    for x, color, name in [(20, shade(-1), "Negative favours wrapped bed"),
                           (377, shade(1), "Positive favours IDW"),
                           (682, "#e2e8eb", "—  no scored fold")]:
        stripe(x, 79, 23, 16, color)
        label(x+31, 93, name)
    label(20, 153, "Survey", bold=True)
    for i, name in enumerate(DESIGNS.values()):
        x = 295 + i*254
        label(x+118, 129, name, center=True, size=18, bold=True)
        for offset, caption in [(22, "n"), (94, "Arithmetic"), (192, "Geometric")]:
            label(x+offset, 153, caption, size=14, center=True)
    for i, (slug, name) in enumerate(NAMES.items()):
        total = slug == "all"
        y = 163 + i*31 + (10 if total else 0)
        stripe(14, y, 1042, 29, "#e6edf0" if total else ("#f3f7f8" if i % 2 == 0 else "#ffffff"))
        label(20, y+20, name, bold=total)
        for j, design in enumerate(DESIGNS):
            row = selected[slug, design]
            x = 295 + j*254
            label(x+22, y+20, row["paired"], center=True, size=14)
            for offset, method in [(94, "arithmetic"), (192, "geometric")]:
                plain = row["bed_minus_"+method]
                tone = shade(float(plain)) if plain else "#e2e8eb"
                stripe(x+offset-48, y, 96, 29, tone)
                if not plain:
                    value = "—"
                elif abs(float(plain)) < .005:
                    value = format(float(plain), "+.1g").replace("-", "−") if float(plain) else "0"
                else:
                    value = format(float(plain), "+.2f").replace("-", "−")
                label(x+offset, y+20, value, center=True, bold=total)
    label(20, 1133, "n counts measured holdouts. IDW uses the nearest 15 eligible locations including reported minima.",
          size=15, tone="#3a5461")
    label(20, 1157, "Shade saturates at ±1. Values retain the full range. The mean includes 29 geographic, 28 quadrant and 29 distal cases.",
          size=14, tone="#3a5461")
    svg.append("</g></svg>")
    return ("\n".join(svg)+"\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = HERE / "by-case.svg"
    if args.verify:
        if draw() != path.read_bytes():
            raise SystemExit(f"Changed figure {path}")
    else:
        path.write_bytes(draw())
