"""Build a private, offline Cotopaxi reading aid from separately obtained PDFs."""
import argparse
from pathlib import Path
import subprocess

from benchmarks.cotopaxi import HERE, ROOT, read_csv
from benchmarks.cotopaxi_terrain import PDF, check

LATER = "186e56ad04db3dbdeb4ee0c13e18096eb5b783931565bf26d6f99e93cc2f28a8"
STYLE = """body{font:17px/1.5 system-ui;color:#163148;margin:auto;max-width:1160px;padding:1em}
a{color:#006b66} svg{max-width:100%;display:block} section{display:grid;gap:1em;
grid-template-columns:repeat(auto-fit,minmax(310px,1fr))} article{padding:.5em;border:1px solid #ccc}
article:target{background:#ffefbb} text{font:bold 8px sans-serif;fill:white}
circle{fill:none;stroke:#e04117;stroke-width:.65} .key{fill:#005b60;stroke:white;stroke-width:.6}
h2{margin-top:3em} p{max-width:75ch}"""


def view(file, w, h, box, points):
    x, y, dx, dy = box
    svg = [f'<svg viewBox="{x} {y} {dx} {dy}"><image href="{file}.png" width="{w}" height="{h}"/>']
    for link, number, u, v in points:
        svg.append(f'<a href="#{link}"><circle cx="{u}" cy="{v}" r="2.4"/>')
        if number:
            svg.append(f'<circle class="key" cx="{u+6}" cy="{v-6}" r="5.3"/>'
                       f'<text x="{u+6}" y="{v-3.2}" text-anchor="middle">{number}</text>')
        svg.append('</a>')
    return "".join(svg) + "</svg>"


def plates(first, later, folder):
    if folder.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Keep the working plates outside the repository")
    check(first, PDF)
    check(later, LATER)
    folder.mkdir(mode=0o700, exist_ok=False)

    def render(pdf, page, name, width, height):
        subprocess.run(["pdftoppm", "-singlefile", "-r", "360", "-f", str(page), "-l", str(page),
                        "-png", pdf, folder/name], check=True)
        return name, width, height

    original = render(first, 4, "thickness", 595.276, 790.866)
    codes = render(first, 6, "codes", 595.276, 790.866)
    update = render(later, 5, "transects", 595, 791)
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Cotopaxi section check</title>',
            f'<style>{STYLE}</style><h1>Cotopaxi section check</h1>',
            '<p>Private working copy. Keep this folder off the public record. Choose a number to inspect '
            'the original marks. Close-ups link back to the overview. Red rings show the picks.</p>',
            '<a href="#L3">Layer 3</a> · <a href="#L5">Layer 5</a> · <a href="#T">Later transects</a>']
    rows = read_csv(HERE/"marks.csv")
    for layer, x, y in (("3", 178, 60), ("5", 363, 520)):
        key, depths, details = [], [], []
        for row in (r for r in rows if r["layer"] == layer):
            name = row["figure_id"]
            target = f"L{layer}-{name}"
            u, v = float(row["key_x_pt"]), float(row["key_y_pt"])
            key.append((target, int(name[2:]), u, v))
            label = row["cm"]+" cm" if row["cm"] else "No depth"
            details.append(f'<article id="{target}"><b>{name} · {label}</b>')
            if row["cm"]:
                p, q = float(row["x_pt"]), float(row["y_pt"])
                depths.append((target, int(name[2:]), p, q))
                details.append(view(*original, (p-23, q-14, 46, 28), [(f"L{layer}", None, p, q)]))
            details.append(view(*codes, (u-23, v-14, 46, 28), [(f"L{layer}", None, u, v)])+"</article>")
        html.extend([f'<h2 id="L{layer}">Layer {layer} · Biass &amp; Bonadonna (2011)</h2>',
                     '<section><div>Fig. 2 · Thickness (cm)', view(*original, (x, 566, 182, 151), depths),
                     '</div><div>Fig. 3 · Station codes', view(*codes, (363, y, 182, 151), key),
                     '</div></section><section>', *details, '</section>'])
    links = {int(r["mark"]): r for r in read_csv(HERE/"transect-check.csv")}
    marks, details = [], []
    for i, row in enumerate(read_csv(HERE/"transect-marks.csv"), 1):
        u = (545+float(row["x_px"]))*72/300
        v = (2320+float(row["y_px"]))*72/300
        marks.append((f"T{i}", i, u, v))
        r = links.get(i, {})
        label = row["control"] or r.get("earlier_id") or "Unassigned"
        if r.get("cm"):
            label += f' · {r["axis"]} {r["cm"]} cm'
        details.extend([f'<article id="T{i}"><b>{i} · {label}</b>',
                        view(*update, (u-23, v-14, 46, 28), [("T", None, u, v)]), '</article>'])
    html.extend(['<h2 id="T">Biass et al. (2019) · Fig. 1a and Table 2</h2>',
                 '<p>Numbers here give mark order. Red symbols belong to the downwind transect. '
                 'White symbols belong to the crosswind transect. Table depths are inferred matches.</p>',
                 view(*update, (123, 560, 175, 153), marks), '<section>', *details, '</section></html>'])
    (folder/"index.html").write_text("\n".join(html), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "later", "folder"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    plates(args.original, args.later, args.folder)
