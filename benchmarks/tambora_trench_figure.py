"""Draw measured sections and conditional vent medians from the checked tables."""

import argparse
from html import escape

from .tambora_trenches import AUDIT, intervals, records

INK, SUB, BLUE, RED = "#162f42", "#40596a", "#006663", "#a23824"


def draw():
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 730" width="1240" height="730">',
           '<title>What two Tambora sections can tell us about the vent</title>',
           '<desc>Separate columns show ash and pumice. For each of six minima, conditioning on '
           'exceedance raises the vent median and fitting at the threshold lowers it.</desc>',
           '<rect width="1240" height="730" fill="#fcfbf7"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, value, size=16, color=INK, weight=400, align="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{align}">{escape(str(value))}</text>')

    def line(x, y, end, bottom, color="#c6d0d2", width=1):
        out.append(f'<path d="M{x} {y} L{end} {bottom}" stroke="{color}" stroke-width="{width}"/>')

    text(42, 39, "TAMBORA    /    APRIL 1815     •     FIELD EVIDENCE AND MODEL SENSITIVITY", 15, BLUE, 700)
    text(42, 87, "How a partial bed changes the estimated thickness at the vent", 31, INK, 700)
    line(42, 112, 1198, 112, INK, 2)
    line(492, 137, 492, 598)
    text(42, 158, "Two separate sections", 23, INK, 700)
    text(42, 188, "Read upwards from each local substrate.", 17, SUB)
    g, t = intervals()
    for x, beds, labels, title in ((54, g, ["F-1", "F-2", "F-3", "F-4"], "Museum Gully"),
                                    (282, t, "FED", "T7S1")):
        y = 540
        for i, (cm, label) in enumerate(zip(beds, labels, strict=True)):
            h = cm * 6
            y -= h
            color = "#e4b363" if i % 2 else "#8ab1c5"
            out.append(f'<rect x="{x}" y="{y}" width="78" height="{h}" fill="{color}" '
                       'stroke="#fcfbf7" stroke-width="1"/>')
            text(x+87, y+h/2+5, f"{label} · {cm} cm", 15)
        text(x, y-39, title, 18, INK, 700)
        text(x, y-13, f"{sum(beds)} cm", 17, SUB)
        line(x-6, 541, x+84, 541, INK, 2)
    for x, color, name in ((53, "#8ab1c5", "Ash"), (161, "#e4b363", "Pumice")):
        out.append(f'<rect x="{x}" y="572" width="25" height="15" fill="{color}"/>')
        text(x+34, 586, name, 17)
    text(528, 158, "Vent median in the reduced survey (cm)", 23, INK, 700)
    text(528, 188, "Each row adds one candidate at the same regional proxy.", 17, SUB)
    text(528, 225, "Reading", 16, INK, 700)
    text(702, 225, "Fitted as a point", 16, RED, 700)
    text(1195, 225, "Only the lower limit", 16, BLUE, 700, "end")
    rows = [r for r in records(AUDIT / "minima.csv") if r["background"] == "factorial-15"]
    joint = {r["scope"]: r for r in records(AUDIT / "joint.csv") if r["background"] == "factorial-15"}

    def coord(cm):
        return round(675 + 9.7 * (float(cm) - 30), 2)

    ref = float(rows[0]["location_vent_cm"])
    x0 = coord(ref)
    for cm in range(30, 81, 10):
        x = coord(cm)
        line(x, 254, x, 537, "#e0e5e3")
        text(x, 561, cm, 14, SUB, 400, "middle")
    line(x0, 249, x0, 537, INK, 2)
    for i, r in enumerate(rows):
        group = "Gully" if i < 3 else "T7S1"
        y = 274 + 45*i + 23*(i >= 3)
        text(528, y+6, f"{group}   {r['minimum_cm']} cm", 16, INK, 700 if i % 3 == 0 else 400)
        for value, color, dx, anchor in ((r["point_vent_cm"], RED, -13, "end"),
                                         (joint[r["scope"]]["event_vent_cm"], BLUE, 13, "start")):
            x = coord(value)
            line(x0, y, x, y, color, 3)
            out.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>')
            text(x+dx, y+5, f"{float(value):.1f}", 15, color, 700, anchor)
    line(528, 397, 1198, 397)
    text(528, 593, f"Vertical line at {ref:.1f} cm with the site included but no depth given.", 16, SUB)
    line(42, 617, 1198, 617, INK)
    text(42, 652, "The first three Gully beds and all three T7S1 beds total 24 cm. Their ash layers differ.", 19, INK, 700)
    text(42, 682, "The 39 cm case leaves out F-1, which may predate April. T7S1 uses local bed letters. Currents are excluded.", 16, SUB)
    text(42, 710, "Abrams and Sigurdsson (2007), Fig. 5    •    Haribuana in Geria (2015), pp. 87–93    •    Experimental model results", 14, SUB)
    return ("\n".join(out + ["</g>", "</svg>"]) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    path = AUDIT / "sections.svg"
    if parser.parse_args().write:
        path.write_bytes(draw())
    elif path.read_bytes() != draw():
        raise ValueError("Stale section figure")
