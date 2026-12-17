"""Compare grouped Hōei numerals with the order of drawn intervals in Miyaji (1984)."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import linear_regression

from benchmarks import pacific_hoei_columns as columns
from benchmarks import pacific_hoei_magill as plots
from benchmarks.pacific_hoei_totals import AUDIT, INPUTS, OUT, cm, read_table
from benchmarks.pacific_hoei_visual import MY84, pages
from benchmarks.sakurajima_satsuma import csv_bytes

DESIGN = "d5a82e3394124603007942ed25f315cb46279e3c615addfdd016fdc1e3e8ee7b"


def tie_lines(article):
    """Trace the incoming Ho-II/III and III/IV lines in Fig. 3B on a local copy.

    Windows include both endpoints. The two steep T1 lines share some
    columns, so restrict each search to a strip along the visible line.
    """
    scan = dict(pages(article, columns.PAPER["sha256"], {4: MY84[4]}))[4]
    windows = (
        ("T1", 975, 995, 2089, 2186, 969, (2180, -4.15, 14), 2205),
        ("T1", 975, 995, 2010, 2135, 969, (2123, -5, 14), 2155.5),
        ("T6", 1600, 1714, 2070, 2129, 1720, None, 2124),
        ("T6", 1602, 1714, 1910, 1989, 1720, None, 1982.5),
    )
    for name, left, right, top, bottom, edge, strip, picked in windows:
        xs, midpoints = [], []
        for x in range(left, right+1):
            ink = [y for y in range(top, bottom+1) if scan.getpixel((x, y)) < 128]
            if strip:
                start, slope, margin = strip
                ink = [y for y in ink if abs(y-start-slope*(x-left)) <= margin]
            if ink:
                xs.append(x)
                midpoints.append((ink[0]+ink[-1])/2)
        slope, intercept = linear_regression(xs, midpoints)
        predicted = intercept+slope*edge
        if abs(predicted-picked) > 3:
            raise ValueError(f"Review tie at {name} y={picked}")
        print(f"{name} at x={edge}, {len(xs)} columns, projected y={predicted:.2f}, contact y={picked}")


def pattern(row, amounts):
    """Distinct groups once in file order. Do not collapse equal single measurements."""
    seen = set()
    for u in plots.UNITS:
        raw = plots.literal(row, u)
        if plots.numeric(raw):
            yield Fraction(raw)
        elif raw.startswith("(") and raw not in seen:
            seen.add(raw)
            yield amounts[row["loc_id"], raw]


def bands(section):
    return tuple(Fraction(a-b)*200 / Fraction(section.ruler) for a, b in pairwise(section.ys))


def best(labels, drawn):
    """Minimize maximum absolute gap, anchoring the first band. Return one optimal path."""
    if len(labels) > len(drawn):
        return "", ()
    prev = {1: (abs(labels[0]-drawn[0]), (1,))}
    for j, label in enumerate(labels[1:], 2):
        current = {}
        # Running optimum for prefixes ending strictly before k.
        prefix = None
        for k in range(j, len(drawn)+1):
            if k-1 in prev:
                prefix = prev[k-1] if prefix is None else min(prefix, prev[k-1])
            gap, path = prefix
            current[k] = max(gap, abs(label-drawn[k-1])), path + (k,)
        prev = current
    return min(prev.values())


def contact_shift(labels, drawn, path, ruler):
    """Smallest maximum movement (pixels) over consecutive runs of matched bands.

    With a fixed scale each run can translate vertically. Centre the range of
    its cumulative residuals, retaining shared endpoints. For the target paths
    the intervening free bands are wider than twice the required movement.
    """
    offset = low = high = spread = 0
    last = 0
    for value, k in zip(labels, path, strict=True):
        if k != last+1:
            offset = low = high = 0
        offset += drawn[k-1] - value
        low, high = min(low, offset), max(high, offset)
        spread = max(spread, high-low)
        last = k
    shift = spread * Fraction(ruler) / 400
    if any(v*ruler/200 <= 2*shift for k, v in enumerate(drawn, 1) if k not in path):
        raise ValueError("Check ordering across an unmatched interval")
    return shift


def sequence(values):
    return " ".join(map(str, values))


def fits(rows, profiles):
    amounts = {(int(g["loc_id"]), g["spelling"]): Fraction(g["amount"])
               for g in read_table("grouped-labels/groups.csv")}
    for i, row in rows.items():
        if not plots.numeric(plots.literal(row, "A")) or not plots.group_labels(row):
            continue
        labels = tuple(pattern(row, amounts))
        if len(labels) < 4:
            continue
        omit = max(range(1, len(labels)), key=labels.__getitem__)
        reduced = labels[:omit] + labels[omit+1:]
        for name, column in profiles.items():
            if name == "L1":
                continue
            drawn = bands(column)
            gap, path = best(labels, drawn)
            literal, _ = best(tuple(v/10 for v in labels), drawn)
            smaller, subpath = best(reduced, drawn)
            yield dict(loc_id=i, site=row["site"], section=name, host=name in columns.HOST,
                       n_bands=len(drawn), numerals=sequence(labels), path=sequence(path),
                       gap_cm=cm(gap) if path else "", literal_gap_cm=cm(literal) if path else "",
                       omitted_index=omit+1, reduced_path=sequence(subpath),
                       reduced_gap_cm=cm(smaller) if subpath else "")


def target_checks(scores, profiles):
    for i, name in ((9, "T1"), (18, "T6")):
        result = next(r for r in scores if r["loc_id"] == i and r["section"] == name)
        column = profiles[name]
        labels = tuple(map(Fraction, result["numerals"].split()))
        drawn = bands(column)
        path = tuple(map(int, result["path"].split()))
        cases = [("separate", labels, drawn, path)]
        if name == "T1":
            combined = (sum(drawn[:2]), *drawn[2:])
            for tag, first in (("A_plus_group", sum(labels[:2])), ("group_only", labels[1])):
                cases.append((tag, (first, *labels[2:]), combined, (1, 2, 3)))
        for case, numbers, intervals, indices in cases:
            shift = contact_shift(numbers, intervals, indices, column.ruler)
            yield dict(loc_id=i, section=name, case=case, labels=sequence(numbers),
                       intervals_cm=sequence(map(cm, intervals)), path=sequence(indices),
                       shift_px=cm(shift), within_two_px=shift <= 2)


def comparison_figure(checks):
    """A new schematic of the two hypotheses. Files refer to occupied KML layers."""
    ink, muted, warn = "#162f40", "#455f6e", "#963a10"
    fills = {"I": "#f5dfac", "II": "#badfd5", "III": "#9ec6dd", "IV": "#c8c5de"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="618" viewBox="0 0 1080 618" '
        'font-family="DejaVu Sans, sans-serif" role="img" aria-labelledby="title desc">',
        '<title id="title">Two proposed Hōei station matches</title>',
        '<desc id="desc">At T6 the F numeral falls in group III, across the II to III boundary. '
        'At T1 the KLM numeral falls in IV. Three T6 intervals have no matched numeral.</desc>',
        '<rect width="1080" height="618" fill="white"/>',
    ]

    def label(x, y, words, size=16, color=ink, bold=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                     f'font-size="{size}" font-weight="{bold}">{words}</text>')

    label(26, 38, "Which beds match the station numbers?", 27, bold=700)
    label(26, 69, "Columns show the 1984 drawings from base to top. Each has its own scale. The 2011 file links are hypotheses.", 16, muted)
    # Group assignments use the four hand-checked tie lines, with Ia and Ib combined.
    panels = [
        (26, "T6", "TKGH01", ("I", "I", "II", "II", "II", "III", "III", "III", "IV"),
         ("A", "D", "E", "F", "HIKLM", "NOPQ"), "F", "F belongs to II in the later scheme."),
        (558, "T1", "ASAH02", ("I", "II", "III", "IV"),
         ("A", "CDEF", "HI", "KLM"), "KLM", "K, L and M belong to III in the later scheme."),
    ]
    for x, name, site, groups, files, conflict, warning in panels:
        row = next(r for r in checks if r["section"] == name and r["case"] == "separate")
        depths = list(map(float, row["intervals_cm"].split()))
        path = map(int, row["path"].split())
        pairs = {k: (u, v) for k, u, v in zip(path, files, row["labels"].split(), strict=True)}
        label(x, 117, f"{name}   /   {site}", 22, bold=700)
        label(x+482, 117, f"{sum(depths):.1f} cm drawn", 16, muted, anchor="end")
        for offset, title in ((156, "Group"), (258, "Drawn cm"), (362, "Files"), (455, "Label")):
            label(x+offset, 154, title, 15, muted, 700, "middle")
        y = 500
        for k, (v, group) in enumerate(zip(depths, groups, strict=True), 1):
            h = v*330/sum(depths)
            mid = 500-(k-.5)*330/len(depths)
            file, numeral = pairs.get(k, ("—", "—"))
            color = warn if file == conflict else ink
            parts.extend([
                f'<rect x="{x}" y="{y-h:.2f}" width="62" height="{h:.2f}" fill="{fills[group]}" stroke="{ink}"/>',
                f'<path d="M{x+62} {y-h/2:.2f} L{x+117} {mid:.2f}" stroke="#78909c" fill="none"/>',
                f'<rect x="{x+120}" y="{mid-15:.2f}" width="72" height="30" rx="4" fill="{fills[group]}"/>',
            ])
            label(x+156, mid+6, group, 16, ink, 700, "middle")
            label(x+258, mid+6, f"{v:.1f}", anchor="middle")
            label(x+362, mid+6, file, 16, color, 700, "middle")
            label(x+455, mid+6, numeral, 16, color, 700, "middle")
            y -= h
        label(x, 541, warning, 16, warn, 700)
    label(26, 581, "A dash marks an unmatched band. The base of T1 may include both basal pumice beds.", 15, muted)
    label(26, 604, "Miyaji (1984), Fig. 3B   ·   Miyaji et al. (2011), Supplement 2   ·   Values rounded to 0.1 cm for comparison.", 14, muted)
    return ("\n".join([*parts, "</svg>"])+"\n").encode()


def build():
    groups = "grouped-labels/groups.csv"
    if (sha256((OUT/"CONTACTS.md").read_bytes()).hexdigest() != DESIGN or
            sha256((AUDIT/groups).read_bytes()).hexdigest() != INPUTS[groups]):
        raise ValueError("Check the profile design and group inventory")
    profiles = columns.sections(columns.load())
    scores = list(fits(plots.records(), profiles))
    tables = {"profiles.csv": scores, "contacts.csv": list(target_checks(scores, profiles))}
    files = {OUT/name: csv_bytes(list(data[0]), data) for name, data in tables.items()}
    files[OUT/"profiles.svg"] = comparison_figure(tables["contacts.csv"])
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--article", type=Path, help="Optional local Miyaji (1984) PDF to check the group ties")
    args = parser.parse_args()
    if args.article:
        tie_lines(args.article)
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Check {path.name}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    main()
