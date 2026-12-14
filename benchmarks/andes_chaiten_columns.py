"""Reconcile the Chaitén appendix with the journal maps, retaining literal and corrected alternatives."""
from collections import Counter, defaultdict
from decimal import Decimal
from math import hypot
from typing import NamedTuple

from benchmarks.andes_chaiten_thesis import FOLDER, NORTH, SOUTH
from benchmarks.european_airfall import read_csv

# Under the literal alignment the first two α numbers land at F09, F10
# and the last at F15. Ten numerical values, read left to right, correspond
# exactly to the ten independent symbol assignments in Fig. 4b. Leave the
# interposed "Traces" unlocalized in the reassigned row.
ALPHA = ("F11", "F42", "F12", "F13", "F19", "F18", "F17", "F16", "F15", "F14")
AFFECTED = ("F09", "F10", *ALPHA)
BLANK = {"F22", "F23", "F26", "F30"}
NO_TOTAL = ("", "", "")


def normalized(s):
    s = s.replace(" ", "")
    if s.lower() in {"t", "traces"}:
        return "trace"
    sign = s[:1] if s[:1] in ("<", ">") else ""
    return sign + f"{Decimal(s[len(sign):]):.1f}" if s else ""


def value_text(event):
    kind, lo, hi = event
    if kind == "interval":
        return lo + " to <" + hi
    if kind == "lower_limit":
        return ">" + lo
    if kind == "upper_limit":
        return "<" + lo
    return lo


def aggregate(parts, wanted=None):
    """Combine disjoint, non-negative components without imputing blank or trace thickness."""
    low, high = Decimal(0), Decimal(0)
    lower = False
    for labels, raw in parts:
        if not raw:
            continue
        if wanted is not None:
            if not wanted.intersection(labels):
                continue
            if not set(labels) <= wanted:
                # A merged package crosses the cutoff. Do not allocate it.
                # At least the subtotal from fully identified layers remains.
                lower = True
                continue
        number = normalized(raw)
        if number == "trace":
            lower = True
            continue
        n = Decimal(number.lstrip("<>"))
        if n <= 0:
            raise ValueError("Nonpositive layer")
        if number[0] == ">":
            lower = True
        if number[0] != "<":
            low += n
        high += n
    if lower:
        return ("lower_limit", f"{low:.1f}", "") if low else NO_TOTAL
    if low == 0:
        return ("upper_limit", f"{high:.1f}", "") if high else NO_TOTAL
    if high > low:
        return ("interval", f"{low:.1f}", f"{high:.1f}")
    return "measurement", f"{low:.1f}", ""


class Column(NamedTuple):
    cells: list
    literal: tuple
    value: tuple
    early: tuple
    known: tuple
    corrected_alpha: str
    note: str
    AJ: tuple

    def evidence(self):
        return " + ".join(t["printed_cm"] for t in self.cells if t["printed_cm"])

    def summary(self):
        row = dict(thesis_table=self.cells[0]["table"], column=self.cells[0]["column"],
                   filled=sum(bool(t["printed_cm"]) for t in self.cells), terms_cm=self.evidence(),
                   original_alpha_cm=next((r["printed_cm"] for r in self.cells if r["top"] == "α"), ""),
                   revised_alpha_cm=self.corrected_alpha, correction=self.note)
        for prefix, event in (("literal", self.literal), ("column", self.value), ("early", self.early),
                              ("below_late", self.known), ("A_J", self.AJ)):
            row.update({prefix+"_"+k: v for k, v in zip(("kind", "cm", "upper_cm"), event, strict=True)})
        return row


def validate_rows(matrix):
    check = {}
    for line in (FOLDER / "Alfano-thesis-check.txt").read_text().splitlines():
        if line.strip():
            name, *values = line.split()
            if name in check:
                raise ValueError("Duplicate independent reading")
            check[name] = list(map(normalized, values))
    found = {name: [normalized(c["printed_cm"]) for c in cells if c["printed_cm"]]
             for name, cells in matrix.items()}
    if found != check or len(found) != 69 or sum(map(len, found.values())) != 425:
        raise ValueError("Thesis cell readings disagree")
    if {name for name, texts in found.items() if not texts} != BLANK:
        raise ValueError("Changed empty profiles")


def resolve(cells, alpha):
    name = cells[0]["station"]
    south = name.startswith("R")
    raw = [(c["loci"].split(), c["printed_cm"]) for c in cells]
    if sum((v for v, _ in raw), []) != (SOUTH if south else NORTH):
        raise ValueError(f"Missing or overlapping layer span at {name}")
    literal = aggregate(raw)
    revised, note = list(raw), ""
    if name == "RA06":
        i = next(j for j, (labels, _) in enumerate(raw) if labels == ["B"])
        if raw[i][1] != "3.0":
            raise ValueError("Changed B field")
        revised[i] = ["B"], "0.3"
        note = "B 3.0 → 0.3 cm, supported by local log ratios and both figure subtotals."
    if name in AFFECTED:
        revised = [(labels, raw_value) for labels, raw_value in raw if "α" not in labels]
        if name in alpha:
            revised.append((["α"], alpha[name]))
        note = "Use the α alignment in Fig. 4b. Preserve the printed A3.5 column separately."
    full = aggregate(revised)
    early = aggregate(revised, set("ABCDEFGHIJKLM") if south else {"α", "β"})
    # The northern units above ν/ν* are often reworked. A late grouped
    # package spanning earlier layers is left undivided at this cutoff.
    known = early if south else aggregate(revised, set(NORTH[3:]))
    aj = aggregate(revised, set("ABCDEFGHIJ")) if south else NO_TOTAL
    return Column(cells, literal, full, early, known, alpha.get(name, ""), note, aj)


def check_ra06(profile):
    """Two local rulers and two separate map values check the proposed decimal shift."""
    marks = [r for r in read_csv(FOLDER / "Alfano-contacts.csv") if r["station"] == "RA06"]
    y = {r["item"]: (float(r["y1"]) + float(r["y2"]))/2 for r in marks}
    h_a, h_b, h_c = y["base"]-y["A_top"], y["A_top"]-y["B_top"], y["B_top"]-y["C_top"]
    reference = {r["loci"]: r["printed_cm"] for r in profile.cells}
    from_a = float(reference["A"])*h_b/h_a
    from_c = float(reference["C"])*h_b/h_c
    if max(abs(from_a-.3), abs(from_c-.3)) > .005:
        raise ValueError("Fig. 2d does not support the decimal reading")
    return dict(station="RA06", printed_B_cm=reference["B"], A_height_pt=f"{h_a:.4f}", B_height_pt=f"{h_b:.4f}",
                C_height_pt=f"{h_c:.4f}", B_from_A_cm=f"{from_a:.5f}", B_from_C_cm=f"{from_c:.5f}",
                B_used_cm="0.3", revised_A_J_cm=profile.AJ[1], revised_A_M_cm=profile.early[1])


def columns():
    grouped = defaultdict(list)
    for cell in read_csv(FOLDER / "Alfano-thesis-cells.csv"):
        grouped[cell["station"]].append(cell)
    validate_rows(grouped)
    phase = {r["station"]: r["label_cm"] for r in read_csv(FOLDER / "Alfano-4.csv")
             if r["panel"] == "b" and r["label_cm"]}
    ordered = [r["printed_cm"] for cells in grouped.values() for r in cells
               if r["top"] == "α" and r["printed_cm"] and normalized(r["printed_cm"]) != "trace"]
    alpha = dict(zip(ALPHA, ordered, strict=True))
    if alpha != phase:
        raise ValueError("Numerical α order differs from Fig. 4b")
    out = {k: resolve(rows, alpha) for k, rows in grouped.items()}
    if Counter(t.value[0] for t in out.values()) != {"measurement": 30, "interval": 3, "lower_limit": 32, "": 4}:
        raise ValueError("Changed reconstructed column totals")
    return out


def station_check(source, location, direct, workbook):
    xy = float(source["easting"]), float(source["northing"])
    def gap(target, a="easting", b="northing"):
        return hypot(float(target[a])-xy[0], float(target[b])-xy[1])
    a1_gap = gap(location, "east_m", "north_m")
    if a1_gap > 170:
        raise ValueError("Thesis position outside map check")
    if workbook and gap(workbook):
        raise ValueError("Thesis position differs from the companion workbook")
    return dict(utm_table=source["table"], utm_row=source["row"], easting=source["easting"],
                northing=source["northing"], thesis_km=source["distance_km"], thesis_deg=source["azimuth_deg"],
                utm_to_fig1_m=f"{a1_gap:.2f}", utm_to_2016_pdf_m=f"{gap(direct):.2f}" if direct else "",
                utm_to_2016_sheet_m=f"{gap(workbook):.2f}" if workbook else "")
