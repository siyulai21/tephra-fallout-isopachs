"""Test positional links between published Pinatubo layers. Never construct a station by joining maps."""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from itertools import permutations
from math import cos, hypot, radians, sin
from pathlib import Path
import re

from .pinatubo import GEOD, ROOT, SOURCE, VENT, position, src

STUDY = ROOT / "comparisons/phase-fields/pinatubo"
RADII = (250, 400, 800)  # metres
PHOTOS = {"4A": (32, 247.5), "4B": (10.5, 225), "4C": (9, 135), "4D": (15, 90)}


def verify_inputs():
    for line in (STUDY / "inputs.sha256").read_text().splitlines():
        digest, name = line.split()
        if sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Check Pinatubo source edition for {name}")


def positive(text):
    return bool(re.fullmatch(r"\d+(?:\.\d+)?", text)) and float(text) > 0


@dataclass(frozen=True)
class Mark:
    key: str
    xy: tuple   # longitude, latitude
    label: str  # cm, except K sublayers in mm separated by |
    kind: str

    @property
    def single(self):
        if self.kind == "sublayers":
            return all(positive(v) for v in self.label.split("|"))
        return self.kind in ("solid", "square", "table", "unclassified") and positive(self.label)


def marks():
    groups = defaultdict(list)
    for r in src("koyaguchi-figure-3.csv"):
        for i in ("1", "2"):
            frame = "K" + i
            xy = position(frame, r[f"c{i}_x"], r[f"c{i}_y"])
            groups[frame].append(Mark(r["id"], xy, r["c1_mm"] + "|" + r["c2_mm"], "sublayers"))
    for r in src("paladio-table-2.csv"):
        key = "P2-" + r["section"].replace(" ", "-")
        groups["P2"].append(Mark(key, position("P7", r["x"], r["y"]), r["whole_layer_c_cm"], "table"))
    for r in src("paladio-figure-7.csv"):
        groups["P7"].append(Mark(r["id"], position("P7", r["x"], r["y"]), r["reading_cm"], r["mark"]))
    frames = {r["figure"]: r for r in src("context/phase-graticules.csv")}
    for r in src("context/paladio-other-phase-marks.csv"):
        c = {k: float(v) for k, v in frames[r["figure"]].items() if k != "figure"}
        u = (int(r["source_x"]) - c["west_x"]) / (c["east_x"] - c["west_x"])
        v = (int(r["source_y"]) - c["north_y"]) / (c["south_y"] - c["north_y"])
        xy = (c["west_lon"] + u * (c["east_lon"] - c["west_lon"]),
              c["north_lat"] + v * (c["south_lat"] - c["north_lat"]))
        groups["P" + r["figure"]].append(Mark(r["evidence_id"], xy, r["reading_cm"], "unclassified"))
    return dict(groups)


def distance(a, b):
    return GEOD.inv(*a.xy, *b.xy)[2]


def match(anchors, others):
    """Keep both directional runner-up distances. Never break a geometric tie with a value."""
    reverse = defaultdict(list)
    forward = defaultdict(list)
    for a in anchors:
        for b in others:
            metres = distance(a, b)
            forward[a].append((metres, b))
            reverse[b].append(metres)
    for a, candidates in forward.items():
        (d, b), (second, rival) = sorted(candidates, key=lambda z: (z[0], z[1].key))[:2]
        back = sorted(reverse[b])
        # One micrometre numerical tie tolerance. Both searches cover the full opposite set.
        mutual = second - d > 1e-6 and d == back[0] and back[1] - d > 1e-6
        yield a, b, d, mutual, rival, second, back[1] if d == back[0] else back[0]


def comparisons(groups):
    summary, links, packages = [], [], []
    for frame in ("K1", "K2", "P7", "P2"):
        targets = ["P3", "P6", "P7", "P13"] if frame.startswith("K") else ["P3", "P6", "P13"]
        nearest = defaultdict(dict)
        for f in targets:
            for a, b, d, mutual, rival, second, other in match(groups[frame], groups[f]):
                if mutual:
                    nearest[a][f] = (d, b, min(second, other))
                if d <= max(RADII) or (frame.startswith("K") and a.key in ("K-28", "K-31", "K-38", "K-42")):
                    links.append(dict(frame=frame, anchor=a.key, nearest=b.key, metres=f"{d:.2f}",
                                      reciprocal=int(mutual), rival=rival.key, rival_m=f"{second:.2f}",
                                      other_anchor_m=f"{other:.2f}"))
        for radius in RADII:
            counts = {f: 0 for f in targets}
            complete = numeric = isolated = 0
            for a, neighbours in nearest.items():
                hits = {f: b for f, (d, b, _) in neighbours.items() if d <= radius}
                for f in hits:
                    counts[f] += 1
                if len(hits) != len(targets):
                    continue
                complete += 1
                clear = a.single and all(b.single for b in hits.values())
                alone = all(competing > radius for _, _, competing in neighbours.values())
                numeric += clear
                isolated += clear and alone
                if radius == max(RADII):
                    packages.append(dict(frame=frame, anchor=a.key, anchor_label=a.label, kind=a.kind,
                                         **{f: hits[f].key if f in hits else a.key for f in ("P3", "P6", "P7", "P13")},
                                         max_m=f"{max(t[0] for t in neighbours.values()):.2f}",
                                         all_numeric=int(clear), isolated_at_800m=int(alone)))
            summary.append(dict(frame=frame, radius_m=radius, anchors=len(groups[frame]), **counts,
                                all_maps=complete, all_numeric=numeric, numeric_and_isolated=isolated))
    return {"screen.csv": summary, "links.csv": links, "sets.csv": packages}


def photo_candidates(groups):
    for panel, (km, bearing) in PHOTOS.items():
        for frame, items in groups.items():
            for a in items:
                az, _, metres = GEOD.inv(*VENT, *a.xy)
                dr = abs(metres / 1000 - km)
                da = abs((az - bearing + 180) % 360 - 180)
                if dr <= 2 and da <= 22.5:
                    yield dict(panel=panel, frame=frame, marker=a.key, distance_km=f"{metres/1000:.3f}",
                               azimuth_deg=f"{az%360:.2f}", strict=int(dr <= 1 and da <= 11.25),
                               label=a.label, kind=a.kind)


def seasons():
    """Reconcile parenthesized readings before considering positive amounts."""
    pairs = defaultdict(dict)
    for r in src("context/precursor-thickness.csv"):
        site = pairs[r["matched_field_site"]]
        if r["units"] != "mm" or r["phase"] in site:
            raise ValueError(r["evidence_id"])
        site[r["phase"]] = r["reported"]
    for r in src("koyaguchi-figure-3.csv"):
        pair = pairs.pop(r["id"])
        a, b = pair["A"], pair["B"]
        c, d = r["c1_mm"], r["c2_mm"]
        month = {"J": ("June", "June"), "D": ("Dec", "Dec"), "D/J": ("Dec", "June")}
        m1, m2 = month[r["survey"]]
        early = tuple("?" if v == "unclear" else "June" if v.startswith("(") else "Dec" for v in (a, b))
        numeric = all(positive(v.strip("()")) for v in (a, b, c, d))
        same = len(set((*early, m1, m2))) == 1
        yield dict(marker=r["id"], A_mm=a, B_mm=b, C1_mm=c, C2_mm=d, A_visit=early[0],
                   B_visit=early[1], C1_visit=m1, C2_visit=m2, positive_same_season=int(numeric and same))
    if pairs:
        raise ValueError("Unmatched Koyaguchi entries")


def local_xy(mark):
    az, _, d = GEOD.inv(*VENT, *mark.xy)
    return d * sin(radians(az)), d * cos(radians(az))


def worst_offset(left, right, translate):
    """Largest raw or leave-one-out residual, in a vent-centred plane."""
    shifts = [(u - x, v - y) for (x, y), (u, v) in zip(left, right, strict=True)]
    if not translate:
        return max(hypot(x, y) for x, y in shifts)
    sx, sy = map(sum, zip(*shifts))
    n = len(shifts)
    return max(hypot(n*x - sx, n*y - sy) / (n-1) for x, y in shifts)


def marella(groups, photos):
    """Explore relative layout within the wide 4B window, conditional on equal rosters."""
    sites = {r["marker"] for r in photos if r["panel"] == "4B"}
    xy = {m.key: local_xy(m) for f in ("P7", "P3", "P6", "P13") for m in groups[f] if m.key in sites}
    anchors = sorted(k for k in xy if k.startswith("P7-"))
    target = anchors.index("P7-096")
    for frame in ("P3", "P6", "P13"):
        rivals = sorted(k for k in xy if k.startswith(frame + "-"))
        if len(anchors) != 5 or len(rivals) != 5:
            raise ValueError("Recheck the two 4B rosters")
        for shift in (False, True):
            scores = sorted((worst_offset([xy[k] for k in anchors], [xy[k] for k in p], shift), p)
                            for p in permutations(rivals))
            different = next(i for i, (_, p) in enumerate(scores) if p[target] != scores[0][1][target])
            for rank in sorted({0, 1, different}):
                score, mapping = scores[rank]
                yield dict(frame=frame, adjustment="leave_one_out" if shift else "none", rank=rank+1,
                           worst_m=f"{score:.2f}", **dict(zip(anchors, mapping, strict=True)))


def san_felipe(groups):
    """A post-screen counterexample. The nearby control pairs are themselves tentative."""
    xy = {m.key: complex(*local_xy(m)) for f in ("P6", "P7") for m in groups[f]}
    north = xy["P6-069"] - xy["P7-071"]
    south = xy["P6-097"] - xy["P7-074"]
    for controls, shift in (("none", 0), ("north", north), ("south", south), ("both", (north+south)/2)):
        predicted = xy["P7-072"] + shift
        yield dict(controls=controls, **{k: f"{abs(xy[k]-predicted):.1f}" for k in ("P6-077", "P6-078")})


def subtotals(survey):
    """Conditional arithmetic within a printed section or K marker. Never combine survey maps."""
    for r in survey:
        if not r["positive_same_season"] and r["marker"] != "K-39":
            continue
        a, b, c1, c2 = (r[k + "_mm"].strip("()") for k in ("A", "B", "C1", "C2"))
        options = [(a, b, "archive")]
        if r["marker"] == "K-31":
            options.append((a, "15", "alternative B"))
        if r["marker"] == "K-42":
            options.append(("5", b, "alternative A"))
        for av, bv, option in options:
            mm = sum(int(v.lstrip(">")) for v in (av, bv, c1, c2))
            yield dict(record=r["marker"], scope="A+B+C1+C2", reading=option,
                       cm=(">" if c2.startswith(">") else "") + f"{mm/10:g}",
                       basis=f"{av}+{bv}+{c1}+{c2} mm", limit="marker only, no D")

    # Figure 4 caption, in cm. The two D beds flank a water-reworked deposit of unknown thickness.
    for panel, scope, ranges, qualifier, limit in (
        ("4A", "A+B", [(0.8, 0.8), (0.4, 0.4)], "caption", "C present but unmeasured"),
        ("4B", "A+B+C", [(4, 4), (2.5, 5), (33, 33)], "about", "through C only"),
        ("4B", "A+B+C+D1", [(4, 4), (2.5, 5), (33, 33), (3, 4)], "about", "to water break"),
        ("4B", "A+B+C+D1+D2", [(4, 4), (2.5, 5), (33, 33), (3, 4), (3, 4)], "about",
         "skip reworked layer, early photo"),
        ("4C", "B+C", [(23, 23), (31, 31)], "caption", "A and D unknown"),
        ("4D", "B+C", [(10, 10), (18, 18)], "about", "A unknown, D visible"),
    ):
        def display(lo, hi):
            return f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}"

        yield dict(record=panel, scope=scope, reading=qualifier,
                   cm=display(*map(sum, zip(*ranges))),
                   basis="+".join(display(*p) for p in ranges) + " cm", limit=limit)


def products():
    verify_inputs()
    groups = marks()
    photos = list(photo_candidates(groups))
    survey = list(seasons())
    return {**comparisons(groups), "photo-links.csv": photos,
            "seasons.csv": survey, "marella.csv": list(marella(groups, photos)),
            "subtotals.csv": list(subtotals(survey)), "san-felipe.csv": list(san_felipe(groups))}


def run(output=None):
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    for name, rows in products().items():
        buf = StringIO()
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        data = buf.getvalue().encode()
        if output is not None:
            (output / name).write_bytes(data)
        elif (STUDY / name).read_bytes() != data:
            raise ValueError(f"Recheck {name}")
        print(f"{name}  {len(rows)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--output", type=Path)
    run(parser.parse_args().output)
