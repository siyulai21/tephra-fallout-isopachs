"""Check physical depths, age-model depths and dated materials at Cerro Benítez.

Replays McCulloch et al. (2021) Table 1 and compares *unmodelled* SHCal20
limits. Never use the modelled age as an independent date for R1.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks import andes_reclus_ages as ages
from benchmarks import andes_reclus_benitez as geo


SRC, OUT = geo.SRC, geo.OUT
PAPER = "6756f27af9154da9c86a0bbb005064b4396a976d1e2da2aa19809d33db0e534d"
FIGURE3 = "e8755aa0288d9d9d290263298800f1c130f86c53560f90e4775c26624831d8ca"
SOURCES = ("M21-T1.csv", "M21-levels.csv", "M21-F3.csv")
FILES = ("depths.csv", "band.json", "calibrations.csv", "ordering.csv",
         "shifts.csv", "alignments.csv", "numerical.json")
LOWER = "Beta-470870"
UPPER = "Beta-470869"
OMITTED = ("Beta-470867", "Beta-470868")
BAND = (717.1, 730.2)
STRESS = ("VB-25", "VB-35", "VB-above")


def inputs():
    if ages.digest(geo.PLAN) != geo.SIGNED:
        raise ValueError("Changed location and age protocol")
    table, sequence, ticks = (ages.read_csv(SRC/name) for name in SOURCES)
    if (len(table) != 12 or len({r["key"] for r in table}) != 12
            or Counter(r["role"] for r in table) != {"retained": 9, "excluded": 2, "inherited": 1}
            or tuple(r["key"] for r in table if r["role"]=="excluded") != OMITTED
            or tuple(r["key"] for r in table if r["role"]=="inherited") != ("Reclus",)
            or sum(r["key"].startswith("Beta-") for r in table) != 11):
        raise ValueError("Check inherited and measured ages")
    for r in table:
        if (r["role"] == "excluded") != (r["corrected_cm"] == ""):
            raise ValueError("Check excluded levels")
    top = [int(r["top_cm"]) for r in sequence]
    base = [int(r["bottom_cm"]) for r in sequence]
    if top[0] or top[1:] != base[:-1] or base[-1] != 1100 or min(np.subtract(base, top)) <= 0:
        raise ValueError("Incomplete physical log")
    omissions = [(t, b) for t, b, r in zip(top, base, sequence, strict=True)
                 if int(r["omit_from_age_model"])]
    if omissions != [(785, 957), (986, 1011), (1011, 1034), (1034, 1046)]:
        raise ValueError("Changed assumed omissions")
    if [int(r["depth_cm"]) for r in ticks] != list(range(0, 1101, 50)):
        raise ValueError("Check physical depth axis in Fig. 3")
    return table, omissions, ticks


def adjusted(depth, omitted):
    return depth - sum(max(0, min(depth, b)-t) for t, b in omitted)


def correction(table, omitted):
    rows = []
    for r in table:
        depth = int(r["depth_cm"])
        nominal = adjusted(depth, omitted)
        printed = r["corrected_cm"]
        rows.append(dict(key=r["key"], depth_cm=depth, role=r["role"],
                         printed_cm=printed, expected_cm=nominal,
                         printed_minus_expected_cm=int(printed)-nominal if printed else "",
                         total_removed_cm=depth-nominal))
    return rows


def figure_check(ticks, figure3):
    """Fig. 3 native pixel-centre line readings. Exclude depth and age text."""
    y = np.array([float(r["native_y_px"]) for r in ticks])
    depth = np.array([float(r["depth_cm"]) for r in ticks])
    if figure3 is not None:
        with Image.open(figure3) as im:
            rgb = np.asarray(im.convert("RGB"))
        if rgb.shape != (943, 1101, 3) or sha256(rgb.tobytes()).hexdigest() != FIGURE3:
            raise ValueError("Use pdfimages -png -f 39 -l 39 on the specified manuscript")
        grey = rgb[:, 270, :].mean(axis=1)
        dark = np.flatnonzero((grey < 130) & (np.arange(len(grey)) > 115) &
                              (np.arange(len(grey)) < 775))
        runs = np.split(dark, np.flatnonzero(np.diff(dark) > 1)+1)
        if not np.array_equal(y, [np.mean(run) for run in runs]):
            raise ValueError("Inspect tick alignment")
        blue = rgb[:, 405:514, 2].mean(axis=1)
        # Interpolate from blue ≈20 (yellow band) to ≈155 (grey), halfway.
        left = np.interp(87.5, blue[717:719][::-1], [718, 717])
        right = np.interp(87.5, blue[730:732], [730, 731])
        if tuple(np.round([left, right], 1)) != BAND:
            raise ValueError("Inspect 23 cm bed graphic")
    slope, intercept = np.polyfit(y, depth, 1)
    a, b = slope*np.array(BAND) + intercept
    r = ages.rounded
    return dict(ticks=len(ticks), cm_per_px=r(slope, 7), intercept_cm=r(intercept, 4),
                max_tick_error_cm=r(max(abs(slope*y+intercept-depth)), 3),
                yellow_band_y=list(BAND), top_cm=r(a, 2), bottom_cm=r(b, 2), width_cm=r(b-a, 2),
                width_cm_if_one_pixel_each_end=[r(b-a-2*slope, 2), r(b-a+2*slope, 2)])


def sample(r):
    depth = int(r["depth_cm"])
    if r["role"] == "inherited":
        side = ""
    elif depth < 1011:
        side = "older"
    elif depth > 1034:
        side = "younger"
    else:
        raise ValueError("Inspect unexpected internal assay")
    return ages.Sample(r["key"], int(r["R_yr"]), int(r["sigma"]), side, r["role"])


def alignment(evaluate, profiles):
    """Exploratory comparison to the alternative S11 horizons.

    Secondary 24 cm bed given a 'younger than' limit in the text only.
    Report an envelope from all individual 2.5% tails, with no joint model.
    """
    profiles = dict(profiles)
    baseline = {s.key: s for s in ages.load()[0]}
    for k in STRESS:
        profiles[k] = evaluate(baseline[k])
    later = "VB-later-limit"
    profiles[later] = evaluate(ages.Sample(later, 12325, 40, "younger", "extension"))
    rows = []
    for reading, also_below, also_above in (
            ("M21 only", (), ()),
            ("M21 and main VB ±25", ("VB-25",), ("VB-above",)),
            ("M21 and main VB ±35", ("VB-35",), ("VB-above",)),
            ("M21 and upper VB", (later,), ())):
        for include in (False, True):
            caps = [UPPER, *also_above]
            if include:
                caps.extend(OMITTED)
            bases = [LOWER, *also_below]
            first, constraint1 = max((profiles[k].quantiles()[0], k) for k in caps)
            last, constraint2 = min((profiles[k].quantiles()[2], k) for k in bases)
            rows.append(dict(hypothesis=reading, include_plateau=int(include),
                             first_allowed_cal_BP=ages.rounded(first, 2), from_above=constraint1,
                             last_allowed_cal_BP=ages.rounded(last, 2), from_below=constraint2,
                             nonempty=int(first <= last),
                             candidates=" ".join(str(e) for e in ages.EVENTS if first <= e <= last)))
    return rows


def calibrate(directory, table):
    entry, = (q for q in ages.load()[1] if q["id"]=="SHCal20")
    c = ages.curve(directory/entry["filename"], entry)
    evaluate = ages.grid(c, 1.)
    fine = ages.grid(c, .25)
    profiles, rows, orders, shifts, checks = {}, [], [], [], []
    for r in table:
        s = sample(r)
        p = profiles[s.key] = evaluate(s)
        checks.append(ages.resolution("SHCal20", s, p, fine(s)))
        intervals, mass = p.hpd()
        left, right = r["unmodelled_low"], r["unmodelled_high"]
        low, high = int(intervals[0][0]), int(intervals[-1][1])
        rows.append(dict(key=s.key, role=s.role, **ages.limits(p),
                         hpd954=" | ".join(f"{a:.0f}-{b:.0f}" for a, b in intervals),
                         mass=ages.rounded(mass, 7),
                         first_minus_reported=low-int(left) if left else "",
                         last_minus_reported=high-int(right) if right else ""))
        if s.direction:
            orders.append(dict(key=s.key, role=s.role, event=s.direction,
                               **ages.probabilities(p, s.direction)))
        if s.key in (UPPER, LOWER):
            for shift in ages.SHIFTS:
                q = evaluate(s, shift)
                shifts.append(dict(key=s.key, shift_14C_yr=shift, event=s.direction,
                                   **ages.limits(q), **ages.probabilities(q, s.direction)))
    return (rows, orders, shifts, alignment(evaluate, profiles),
            dict(checks=checks, ages_protocol_sha256=ages.PLAN, curve_sha256=entry["sha256"]))


def hashes():
    files = [geo.PLAN, ages.SRC/"age-curves.csv", ages.SRC/"age-contacts.csv"]
    files += [SRC/k for k in SOURCES] + [OUT/k for k in FILES]
    return "".join(f"{ages.digest(path)}  {path.relative_to(ages.ROOT)}\n" for path in files).encode()


def run(*, directory=None, pdf=None, figure3=None, write=False):
    if pdf is not None and ages.digest(pdf) != PAPER:
        raise ValueError("Use the Glasgow accepted manuscript")
    if write and any(f is None for f in (directory, pdf, figure3)):
        raise ValueError("Supply manuscript, Fig. 3 and calibration data")
    table, omissions, ticks = inputs()
    out = {FILES[0]: geo.dc.tab(correction(table, omissions)),
           FILES[1]: ages.json_bytes(figure_check(ticks, figure3))}
    if directory is not None:
        *values, checks = calibrate(directory, table)
        for f, rows in zip(FILES[2:-1], values, strict=True):
            out[f] = geo.dc.tab(rows)
        out[FILES[-1]] = ages.json_bytes(checks)
    for f, blob in out.items():
        path = OUT/f
        if write:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Inspect {f}")
    receipt = OUT/"core.sha256"
    if write:
        receipt.write_bytes(hashes())
    elif hashes() != receipt.read_bytes():
        raise ValueError("Changed depth or date record")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Directory containing r1-shcal20.14c")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--figure3", type=Path)
    parser.add_argument("--write", action="store_true")
    results = run(**vars(parser.parse_args()))
    print("Recomputed", len(results), "products")
