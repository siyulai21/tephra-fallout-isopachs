"""Replay the St Vincent 1902–03 historical evidence audit with Python 3.11+.

All quantities are documentary. Nothing here constructs a fall field, infers a
thickness from loading, registers a site or changes model inputs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta
from fractions import Fraction as Q
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SLUG = "soufriere-st-vincent-1902"
SRC = ROOT / "data" / "sources" / SLUG
OUT = ROOT / "data" / "audits" / SLUG
ORIGINALS = "31eddd64e5eeba22f76fa25639138420678d5fe0cd9af67cb1c27f1a85c44c0e"
FMT = "%Y-%m-%d %H:%M"
F = Q("0.3048")       # m per international foot
LB = Q("0.45359237")  # kg per avoirdupois pound
AC = 43560 * F**2
TONS = {"long": 2240 * LB, "short": 2000 * LB, "metric": Q(1000)}
LENGTH = {"in": F / 12, "ft": F, "cm": Q(1, 100), "m": Q(1)}
LOADS = {
    "oz/ft2": LB / 16 / F**2,
    "oz/yd2": LB / 16 / (3 * F)**2,
    "lb/ac": LB / AC,
    "g/ft2": Q(1, 1000) / F**2,
    "oz/10yd2": LB / 16 / (10 * (3 * F)**2),
    "g/tray": Q(1, 1000) / (18 * F / 12)**2,
}
RATES = {"ton/ac": AC, "ton/mi2": 640 * AC}
WINDOWS = {
    "OSM": ("1902-10-16 09:40", "1902-10-17 06:00", 12, "g/ft2"),
    "OGL": ("1902-10-16 09:00", "1902-10-16 15:00", 3, "ton/ac"),
    "ORH": ("1902-10-16 08:45", "1902-10-17 07:00", 2, "ton/ac"),
    "RSM": ("1903-03-22 11:35", "1903-03-22 21:00", 7, "g/ft2"),
    "RCH": ("1903-03-22 11:15", "1903-03-22 16:00", 4, "oz/10yd2"),
    "RCO": ("1903-03-22 11:15", "1903-03-22 16:15", 5, "g/tray"),
    "RGL": ("1903-03-22 11:20", "1903-03-22 15:30", 4, "ton/ac"),
}
COLS = {
    "upstream": "source file locator identifier url bytes sha256",
    "chronology": "id episode source page start_date end_date start_weekday_printed observer interpretation",
    "readings": "id episode source page chain window place support reading kind relation low high unit role links interpretation",
    "series": "series source episode site observer support limits",
    "catches": "series page start end printed unit amount",
    "published": "id series source page which printed unit amount role comment",
    "sieves": "source page fall sample printed_bin printed_percent",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def table(key):
    with (SRC / (key + ".csv")).open(encoding="utf-8", newline="") as f:
        rr = csv.DictReader(f, strict=True)
        check(rr.fieldnames == COLS[key].split(), f"columns in {key}")
        rows = list(rr)
    check(rows and all(None not in r and None not in r.values() for r in rows), f"cells in {key}")
    return rows


def keyed(rows, key="id"):
    index = {r[key]: r for r in rows}
    check("" not in index and len(index) == len(rows), f"missing or repeated {key}")
    return index


def as_csv(rows):
    f = io.StringIO(newline="")
    wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    return f.getvalue().encode()


def fmt(q):
    return f"{float(q):.9f}"


def manifest():
    check(sha256((SRC / "upstream.csv").read_bytes()).hexdigest() == ORIGINALS,
          "unverified edition of the source manifest")
    sources = keyed(table("upstream"), "file")
    check(all(Path(name).name == name and int(r["bytes"]) > 0 for name, r in sources.items()),
          "unsafe filename or size")
    return sources


def verify_originals(folder, fetch=False):
    """Check exact scans, optionally fetching missing files. Never replace evidence."""
    folder = folder.resolve()
    check(not folder.is_relative_to(ROOT), "store scans outside the repository")
    if fetch:
        folder.mkdir(exist_ok=True, parents=True)
    for name, r in manifest().items():
        src = folder / name
        if not src.exists() and fetch:
            req = Request(r["url"], headers={"User-Agent": "tephra-fallout-isopachs/historical-audit"})
            with urlopen(req, timeout=90) as response:
                data = response.read(int(r["bytes"]) + 1)
            check(len(data) == int(r["bytes"]) and sha256(data).hexdigest() == r["sha256"],
                  f"upstream bytes changed for {name}, review the edition before use")
            with src.open("xb") as handle:
                handle.write(data)
        check(src.is_file() and src.stat().st_size == int(r["bytes"]) and
              sha256(src.read_bytes()).hexdigest() == r["sha256"], f"missing or changed scan {name}")


def check_locators(sources, tables):
    pages = {
        "A1": set(map(str, range(353, 554))), "A2": set(map(str, range(275, 304))),
        "PR": set(map(str, range(423, 446))), "DS": set(map(str, range(947, 951))),
        "CO": set(map(str, [*range(141, 167), *range(370, 438)])),
    }
    for r in sources.values():
        pages.setdefault(r["source"], set()).add(r["locator"])
    series = keyed(tables["series"], "series")
    check(series.keys() == WINDOWS.keys(), "missing or extra series")
    for key, rows in tables.items():
        for r in rows:
            if "series" in r:
                check(r["series"] in series, f"unlinked series in {key}")
            if key == "catches":
                source = series[r["series"]]["source"]
            else:
                source = r["source"]
            check(source in pages, f"missing source {source}")
            for part in r.get("page", "").split(","):
                if not part:
                    check(key == "series", f"missing page in {key}")
                    continue
                if "–" in part:
                    a, b = map(int, part.split("–"))
                    check(a < b and b - a < 300, f"invalid page span {part}")
                    values = map(str, range(a, b + 1))
                else:
                    values = [part]
                check(set(values) <= pages[source], f"missing page {part} for {source}")


def factors(unit, cwt=False):
    if unit in LENGTH:
        return {"fixed": 1000 * LENGTH[unit]}  # to mm
    if unit in LOADS:
        return {"fixed": LOADS[unit]}
    if unit == "lb":
        return {"fixed": LB}
    if unit == "ton" or unit in RATES:
        return {basis: value / RATES.get(unit, 1) for basis, value in TONS.items()
                if not (cwt and basis == "metric")}
    raise ValueError(f"unknown unit {unit}")


def positive(v):
    q = Q(v)
    check(q > 0, "negative amount or invented zero")
    return q


def converted(rows):
    out = []
    kinds = {"mass": ("kg", {"lb", "ton"}), "load": ("kg/m2", set(LOADS) | set(RATES)),
             "size": ("mm", set(LENGTH)), "depth": ("mm", set(LENGTH))}
    roles = set("candidate alternative estimate linked mixed regional track group preserved context".split())
    for key, row in rows.items():
        kind, relation, unit, role = (row[k] for k in ("kind", "relation", "unit", "role"))
        check(kind in kinds and role in roles and row["interpretation"], f"class of {key}")
        edges = set(row["links"].split())
        check(edges <= rows.keys() and key not in edges and (edges or role != "linked"),
              f"invalid links for {key}")
        values = (row["low"], row["high"])
        if relation == "words":
            check(not any(values) and not unit, f"numeric inference from words at {key}")
            continue
        check(unit in kinds[kind][1], f"unit inconsistent with kind at {key}")
        if relation in ("less", "at-most"):
            expected = (False, True)
        elif relation == "range":
            expected = (True, True)
            check(positive(values[0]) < positive(values[1]), f"reversed range {key}")
        else:
            check(relation in ("at-least", "over", "about", "assumed", "estimate",
                               "mean", "reported"), f"unknown relation at {key}")
            expected = (True, False)
        check(tuple(map(bool, values)) == expected, f"wrong endpoint for {key}")
        for basis, scale in factors(unit).items():
            a, b = [fmt(positive(v) * scale) if v else "" for v in values]
            out.append(dict(id=key, episode=row["episode"], kind=kind, relation=relation,
                            role=role, basis=basis, unit=kinds[kind][0], value_or_lower=a, upper=b))
    return out


def catch_amount(r):
    # WB4 uses mixed avoirdupois units. Other direct collections use decimal points.
    token = r["printed"].replace("·", ".")
    pounds, sep, ounces = token.partition(" lb.")
    if r["unit"] == "oz/10yd2":
        check(token.endswith(" oz."), f"invalid printed weight {token}")
        amount = (16 * Q(pounds) if sep else 0) + Q((ounces if sep else token).removesuffix(" oz.").strip())
    else:
        amount = Q(token)
    check(amount == positive(r["amount"]), f"printed amount mismatch {r['series']} {token}")
    return amount


def catches(rows):
    by = {}
    intervals = []
    totals = []
    check({r["series"] for r in rows} == WINDOWS.keys(), "series coverage")
    for sid, (opening, closing, count, unit) in WINDOWS.items():
        group = [r for r in rows if r["series"] == sid]
        check(len(group) == count, f"interval count {sid}")
        prev = opening
        masses, minutes = [], []
        for i, r in enumerate(group, 1):
            begin, end = r["start"], r["end"]
            dt = (datetime.strptime(end, FMT) - datetime.strptime(begin, FMT)).total_seconds()
            check(begin == prev and dt > 0 and dt % 60 == 0 and unit == r["unit"],
                  f"units, order or interval break at {sid} {i}")
            prev = end
            m = int(dt // 60)
            amount = catch_amount(r)
            masses.append(amount)
            minutes.append(m)
            for basis, scale in factors(unit).items():
                intervals.append(dict(series=sid, interval=i, basis=basis, start=begin, end=end,
                                      minutes=m, kg_m2=fmt(scale * amount),
                                      mean_kg_m2_hour=fmt(60 * scale * amount / m)))
        check(prev == closing, f"end mismatch for {sid}")
        by[sid] = masses
        rates = [a / t for a, t in zip(masses, minutes, strict=True)]
        for basis, scale in factors(unit).items():
            totals.append(dict(series=sid, basis=basis, minutes=sum(minutes), unit=unit,
                               sum_in_unit=fmt(sum(masses)), kg_m2=fmt(scale * sum(masses)),
                               mean_kg_m2_hour=fmt(60 * scale * sum(masses) / sum(minutes)),
                               largest_catch_interval=masses.index(max(masses)) + 1,
                               largest_mean_rate_interval=rates.index(max(rates)) + 1,
                               first_catch_rank=1 + sum(m > masses[0] for m in masses)))
    return by, intervals, totals


def reconcile(by, published):
    out = []
    echoes = {"C18": "C17"}
    for key, r in published.items():
        sid = r["series"]
        which = r["which"]
        vals = by[sid]
        check(which == "all" or 1 <= int(which) <= len(vals), f"bad interval {key}")
        q = sum(vals) if which == "all" else vals[int(which) - 1]
        actual = positive(r["amount"])
        original = factors(WINDOWS[sid][3])
        reference = echoes.get(key)
        if reference:
            parent = published[reference]
            check(all(r[k] == parent[k] for k in ("series", "which", "unit", "amount"))
                  and r["role"] == "repeat", f"failed reprint link {key}")
        for basis, target in factors(r["unit"], cwt=(key == "C16")).items():
            expected = q * (original["fixed"] if "fixed" in original else original[basis]) / target
            if r["role"] in ("repeat", "total") and not reference:
                check(actual == expected, f"unreconciled direct total {key}")
            part = r["role"] == "part"
            if part:
                check(actual < expected, f"unexpected nested amount {key}")
            out.append(dict(id=key, series=sid, basis=basis, which=which, role=r["role"],
                            reprints=reference or "",
                            unit=r["unit"], printed=fmt(actual), derived_or_parent=fmt(expected),
                            printed_minus_derived="" if part else fmt(actual - expected),
                            part_fraction=fmt(actual / expected) if part else ""))
    return out


def chronology(rows):
    weekdays = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
    out = []
    for key, r in rows.items():
        start = date.fromisoformat(r["start_date"])
        end = date.fromisoformat(r["end_date"] or r["start_date"])
        check(end >= start and date(1902, 5, 1) <= start <= end <= date(1903, 5, 31),
              f"invalid window {key}")
        printed = r["start_weekday_printed"]
        actual = weekdays[start.weekday()]
        out.append(dict(id=key, source=r["source"], start_date=start.isoformat(),
                        weekday=actual, given=printed, status=("not stated" if not printed
                        else "agrees" if actual == printed else "conflict")))
    return out


def sieve_checks(rows):
    groups = {}
    for source in ("AN1", "WB3"):
        subset = [r for r in rows if r["source"] == source]
        check(len(subset) == 7 and all(r["fall"] == "May" for r in subset),
              "missing grain comparison")
        bins = [r["printed_bin"].replace("·", ".") for r in subset[:6]]
        values = [positive(r["printed_percent"].replace("·", ".")) for r in subset]
        check(sum(values[:6]) == 100 and sum(values[:5]) == values[-1], "sieve arithmetic")
        pairs = [tuple(map(Q, b.split(" to "))) for b in bins[:5]]
        check(all(a[1] == b[0] for a, b in zip(pairs, pairs[1:])) and
              pairs[-1][1] == Q(bins[-1].split()[0]), "disconnected sieve labels")
        groups[source] = {
            "strictly_descending_bins": all(a > b for a, b in pairs),
            "first_five_sum_percent": fmt(sum(values[:5])),
            "first_five_last_cut_mm": fmt(pairs[-1][1]),
            "later_comparison": subset[-1]["printed_bin"],
            "later_may_percent": fmt(values[-1]),
        }
    check(len(rows) == 21 and [r["printed_percent"] for r in rows if r["source"] == "AN1"]
          == [r["printed_percent"] for r in rows if r["source"] == "WB3"], "version mismatch")
    march = [r for r in rows if r["source"] == "WB4"]
    tokens = [r["printed_percent"] for r in march]
    check(len(march) == 7 and tokens[:2] == ["None", "None"] and all(r["fall"] == "Mar" for r in march),
          "incomplete March particle analysis")
    check(sum(positive(v.replace("·", ".")) for v in tokens[2:]) == 100, "March grain arithmetic")
    groups["WB4"] = {"sum_five_reported_percent": 100, "last_bin_as_given": march[-1]["printed_bin"]}
    return groups


def comparisons(reports, by):
    """Arithmetic checks only. No pair establishes coincident samples or density."""
    def value(key, unit):
        report = reports[key]
        check(report["unit"] == unit and not report["high"], f"bad units or range {key}")
        return positive(report["low"])

    freeman = value("B01", "oz/ft2") * LOADS["oz/ft2"]
    check(freeman == value("B02", "oz/yd2") * LOADS["oz/yd2"], "Freeman area")
    freeman_mile = value("B04", "ton/mi2")
    area = Q(166)
    check(freeman_mile * area == value("B05", "ton"), "Freeman extrapolation")
    check(value("B06", "ton") == value("B25", "ton"), "A1 total repeated")
    check(value("B10", "ton/ac") == value("B13", "ton/ac"), "A2 scaling")
    check(value("B19", "in") == 2 * value("B16", "in"), "newspaper depth variant")

    conditional = []
    for loading, depth in (("B01", "B07"), ("B10", "B09"), ("B17", "B16"), ("B17", "B19")):
        row = reports[loading]
        reading = reports[depth]
        check(reading["unit"] == "in", "depth unit")
        for basis, scale in factors(row["unit"]).items():
            g = positive(row["low"]) * scale / LENGTH["in"]
            first = g / positive(reading["low"])
            other = g / positive(reading["high"]) if reading["high"] else first
            conditional.append(dict(load=loading, depth=depth, basis=basis,
                                    conditional_min_kg_m3=fmt(other), conditional_max_kg_m3=fmt(first)))

    ton_checks = {}
    for basis, mass in TONS.items():
        ton_checks[basis] = {
            "B01_ton_ac": fmt(freeman * AC / mass),
            "B01_minus_B03_ton_ac": fmt(freeman * AC / mass - value("B03", "ton/ac")),
            "R19_ton_ac": fmt(value("R19", "lb/ac") * LB / mass),
            "R21_lb_ac": fmt(value("R21", "ton/ac") * mass / LB),
        }
    march_load = sum(by["RSM"]) * LOADS["g/ft2"]
    march_long_ton = march_load * AC / TONS["long"]
    return conditional, {
        "ton_comparisons": ton_checks,
        "scaling": {
            "common_assumption_area_mi2": int(area),
            "B03_times_640_ton_mi2": fmt(value("B03", "ton/ac") * 640),
            "B04_divided_by_640_ton_ac": fmt(freeman_mile / 640),
            "B04_times_166_ton": fmt(freeman_mile * area),
            "B10_times_640_ton_mi2": fmt(value("B10", "ton/ac") * 640),
            "B11_times_166_ton": fmt(value("B11", "ton/mi2") * area),
            "B17_times_640_times_166_ton": fmt(value("B17", "ton/ac") * 640 * area),
            "R24_times_640_times_166_ton": fmt(value("R24", "ton/ac") * 640 * area),
        },
        "conversion_hypotheses_only": {
            "C02_if_500g_lb_then_2240lb_ton_ac": fmt(sum(by["OSM"]) * 43560 / (500 * 2240)),
            "C12_derived_long_ton_ac": fmt(march_long_ton),
            "C12_if_round_long_ton_to_tenths_then_lb_ac": fmt(round(march_long_ton, 1) * 2240),
        },
    }


def great_circle_km(left, right):
    """Short spherical separations between positions in integer arcminutes N, W."""
    lat1, lon1, lat2, lon2 = [math.radians(v / 60) for v in (*left, *right)]
    h = (math.sin((lat1 - lat2) / 2)**2 + math.cos(lat1) * math.cos(lat2)
         * math.sin((lon1 - lon2) / 2)**2)
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def geographic_checks(reports):
    # MW p.267 gives approximate St Pierre, not a defined point on a ship's chart.
    town = (14 * 60 + 45, 61 * 60 + 10)
    sites = {
        "V05": (11 * 60 + 23, 57 * 60 + 52),
        "V06": (11 * 60 + 21, 57 * 60 + 47),
        "V08": (14 * 60, 57 * 60),
        "V09": (14 * 60, 51 * 60),
        "V10a": (13 * 60 + 22, 49 * 60 + 50),
        "V10b": (14 * 60 + 46, 51 * 60 + 27),
    }

    def dms(v):
        degrees, minutes = divmod(v, 60)
        return f"{degrees}°" + (f"{minutes}′" if minutes else "")

    out = []
    for name, place in sites.items():
        row = reports[name[:3]]
        label = f"{dms(place[0])} N {dms(place[1])} W"
        check(label in row["place"], f"unmatched point {name}")
        d = great_circle_km(town, place)
        out.append(dict(id=name[:3], position=label, km_to_MW_St_Pierre=f"{d:.3f}",
                        statute_miles=f"{d / 1.609344:.3f}", nautical_miles=f"{d / 1.852:.3f}"))
    check(reports["V06"]["place"] == reports["V07"]["place"] and
          reports["V10"]["place"] == reports["V11"]["place"], "check paired coordinates")
    offset = (75 * 60 - (59 * 60 + 37)) * 4
    check("13°04′ N 59°37′ W" in reports["B15"]["place"], "MW location")
    times = ("1902-05-07 14:15", "1902-05-07 15:40", "1902-05-07 16:00", "1902-05-08 05:10")
    local = {t: (datetime.strptime(t, FMT) + timedelta(seconds=offset)).isoformat(" ")
             for t in times}
    return out, {
        "offset_seconds_75W_to_B15_local_mean_solar": offset,
        "MW_267_75W_to_B15_local_mean_solar": local,
        "V05_V06_km": f"{great_circle_km(sites['V05'], sites['V06']):.3f}",
        "V08_V09_km": f"{great_circle_km(sites['V08'], sites['V09']):.3f}",
    }


CENTRES = (289, 470, 648, 826, 1007, 1185, 1368)  # WB4 p.95, zero-based
BAR_HEIGHTS = (421, 833, 522, 326, 36, 57, 48)


def diagram(by, intervals):
    """One-point scale on the largest bar, supplied as a post hoc diagnostic."""
    raw = by["RSM"]
    timed = [r for r in intervals if r["series"] == "RSM"]
    scale = BAR_HEIGHTS[1] / raw[1]
    return [dict(letter=letter, x_px=x, minutes=r["minutes"], measured_px=h,
                 if_amount_px=fmt(q * scale), if_mean_hourly_px=fmt(q * scale * 60 / r["minutes"]))
            for letter, x, h, q, r in zip("abcdefg", CENTRES, BAR_HEIGHTS, raw, timed, strict=True)]


def measure_bars(folder):
    """Optional pixel replication. Requires Pillow and the single verified page."""
    from PIL import Image

    fn = "wib4-n104.jpg"
    data = (folder / fn).read_bytes()
    check(sha256(data).hexdigest() == manifest()[fn]["sha256"], "changed rate diagram")
    with Image.open(io.BytesIO(data)) as scan:
        check(scan.size == (1820, 3316), "rate diagram shape")
        px = scan.convert("L").load()
    out = []
    for x, height in zip(CENTRES, BAR_HEIGHTS, strict=True):
        rows = [sorted(px[u, y] for u in range(x - 15, x + 16)) for y in range(1400, 2345)]
        for threshold in (110, 130, 150, 170, 190, 210):
            for width in (4, 7, 11):
                dark = [i + 1400 for i, r in enumerate(rows) if r[width - 1] < threshold]
                h = max(dark) - min(dark) + 1
                if (threshold, width) == (150, 7):
                    check(abs(h - height) <= 1, "rate diagram outside JPEG tolerance")
                out.append(dict(x_px=x, threshold=threshold, pixels=width, y_first=min(dark),
                                y_last=max(dark), height_px=h))
    return out


def render():
    sources = manifest()
    data = {name: table(name) for name in COLS if name != "upstream"}
    check_locators(sources, data)
    reports = keyed(data["readings"])
    si = converted(reports)
    dates = chronology(keyed(data["chronology"]))
    by, intervals, totals = catches(data["catches"])
    compare = reconcile(by, keyed(data["published"]))
    conditional, checks = comparisons(reports, by)
    ships, geo = geographic_checks(reports)
    checks["context_only"] = geo
    checks["grain_sizes"] = sieve_checks(data["sieves"])
    checks["records"] = {name: len(rows) for name, rows in data.items()}
    checks["source_files"] = len(sources)
    checks["source_bytes"] = sum(int(r["bytes"]) for r in sources.values())
    checks["input_sha256"] = {f"{k}.csv": sha256((SRC / f"{k}.csv").read_bytes()).hexdigest()
                              for k in COLS}
    return {
        "quantities.csv": as_csv(si),
        "calendar.csv": as_csv(dates),
        "intervals.csv": as_csv(intervals),
        "totals.csv": as_csv(totals),
        "reconciliation.csv": as_csv(compare),
        "conditional-ratios.csv": as_csv(conditional),
        "ship-positions.csv": as_csv(ships),
        "diagram.csv": as_csv(diagram(by, intervals)),
        "checks.json": (json.dumps(checks, indent=2, sort_keys=True,
                                   ensure_ascii=False, allow_nan=False) + "\n").encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace derived tables instead of comparing")
    parser.add_argument("--originals", type=Path, help="also check original scans outside the repository")
    parser.add_argument("--fetch", action="store_true", help="fetch absent originals into --originals")
    parser.add_argument("--diagram", type=Path,
                        help="replicate post hoc WB4 pixel checks in this scan directory, needs Pillow")
    args = parser.parse_args()
    if args.fetch and not args.originals:
        parser.error("--fetch requires --originals")
    output = render()
    if args.originals:
        verify_originals(args.originals, args.fetch)
        print("All original scan hashes verified")
    if args.diagram:
        print(as_csv(measure_bars(args.diagram)).decode(), end="")
    if args.write:
        OUT.mkdir(exist_ok=True, parents=True)
    for name, data in output.items():
        path = OUT / name
        if args.write:
            path.write_bytes(data)
        else:
            check(path.is_file() and path.read_bytes() == data, f"missing or changed {name}")
    counts = json.loads(output["checks.json"])["records"]
    print(f"{counts['readings']} documentary entries, {counts['catches']} catch intervals, "
          f"{len(output)} derived files. No fitted input.")


if __name__ == "__main__":
    main()
