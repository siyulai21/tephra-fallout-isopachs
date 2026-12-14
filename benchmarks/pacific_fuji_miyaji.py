"""Reconcile the three plotted Fuji panels and all of Miyaji's circumferential sections."""
import math

from benchmarks.european_airfall import accept, hold, read_csv, record
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_registration import FRAMES, HISTORY, verify_hashes

NAME = "Miyaji (1988), doi:10.5575/geosoc.94.433"
PANELS = {"Kng": "yu", "Syk": "os", "Msd": "index"}
NAMES = {"yu": "Yu-2", "os": "Os", "s18": "S-18"}
TICKS = (1907.5, 1999.5, 2095, 2186, 2278.5, 2371.5)
# This conservative repeat flag is wider than the largest Tokyo point check (~420 m)
# plus a 200 m location symbol radius. It is not the coordinate precision.
NEAR = 800
# Named historical branches. Each choice is tested as a group. Northwest exposures
# are not mapped to the disputed Yamanaka beds by bearing alone.
NORTH = {5, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 25, 28,
         29, 30, 31, 32, 33, 34, 36, 41, 42, 45, 46, 91, 92}
UNREADABLE = {
    93: "55 adjoins two dashes. Its mark cannot be isolated from the 5.",
    94: "The putative 200 dot touches a dash in a crowded inner lobe.",
    97: "16 labels the dashed contour here. A distinct second site mark cannot be established.",
}
LOG_DECISIONS = {
    573: "Suginasawa is the same locality as 702 Loc. 115 by Yamamoto (2020) §3.7. The two slope sections differ.",
    100: "Separate Yu-2 and lower S-18 with subsidiary units between.",
    356: "Within 100 m of Sukawa Bridge. Yu-2 and the upper S-18 subbed agree with the revised section. Use the later complete log once.",
    930: "The lower guide joins S-18 across this column above Gomf. S-17′ at the preceding station is a different, lower leader.",
    933: "Separate scoria on either side of the thin weathered strip below FTT. The added 17 cm mark adjoining the foot of the 1 falls within the upper envelope.",
    357: "The depicted stack terminates above the targets.",
    230: "Use both guides immediately above the local S-16 stack. The second guide tracks S-18.",
    216: "Figure 3 joins stations 216 and 218. Count the shared log once. Which wall contributes each target is unresolved.",
    218: "See composite 216+218. The shared column cannot be counted at both points.",
    980: "The broken Yu-2 line traverses soil. The next distinct scoria ends at the S-18 guide. No support here for treating nearby Y064 as a 250 cm Yu-2 bed.",
    683: "S-18 over weathered tephra. Os lies below a lahar and above KgP. Its upper contact undulates from y 1723 to 1730 px. The basal stroke extends to 1827 px. Keep Osfl-2 and Osfl-3 separate.",
    628: "Possible correspondence of the ash bed above KgP with the numerical Os mark. No separate labeled S-18. The section alone is inconclusive.",
    699: "The near-surface ash thickness and map position support the link to the Os label. Avoid double counting.",
    689: "The narrow lower ash band may correspond to Os. It is insufficient to establish a unique log tie.",
    514: "The thin S-18 band grades into indistinct strokes. The upper scoria shares its base level with Yu-2 at 507.",
    507: "Two discrete scoria beds with a weathered interbed. The map symbol in Fig. 1 overlaps cone 32. Fig. 5 has no uniquely matching Yu-2 reading.",
    813: "No unequivocal target. The diagram shows Kor, TIG and N15.",
    883: "S-18 tied to 902 below S-19 and above S-17′. Its own contact with S-19 is rechecked at the horizontal stroke.",
    1013: "The depicted stack ends in secondary material above the Yu-2 guide.",
    902: "Northern succession. The dated eastern sequence is not established here. The published S-12 identification at depth was later revised.",
    917: "East of Lake Yamanaka. A younger upper scoria is plausible. Both plotted horizons require independent dates.",
}


def bounds(first, last):
    """Include 2 pixels at each contact and 2 pixels at each end of the five-metre rule."""
    span = TICKS[-1]-TICKS[0]
    length = last-first
    if length <= 4 or max(abs(t-TICKS[0]-j*span/5) for j, t in enumerate(TICKS)) > 2:
        raise ValueError("Check Figure 3 scale")
    return (math.floor(500*(length-4)/(span+4)), math.ceil(500*(length+4)/(span-4)))


def layers():
    rows = []
    for r in read_csv(HISTORY/"miyaji-logs.csv"):
        n = int(r["station"])
        x, y = float(r["map_x"]), float(r["map_y"])
        for layer in ("yu", "s18", "os"):
            second, envelope = "", ("", "")
            a, b = r[layer+"_top"], r[layer+"_base"]
            if n == 883 and layer == "s18":
                a, b = r["revised_first_s18_top"], r["revised_first_s18_base"]
            if a:
                top, base = float(a), float(b)
                envelope = bounds(top, base)
                if n == 683 and layer == "os":
                    # First-line picks do not capture the wavy upper contact.
                    envelope = bounds(1730, base)[0], bounds(top, 1827)[1]
                if layer != "os":
                    k = "revised_second_s18_" if layer == "s18" and r["revised_second_s18_top"] else "second_"+layer+"_"
                    u, v = float(r[k+"top"]), float(r[k+"base"])
                    if max(abs(u-top), abs(v-base)) > 1:
                        raise ValueError(f"Inconsistent contact picks at {n} {layer}")
                    second = round((v-u)*500/(TICKS[-1]-TICKS[0]), 2)
            mark = r.get(layer+"_mark", "")
            rows.append(dict(station=n, layer=layer, index_x=x, index_y=y, section_x=r["log_x"],
                             top_px=a, base_px=b, estimated_cm=round((base-top)*500/(TICKS[-1]-TICKS[0]), 2) if a else "",
                             second_cm=second, low_cm=envelope[0], high_cm=envelope[1], comparison_mark=mark,
                             comparison_m="", comparison_cm="", alignment="", note=LOG_DECISIONS[n]))
    if len(rows) != 63 or {r["station"] for r in rows} != set(LOG_DECISIONS):
        raise ValueError("Incomplete historical sections")
    return rows


def maps():
    """The connected component screen deliberately includes dashes, serifs and marginal lettering."""
    rows = []
    for m in read_csv(HISTORY/"miyaji-marks.csv"):
        code, panel = m["key"], m["panel"]
        j = int(code[-3:])
        first, second = m["first_cm"], m["independent_cm"]
        label = first
        if panel != "ho" and first != second:
            if (panel, j) not in {("os", 17), ("os", 19), ("os", 91), ("yu", 97)}:
                raise ValueError(f"Unexpected mark dispute at {code}")
            if panel == "os":
                label = second
        note = m["review"]
        if panel == "os" and j in (17, 19):
            note = ("The 100 and 120 labels can be interchanged. The 683 section supports the second reading. "
                    "Neither label enters the principal fit.")
        elif panel == "yu" and j in UNREADABLE:
            note = UNREADABLE[j]
        if not label:
            interpretation = "screened out"
        elif panel == "ho":
            interpretation = "whole Hōei, phase unavailable"
        elif panel == "yu" and j in UNREADABLE:
            interpretation = "uncertain mark"
        elif label == "0":
            interpretation = "no stated detection threshold"
        elif label.startswith("+"):
            interpretation = "undefined plus qualifier"
        elif label.isdecimal() and int(label) > 0:
            interpretation = "plotted thickness"
        else:
            raise ValueError(f"Check map mark {code}")
        rows.append(dict(key=code, panel=panel, x_px=m["x"], y_px=m["y"], literal_cm=label,
                         interpretation=interpretation, review=note))
    if len(rows) != 216 or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Incomplete map screen")
    return rows


def link_logs(logs, marks):
    """Test probable Fig. 1 to Fig. 5 recurrences. No match creates a second thickness."""
    links = {}
    for r in logs:
        p = FRAMES["index"].locate(r["index_x"], r["index_y"])
        nearby = []
        for mark in marks.values():
            if not mark["literal_cm"] or mark["panel"] != r["layer"]:
                continue
            q = FRAMES[r["layer"]].locate(float(mark["x_px"]), float(mark["y_px"]))
            d = GEOD.inv(*p, *q)[2]
            if d <= NEAR:
                nearby.append((d, mark["key"], mark["literal_cm"]))
        r["marks_within_800m"] = " | ".join(f"{code} {label} cm at {d:.1f} m" for d, code, label in sorted(nearby))
        if not r["comparison_mark"]:
            if r["top_px"] and any(v.isdecimal() and r["low_cm"] <= int(v) <= r["high_cm"] for _, _, v in nearby):
                raise ValueError(f"Review a possible historical repeat at {r['station']} {r['layer']}")
            continue
        m = marks[r["comparison_mark"]]
        q = FRAMES[r["layer"]].locate(float(m["x_px"]), float(m["y_px"]))
        d = GEOD.inv(*p, *q)[2]
        match = r["low_cm"] <= int(m["literal_cm"]) <= r["high_cm"]
        r.update(comparison_m=round(d, 1), comparison_cm=m["literal_cm"],
                 alignment="compatible" if match and d <= NEAR else "uncertain")
        if r["alignment"] == "uncertain":
            continue
        if m["key"] in links:
            raise ValueError("Two logs matched one historical reading")
        links[m["key"]] = r
    return links


def compare(sites, key, panel, x, y):
    nominal = FRAMES[panel].locate(float(x), float(y))
    alternative = FRAMES[panel].locate(float(x), float(y), tokyo=False)
    def nearest(p):
        return min((GEOD.inv(*p, *loc)[2], station) for station, loc in sites.items())
    d, station = nearest(nominal)
    other_d, other = nearest(alternative)
    return dict(id=key, panel=panel, x_px=x, y_px=y, longitude=f"{nominal[0]:.5f}", latitude=f"{nominal[1]:.5f}",
                wgs_lon=f"{alternative[0]:.5f}", wgs_lat=f"{alternative[1]:.5f}",
                location_shift_m=round(GEOD.inv(*nominal, *alternative)[2], 1),
                nearest_survey=station, distance_m=round(d, 1), nearest_if_wgs=other,
                distance_if_wgs_m=round(other_d, 1))


def augmented(rows, unit, extra):
    """One row per physical candidate. Exact source aliases replace or support an existing row."""
    verify_hashes()
    positions = {r["id"]: (float(r["longitude"]), float(r["latitude"])) for r in rows if r["kind"]}
    known = {r["id"]: r for r in rows}
    panel = PANELS[unit]
    logs = layers()
    marks = {r["key"]: r for r in maps()}
    links = link_logs(logs, marks)
    locations = []
    for r in rows:
        r.update(history_group="", historical_station="", historical_nearest_m="",
                 alternate_longitude="", alternate_latitude="", superseded_kind="", superseded_cm="", superseded_reason="")

    def add(row, key, x, y, site, raw, layer, station, low, high, note, ref):
        pos = compare(positions, key, row, x, y)
        locations.append(pos)
        record_row = record(key, site, pos["longitude"], pos["latitude"], str(raw),
                            "Historical section" if row == "index" else "Historical field map", ref)
        current = dict.fromkeys(rows[0], "")
        current.update(record_row)
        current.update(site_id=key, historical_station=station, historical_nearest_m=pos["distance_m"], alternate_longitude=pos["wgs_lon"],
                       alternate_latitude=pos["wgs_lat"], history_group="survey")
        rows.append(current)
        j = int(key[-3:])
        if row == "yu" and j == 48:
            if (station, pos["nearest_survey"], str(raw)) != (573, "FJ702-115", "94"):
                raise ValueError("Check the named Suginasawa overlap")
            old = known["FJ702-115"]
            if (old["kind"], old["value_cm"]) != ("lower_limit", "25.5"):
                raise ValueError("Unexpected Suginasawa minimum")
            old.update(reference=old["reference"]+" / "+ref, historical_station=573,
                       superseded_kind=old["kind"], superseded_cm=old["value_cm"], superseded_reason=old["decision"])
            accept(old, "measurement", 94,
                   "Miyaji 573 is this locality (Yamamoto 2020 §3.7). The older 94 cm mark agrees with the 86 px log between S-23 and S-21. "
                   "Use the fuller section once. The later 25.5 cm with FJM420 is a retained minimum on the slope. Test that lower reading.")
            hold(current, "duplicate", "Same locality. Use the older thickness with the published field position.", old["id"])
        elif row == "index" and j == 573:
            hold(current, "duplicate", "Same locality as FJ702-115. Retain its newer complete 17 cm S-18 with sample SB04. Test the thicker earlier interval separately.", "FJ702-115")
        elif station == 356:
            hold(current, "duplicate", LOG_DECISIONS[356], "FJ732-62")
        elif row == "index" and j == 216:
            hold(current, "unresolved_horizon", LOG_DECISIONS[j])
        elif row == "index" and j == 507:
            hold(current, "unresolved_horizon", LOG_DECISIONS[j])
        elif row == "yu" and j in UNREADABLE:
            hold(current, "", UNREADABLE[j])
        elif raw == "0":
            hold(current, "", "Printed zero without a surveyed detection limit or a preservation control.")
        elif str(raw).startswith("+"):
            hold(current, "occurrence_only", "The author uses a plus alone and before numerals without defining it. No unequivocal measured endpoint.")
            if raw != "+":
                current["history_group"] = "plus"
        elif row == "os" and j in (17, 19):
            hold(current, "unclear_thickness", note+" Both also fall inside the repeat screen.")
        elif pos["distance_m"] <= NEAR:
            hold(current, "unresolved_horizon",
                 f"Possible shared locality with {pos['nearest_survey']} at {pos['distance_m']} m. "
                 "No demonstrated separate exposure within the position uncertainty. Test the less restrictive screen.")
            current["history_group"] = "repeat and north" if row == "yu" and j in NORTH else "repeat"
        elif (row == "yu" and j in NORTH) or (row == "index" and layer == "s18" and j in (902, 917)):
            hold(current, "attribution_uncertain",
                 "Northern to northeastern succession. The historical name cannot distinguish the eastern sequence from the younger Yamanaka beds here. "
                 "Test the original correlation separately.")
            current["history_group"] = "north"
        else:
            explanation = (note+" " if note else "")+"Outside the repeat screen. "
            if row == "index":
                accept(current, "interval", low, explanation+"Use the discrete scoria and contact envelope in Fig. 3.", high)
            else:
                accept(current, "measurement", raw, explanation+"Use the printed field value at this mark.")
        if current["accepted_id"] and not current["kind"]:
            current["history_group"] = "shared"
        elif current["history_group"] == "survey" and not current["kind"]:
            current["history_group"] = "held"

    for m in marks.values():
        if m["panel"] != panel or not m["literal_cm"]:
            continue
        key = m["key"]
        alias = links.get(key)
        station = alias["station"] if alias else ""
        site = f"Miyaji {NAMES[panel]} {key[-4:]}"
        ref = f"{NAME}, p. 443 Fig. 5 {NAMES[panel]}, {key}"
        if station:
            ref += f" / Figs. 1 and 3, probable section {station}"
        add(panel, key, m["x_px"], m["y_px"], site, m["literal_cm"], panel, station, "", "", m["review"], ref)
    for r in logs:
        n = r["station"]
        layer = r["layer"]
        if not r["top_px"] or (layer, unit) not in {("yu", "Kng"), ("s18", "Msd")}:
            continue
        if layer == "yu" and r["comparison_mark"]:
            continue
        key = f"MY88-L{n:03d}"
        a, b = r["low_cm"], r["high_cm"]
        ref = f"{NAME}, pp. 435 and 438, Figs. 1 and 3, section {n} {NAMES[layer]}"
        add("index", key, r["index_x"], r["index_y"], f"Miyaji section {n}", f"{a}–{b}", layer, n, a, b, r["note"], ref)
    extra["historical-positions.csv"] = locations
    extra["historical-sections.csv"] = [r for r in logs if r["layer"] == ("s18" if unit == "Msd" else panel)]
    if unit != "Msd":
        extra["historical-marks.csv"] = [r for r in marks.values() if r["panel"] == panel]
    return rows
