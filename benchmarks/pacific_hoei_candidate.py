"""Freeze a source-only candidate for the Hōei opening fall. No model runs."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json

from benchmarks.european_airfall import ROOT, accept, hold, json_bytes, read_csv, record
from benchmarks.fuji_airfall import MIYAJI, VENT as OLD_VENT
from benchmarks.japanese_caldera_airfall import GEOD, publication_files
from benchmarks.pacific_hoei_magill import literal, numeric, records
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, as_csv, require

SOURCE, AUDIT = BASE/"opening-candidate", REVIEW/"opening-candidate"
SLUG = "fuji-hoei-revision/opening-candidate"
STEM = "fuji-1707-ho-ia-revision"
REPORT = ROOT/f"data/replay/{STEM}-reported.csv"
FIT = ROOT/f"data/replay/{STEM}-fitting.csv"
RELEASE = ROOT/"data/replay/fuji-1707-unit-a-reported.csv"
TITLE = ("Candidate. Preserved opening white pumice fallout of Fuji on 16 December 1707, "
         "Ho-Ia or A. Excludes probable Ho-Ib, unresolved composites and proximal surge.")
LOCK = "7cc64abaf9514df3d350f72100ca58ebe05a93a088d692a583fc210285bfdc91"


def file_hashes():
    path = SOURCE/"source-checks.json"
    require(sha256(path.read_bytes()).hexdigest() == LOCK, "Review source pin")
    checks = json.loads(path.read_bytes())
    for k, v in checks.items():
        path = ROOT / k
        if path.parent == ROOT / "data/inputs" and path.name.startswith("fuji-1707-unit-a-"):
            path = ROOT / "data/replay" / path.name
        require(sha256(path.read_bytes()).hexdigest() == v, f"Review {k}")
    return checks


def by(rows, key):
    table = {r[key]: r for r in rows}
    require(len(table) == len(rows), f"Repeated {key}")
    return table


def ll(r):
    return float(r["longitude"]), float(r["latitude"])


def separation(a, b):
    return GEOD.inv(*ll(a), *ll(b))[2]


def polar(vent, r):
    azimuth, _, metres = GEOD.inv(*vent, *ll(r))
    return azimuth % 360, metres


def table(name):
    return read_csv(REVIEW/(name+".csv"))


def keyed(name, key):
    return by(table(name), key)


def station(key):
    return f"HO-A-{int(key):03d}"


def mark(key):
    return f"MY84-{key}"


def log(key):
    return "GS732-"+key


def entry(key, site, at, raw, source, ref, group, *, original=None, comparison="",
          evidence_class="", linked="", parent="", whole="", mp="", ml="", note=""):
    """Only use raw for an A or assigned-A reading, never a containing layer or particle."""
    r = record(key, site, at["longitude"], at["latitude"], raw, source, ref)
    start = original or at
    r.update(survey=group, original_lon=start["longitude"], original_lat=start["latitude"],
             outcome=evidence_class, compare=comparison, paired=linked, containing_bed_cm=parent,
             whole_cm=whole, max_pumice_mm=mp, max_lithic_mm=ml, source_note=note)
    return r


def phase_points(kml):
    units = by([r for r in table("nihon-review/units") if r["unit"] == "A"], "loc_id")
    anchors = keyed("nihon-review/stations", "loc_id")
    tokyo = json.loads((REVIEW/"hongo-2002/receipt.json").read_bytes())["hypothesis"]
    marks = by([r for r in table("magill-review/phase-marks") if r["phase"] == "A"], "loc_id")
    require(set(marks) == {str(k) for k, row in kml.items() if numeric(literal(row, "A"))},
            "Check measured point correspondence")
    for k, site in kml.items():
        raw = literal(site, "A")
        at = tokyo if k == 72 else site
        ref = f"{MIYAJI}, Unit A loc-id={k}"
        if str(k) in anchors:
            a = anchors[str(k)]
            require(ll(a) == ll(site) and a["kml_A"] == site["A"], "Nihon section identity")
            ref += " / Miyaji et al. (Nihon, 2011), "+a["locator"]
        if k in {6, 28}:
            ref += ", Table 2 p. 232"
        if k == 72:
            ref += " / Magill et al. (2015) p. 4, probable YGS02 site from Fig. 19 and map 66-1"
        if k in {40, 60}:
            ref += " / Baba et al. (2022), section 8.2"
        label = site["A"]
        if str(k) in marks:
            q = marks[str(k)]
            require(label == q["point_label"], "Check plot labels")
            label += f'. Magill A axis {q["cm_from_axis"]} cm, half tick {q["half_tick_cm"]} cm'
        r = entry(station(k), site["site"], at, raw, "Unit A KML", ref, "Miyaji 2011",
                  original=site, note=label)
        if raw in ("0", "+", ""):
            reason = {
                "+": "Reported A occurrence with no calibrated thickness or limit.",
                "0": "Printed zero has no local inspection or preservation threshold.",
                "": "No A reading. Other labels establish no inspection or detection limit.",
            }[raw]
            r["outcome"] = {"0": "zero", "+": "presence", "": "unreported"}[raw]
            if k == 77:
                r["compare"] = mark("R013")
                hold(r, "occurrence_only", reason+" R013 supplies a possible earlier measurement.",
                     mark("R013"))
            else:
                hold(r, "occurrence_only" if raw == "+" else "unresolved_horizon", reason)
        elif k in (40, 60):
            r["outcome"] = "reassigned"
            hold(r, "attribution_uncertain", "Earlier A assignment now probable Ho-Ib. Brown banding, "
                 "distinct clast interiors and proximal stratigraphy outweigh the former correlation.")
        elif k in (6, 28):
            corrected = f'{float(units[str(k)]["table_cm"]):g}'
            r["outcome"] = "table"
            accept(r, "measurement", corrected, "Original measured centimetres in the section table. "
                   "The point labels have lower numerical precision.")
        elif k == 72:
            r["outcome"] = "inferred position"
            accept(r, "measurement", tokyo["phase_A_cm_approx"], "Approximate 2 mm in a 20 mm layer "
                   "from the site account. YGS02 hatch midpoint is a working location. The "
                   "excavation link remains unconfirmed. The KML label conflicts with the text.")
        elif numeric(raw):
            r["outcome"] = "reported"
            reason = "Use the published A numeral in cm. The measured plot supports the depth convention."
            if k in (61, 62):
                reason += " Nearby reinterpretation has no direct assignment to this pit. Test removal."
            accept(r, "measurement", raw, reason)
        else:
            raise ValueError(f"Unreviewed KML label at {k}")
        yield r


def map_sites(kml, symbols):
    marks = keyed("miyaji-review/marks", "mark")
    positions = keyed("station-registration/positions", "mark")
    choices = by(read_csv(SOURCE/"map-review.csv"), "mark")
    require(set(marks) == {k for k in positions if k.startswith("A")} | set(choices),
            "Missing original station")
    for m, raw in marks.items():
        panel = m[0]
        regional = panel == "R"
        at = raw if regional else positions[m]
        d = choices.get(m, {})
        comparison = d.get("comparison", "")
        other = station(comparison) if comparison.isdigit() else comparison
        paired = positions[m]["paired_panel"] if not regional else ""
        outcome = d.get("outcome", "whole")
        fig = {"A": "4A", "B": "4B", "R": "1"}[panel]
        source = {"A": "Whole surviving Hōei", "B": "Mapped Ho-Ia", "R": "Regional Ho-Ia survey"}[panel]
        ref = f"Miyaji (1984), Fig. {fig}, {m} at original pixel ({raw['x_px']}, {raw['y_px']})"
        r = entry(mark(m), f"Miyaji {m}", at, raw["basal_cm"], source, ref, "Miyaji 1984 "+fig,
                  original=raw, comparison=other, evidence_class=outcome,
                  linked=mark(paired) if paired else "", whole=raw["preserved_cm"],
                  mp=raw["mp_mm"], ml=raw["ml_mm"], note="Map label "+raw["printed"])
        if panel == "A":
            require(not raw["basal_cm"], "Whole-deposit duplication")
            hold(r, "", "Paired B mark has the basal decision." if paired
                 else "Only whole thickness. No matched A component or inspection threshold.")
            yield r
            continue
        counterpart = kml[int(comparison)] if comparison.isdigit() else symbols[comparison]
        if outcome == "repeat":
            require(float(literal(counterpart, "A")) == float(raw["basal_cm"]), f"Depth tie at {m}")
        if outcome == "add":
            require(numeric(raw["basal_cm"]), f"Unquantified positive {m}")
            accept(r, "measurement", raw["basal_cm"], d["reason"])
        elif outcome in ("repeat", "cluster"):
            require(numeric(literal(counterpart, "A")), f"Unresolved preferred station at {m}")
            hold(r, "", d["reason"], other)
        elif outcome in ("conflict", "reassigned"):
            hold(r, "attribution_uncertain" if comparison == "MK5" else "", d["reason"])
        elif outcome == "presence":
            require(raw["printed"] == "+", f"Regional presence {m}")
            hold(r, "occurrence_only" if m == "R011" else "", d["reason"])
        elif outcome == "open":
            require(raw["printed"] == "open", f"Regional open mark {m}")
            hold(r, "" if m in {"R018", "R019"} else "unresolved_horizon", d["reason"])
        else:
            raise ValueError(f"Unreviewed {m}")
        yield r
    for mark_row in table("miyaji-review/particle-density"):
        if mark_row["linked"]:
            continue
        m = mark_row["mark"]
        r = entry(mark(m), "Miyaji "+m, mark_row, "", "Unmatched apparent density",
                  f"Miyaji (1984), Fig. 10A, {m}", "Miyaji 1984 density", evidence_class="density",
                  comparison=mark(mark_row["nearest_basal"]),
                  note=mark_row["apparent_read"]+" g/cm³, graticule position")
        hold(r, "", "No matched thickness. A density measurement cannot resolve an independent station.")
        yield r


def log_sites():
    choices = by(read_csv(SOURCE/"gsj-review.csv"), "site_id")
    for raw in table("gsj-review/sites"):
        k = raw["site_id"]
        d = choices.pop(k, {})
        outcome = d.get("outcome", raw["working_use"])
        compare = station(d["comparison"]) if d else ""
        ref = f"GSJ OFR 732, workbook 3, sheet {raw['worksheet']}"
        if raw["locator"]:
            ref += ", "+raw["locator"]
        if k in ("020804-1", "031031-4", "090913-2"):
            ref += " / Yamamoto et al. (2020), Fig. "+{
                "020804-1": "6", "031031-4": "7", "090913-2": "8"}[k]
        whole, trial = raw["surviving_hoei_cm"], raw["trial_cm"]
        parent = trial if outcome == "composite" else whole if outcome == "whole" else ""
        r = entry(log(k), k+" "+raw["locality"], raw, "" if parent else trial,
                  raw["category"] or "No Hōei label", ref, "GSJ OFR 732", comparison=compare,
                  evidence_class=outcome, parent=parent, whole=whole, note=raw["description"])
        if outcome in ("add", "add broad"):
            require(numeric(trial) and raw["working_use"] == "candidate", "Check GSJ decision")
            accept(r, "measurement", trial, d["reason"])
        elif outcome == "cluster":
            hold(r, "", d["reason"], compare)
        elif outcome in ("composite", "whole"):
            hold(r, "unclear_thickness", d["reason"])
        elif outcome in ("pale", "chart", "parenthesis"):
            hold(r, "attribution_uncertain", d["reason"])
        elif outcome == "occurrence":
            hold(r, "unresolved_horizon", raw["description"]+". Basal pumice need not isolate A.")
        elif outcome in ("sequence", "soil"):
            hold(r, "unresolved_horizon", raw["description"]+". No direct A depth.")
        elif outcome == "unlisted":
            hold(r, "", "No Hōei attribution in this profile. No detection inference.")
        else:
            raise ValueError(f"Unreviewed GSJ station {k}")
        yield r
    require(not choices, "Unmatched GSJ review")


def other_sites(symbols):
    # Do not generate proxy coordinates or derived zeros at incomplete sections.
    for site in table("southern-trenches/positions"):
        k = site["station"]
        r = entry("TK07-"+k, k+" "+site["site"], site, "", "Southern flank profile",
                  "Takada and Kobayashi (2007), "+site["section"], "Takada and Kobayashi 2007",
                  evidence_class=site["role"])
        hold(r, "" if site["role"] in ("unlisted", "truncated") else "unresolved_horizon",
             site["decision"])
        yield r
    for k, (group, depth, reason) in enumerate((
            ("1", "20–40", "Probable surge at the edge of crater II."),
            ("1", "5–12", "Probable surge at the edge of crater II."),
            ("3", "≥600", "Exposed section ends in Unit 3. Basal stratigraphy unresolved."),
            ("2", "20–40", "Fragmentary B-equivalent material at a revisited locality near MK-2."),
            ("2", "0–30", "Fragmentary B-equivalent material. Its local absence cannot constrain A.")),
            start=1):
        s = "Loc"+str(k)
        r = entry("BA22-"+s, "Baba "+s, symbols[s], "", "Proximal Unit "+group,
                  "Baba et al. (2022), Figs. 1–2, "+s, "Baba 2022", evidence_class="proximal",
                  note="Unit "+group+" interval "+depth+" cm")
        hold(r, "attribution_uncertain" if k <= 2 else "unresolved_horizon", reason)
        yield r
    yb = keyed("yubune-2019/positions", "key")["TR17"]
    r = entry("YB19-TR17", "Yubune Castle TR17 north wall", yb, "", "Undivided pumice",
              "Katsumata et al. (2019), pp. 33–35, Figs. 18–19, 10.24484/sitereports.54343",
              "Katsumata 2019", evidence_class="composite",
              parent="7.67–8.11 graphic", note="Layer V on cultivated ground. Furrow-scale redistribution.")
    hold(r, "unclear_thickness", "The grouped bed does not distinguish A and B.")
    yield r
    nk = keyed("midono-1986/identity", "key")["NK86-fit"]
    r = entry("NK86-fit", "Midono", nk, "", "Undivided pumice",
              "Nakamura et al. (1986), p. 255 and Figs. 1–2", "Nakamura 1986",
              evidence_class="composite", parent="~13 graphic", whole="270",
              note="Selected white pumice in a mixed parent bed. Position inferred from Fig. 1.")
    hold(r, "unclear_thickness", "One unit represents Ho-I. No direct A subdivision or secure repeat.")
    yield r
    for t in table("miyaji-columns/sections"):
        r = entry("MY84-F3-"+t["section"], t["section"], {"longitude": "", "latitude": ""},
                  t["basal_cm"] if t["basal_interpretation"] == "Ia" else "", "Profile sketch",
                  "Miyaji (1984), Fig. 3, "+t["section"], "Miyaji 1984 Fig. 3", evidence_class="sketch",
                  note=t["remarks"])
        hold(r, "", "Only radial distance or direction represented. Possible overlap with Fig. 4B.")
        yield r
    for t in table("tsuya-1955/survey"):
        require(not t["Ho_Ia_cm"], "New acidic subdivision")
        r = entry(t["id"], t["locality"] or "Tsuya "+t["number"], t, "", "Historic comparison",
                  "Tsuya (1955), "+t["locator"]+", no. "+t["number"], "Tsuya 1955",
                  evidence_class=t["inclusion"], note=t["conflict"], whole=t["both_components_cm"])
        hold(r, "", "Original acidic and basaltic classes and historical accounts give no isolated A.")
        yield r


def assemble(kml, symbols):
    rows = list(phase_points(kml))+list(map_sites(kml, symbols))+list(log_sites())+list(other_sites(symbols))
    ids = by(rows, "id")
    counts = Counter(r["survey"] for r in rows if r["kind"])
    require(counts == {"Miyaji 2011": 67, "Miyaji 1984 4B": 19, "Miyaji 1984 1": 4,
                       "GSJ OFR 732": 8}, f"Review source mix {counts}")
    require(len({ll(r) for r in rows if r["kind"]}) == sum(counts.values()), "Duplicate fit coordinate")
    for r in rows:
        require(r["decision"] and r["outcome"], f"Incomplete review {r['id']}")
        if r["kind"]:
            require(r["kind"] == "measurement" and numeric(r["value_cm"]), "Check selected source")
        if r["accepted_id"]:
            require(ids[r["accepted_id"]]["kind"], "Check duplicate pointer")
        if r["compare"]:
            require(r["compare"] in ids or r["compare"] == "MK5", "Check comparison target")
        if r["paired"]:
            require(ids[r["paired"]]["paired"] == r["id"], "Asymmetric map pair")
        if r["longitude"]:
            azimuth, distance = polar(ll(symbols["opening"]), r)
            r.update(bearing_deg=round(azimuth, 3), distance_km=round(distance/1000, 4))
        else:
            r.update(bearing_deg="", distance_km="")
    return rows


def pair_geometry(vent, x, y):
    ax, dx = polar(vent, x)
    ay, dy = polar(vent, y)
    gap = separation(x, y)
    require(abs(dx-dy) <= gap+1e-6, "Invalid geodesic displacement")
    return dict(separation_m=round(gap, 2), from_opening_m=round(dx, 2), other_from_opening_m=round(dy, 2),
                radial_change_m=round(dy-dx, 2), turn_deg=round((ay-ax+180) % 360-180, 4))


def controls(kml, symbols):
    """No pair selection from thicknesses or from a reconstruction."""
    rows = []
    vent = ll(symbols["opening"])

    def add(label, name, source, candidates, same_keys, description):
        require(set(same_keys) <= set(candidates), "Unknown named locality")
        for i, k in enumerate(sorted(candidates, key=lambda k: (separation(source, candidates[k]), k)), 1):
            y = candidates[k]
            rows.append(dict(source=label, left=name, right=k, interpretation=(
                "same locality" if k in same_keys else "distinct locality"),
                rank=i, **pair_geometry(vent, source, y), explanation=description))

    # The 2022 diamonds identify old localities in their own terrain frame.
    # The two registrations share those diamonds and are not two independent samples.
    relief = by([p for p in table("opening-relief/symbols")
                 if p["geometry"] == "similarity" and p["region"] == "all"], "symbol")
    mk = {"MK2": 60, "MK4": 40}
    for label, obs in (("Baba GSI", symbols), ("Baba GLO-30", relief)):
        for target in mk:
            add(label, target, obs[target], {station(i): kml[i] for i in mk.values()}, [station(mk[target])],
                "MK-2 and MK-4 named and mapped separately. Same-name match refers to a locality only.")
    # Figures 1 and 2 unambiguously separate these two measured sites on the same survey.
    for a, b in (("Loc1", "Loc2"), ("Loc4", "Loc5"), ("MK2", "MK5"), ("MK4", "MK5")):
        add("Baba GSI", a, symbols[a], {b: symbols[b]}, [],
            "Separately mapped in Baba et al. Fig. 1. Not an estimate of between-survey displacement.")
    # The 2011 Nihon station coordinates check publication identity and table handling.
    # They do not measure independently observed GPS error.
    points = keyed("nihon-review/stations", "loc_id")
    for key, obs in points.items():
        require(kml[int(key)]["site"] == obs["kml_site"], "Nihon name mismatch")
        add("Nihon", obs["name"], obs, {station(i): kml[int(i)] for i in points}, [station(key)],
            "Published names and five-decimal coordinates. Shared survey.")
    # Only the places with an explicit section link enter this group.
    gsj = keyed("gsj-review/sites", "site_id")
    earlier = keyed("gsj-review/location-checks", "loc")
    for loc in ("2", "7", "11"):
        obs = earlier[loc]
        name = obs["nearby_id"]
        add("GSJ earlier", "2011 Loc. "+loc, obs, {log(name): gsj[name]}, [log(name)],
            "Survey-linked localities. Do not assume the same vertical transect.")
    add("GSJ earlier", "2011 Loc. 6", earlier["6"], {log("031031-4"): gsj["031031-4"]}, [],
        "Separate upper and lower Maboroshinotaki localities.")
    return rows


def comparisons(kml, symbols, rows):
    """Show alternatives to every decision, with literal A/B and candidate whole values."""
    vent = ll(symbols["opening"])
    grouped = keyed("grouped-labels/stations", "loc_id")
    hs = by([q for q in table("magill-review/whole-sequence") if q["loc_id"]], "loc_id")
    records_out = []
    for row in rows:
        if row["survey"] == "Miyaji 2011" or not row["longitude"] or row["outcome"] == "unlisted":
            continue
        ranked = sorted((separation(row, p), k) for k, p in kml.items())
        for rank, (distance, k) in enumerate(ranked, 1):
            chosen = station(k) == row["compare"]
            if rank > 3 and distance > (6000 if row["survey"] == "Miyaji 1984 1" else 1500) and not chosen:
                continue
            t = kml[k]
            plot = hs.get(str(k), {})
            group = grouped.get(str(k), {})
            printed, mapped = literal(t, "A"), row["source_value_cm"]
            change = round(float(printed)-float(mapped), 3) if numeric(printed) and numeric(mapped) else ""
            records_out.append(dict(
                id=row["id"], outcome=row["outcome"], paired=row["paired"],
                value_or_trial_cm=mapped, preserved_cm=row["whole_cm"], on_review=chosen,
                rank=rank, loc_id=k, site=t["site"], **pair_geometry(vent, row, t),
                kml_A=printed, kml_B=literal(t, "B"), change_to_numeric_A_cm=change,
                HS=plot.get("id", ""), HS_axis_cm=plot.get("measured_axis_cm", ""),
                HS_reading=plot.get("reading", ""), groups=group.get("group_ids", ""),
                grouped_labels_add_once_unverified=group.get("distinct_sum", "")))
    return records_out


def near_pairs(vent, rows):
    keep = {r["id"]: r for r in rows if r["kind"]}
    closest = {}
    for i, p in keep.items():
        nearest = sorted((separation(p, q), j) for j, q in keep.items() if i != j)
        closest[i] = {k: rank for rank, (_, k) in enumerate(nearest, 1)}
    pairs = []
    for i, j in combinations(keep, 2):
        a, b = keep[i], keep[j]
        minimum = min(closest[i][j], closest[j][i])
        if minimum <= 2 or separation(a, b) <= 1000:
            pairs.append(dict(first=i, second=j, first_cm=a["value_cm"], second_cm=b["value_cm"],
                              first_to_second_rank=closest[i][j], second_to_first_rank=closest[j][i],
                              **pair_geometry(vent, a, b)))
    return sorted(pairs, key=lambda x: (x["separation_m"], x["first"], x["second"]))


def difference(r, before):
    return round(GEOD.inv(float(before["Lon"]), float(before["Lat"]), *ll(r))[2], 2)


def changes(rows):
    prior = by(read_csv(RELEASE), "EvidenceID")
    change = []
    for r in rows:
        k = r["id"]
        before = prior.pop(k, {})
        if not before and r["survey"] != "Miyaji 2011" and not r["kind"]:
            continue
        if before:
            same = before["Thickness"] == r["value_cm"]
            dx = difference(r, before)
            status = "exclude" if not r["kind"] else "value" if not same else "position" if dx else "retain"
        else:
            status = "add" if r["kind"] else "unfitted in both"
            dx = ""
        change.append(dict(id=k, old_cm=before.get("Thickness", ""), candidate_cm=r["value_cm"],
                           displacement_m=dx, outcome=status, reason=r["decision"]))
    require(not prior and Counter(e["outcome"] for e in change) == {
        "exclude": 2, "value": 1, "position": 1, "retain": 65, "add": 31, "unfitted in both": 27},
        "Review release reconciliation")
    return change


def build():
    checked = file_hashes()
    kml, symbols = records(), keyed("baba-2022/symbols", "symbol")
    vent = ll(symbols["opening"])
    rows = assemble(kml, symbols)
    files = publication_files(SLUG, vent, TITLE, rows, REPORT, FIT, source_dir=SOURCE)
    files.update({
        AUDIT/"controls.csv": as_csv(controls(kml, symbols)),
        AUDIT/"comparisons.csv": as_csv(comparisons(kml, symbols, rows)),
        AUDIT/"near-pairs.csv": as_csv(near_pairs(vent, rows)),
        AUDIT/"changes.csv": as_csv(changes(rows)),
    })
    files[AUDIT/"receipt.json"] = json_bytes({
        "scope": "Source candidate pending paired review. Released inputs retained.",
        "fixed_dependencies": len(checked),
        "review_checksum": LOCK, "prior_vent": OLD_VENT,
        "vent_displacement_m": round(GEOD.inv(*OLD_VENT, *vent)[2], 2),
        "fitted_by_source": dict(Counter(r["survey"] for r in rows if r["kind"])),
        "outputs": {str(k.relative_to(ROOT)): sha256(d).hexdigest() for k, d in sorted(files.items())},
    })
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    files = build()
    for path, blob in files.items():
        if args.verify:
            require(path.read_bytes() == blob, f"Review {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
    print("Hōei opening candidate, 98 reported measurements. Released Hōei case untouched.")


if __name__ == "__main__":
    main()
