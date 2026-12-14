"""Fix the source pairs and training exclusions before predicting components from reported totals."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

from benchmarks.european_airfall import ROOT, csv_bytes, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD


HOME = ROOT/"comparisons/wrapped-angular-covariance/reverse-fractions"
AUDITS = ROOT/"data/audits"
FUJI = "fuji-hoei-revision"
POLLENA = "vesuvius-pollena-472"
PINS = {
    "vesuvius-pollena-472/workbook-rows.csv": "b3ac3172aada2019d3871263da854a04691fef018781afaf87778d5361f1d4be",
    "vesuvius-pollena-472/localities.csv": "a7d394b82ff301501e431b150ae7cb1d32eb2901d5351c95dddeb523d98ec7dc",
    "vesuvius-pollena-472/provenance.json": "d8a5bab1cc411f17b68f0c4c375cc35a8946b7847908e467ebe47480095f5416",
    "fuji-1707/layer-table.csv": "ec15fad6402f43876c76f60f44ab7e475320fd6f51987697045429f0a18c480c",
    "fuji-hoei-revision/opening-candidate/localities.csv": "9b1c75ea341caed8fb83a06a3f30ad6c8e8dbc2670b9f1df212d9c010bc523ad",
    "fuji-hoei-revision/opening-study/alternatives.json": "c8ae5cbe3e8375850960d74614c49fa1aa71e7b43b5a8707fc747c0df80aef0a",
    "fuji-hoei-revision/miyaji-review/marks.csv": "ba0b854b0648918afb04980e70945df51f78a07a34c83e06cd427a8aac9368a5",
    "fuji-hoei-revision/magill-review/phase-marks.csv": "9955f40fe823ba4b82bf06c5b2ffb5297d113a83b5a5792b6f718baa15611d73",
    "fuji-hoei-revision/nihon-review/units.csv": "e57705d981c7ec8c00406e0ae63a8c155493bc9861794eca67b6c96aeb62a573",
    "fuji-hoei-revision/gsj-review/observations.csv": "50790a95504a1c9c100c3a7c01a9abb05716930a03f310ac5135cca1f7ba1130",
    "fuji-hoei-revision/gsj-review/sites.csv": "3830052ec65bedd60ee68a5aa9d74e4244b54b28d105d42302a06c0d53f4ee65",
    "fuji-hoei-revision/gsj-review/kamitakatsuka-check.csv": "dfaf32d610c61cac60bcc88ca18d73d56c5f6626885ee3ee4477d28f82d22737",
}
PANELS = ("pollena", "opening", "whole")
RANGES = {"Italy":(100,350), "Japan":(350,500)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def subset(rows, key):
    result = {r[key]: r for r in rows}
    check(len(result) == len(rows), f"Non-unique {key}")
    return result


def fuji(name):
    return read_csv(AUDITS/FUJI/(name+".csv"))


def fmt(x):
    return format(Decimal(x).normalize(), "f")


def pair(panel, site, role, first, *, second=None, whole=None, source, alternative="", note=""):
    """Store both arms for the scorer. Training code never reads a held arm."""
    check((second is None) != (whole is None), "Require a second component or a whole")
    x = Decimal(first)
    z = Decimal(second) if second is not None else Decimal(whole)-x
    check(0 < min(x,z), f"Invalid positive partition at {site}")
    return dict(panel=panel, site=site, role=role, first_cm=fmt(x), second_cm=fmt(z),
                total_cm=fmt(x+z), supplied="two components" if whole is None else "first and whole",
                source=source, alternative=alternative, note=note)


def pollena(rows):
    source = subset(read_csv(AUDITS/POLLENA/"workbook-rows.csv"),"workbook_row")
    for r in rows:
        original = source[r["workbook_row"]]
        check(all(original[a] == r[b] for a,b in (
            ("ID","source_id"),("472_PRIM","main_m"),("472_ASH","ash_m"),
            ("EROSION_472","erosion_472"),("X","utm33n_e_m"),("Y","utm33n_n_m"))),
            "Mismatched Pollena workbook row")
        values = [Decimal(r[k] or 0)*100 for k in ("main_m","ash_m")]
        check(all(abs(x-round(x)) < Decimal("1e-12") for x in values), "Subcentimetre reading")
        main, ash = (round(x) for x in values)
        if not r["kind"] or min(main,ash) <= 0:
            continue
        check(Decimal(r["value_cm"]) == main+ash, f"Check sum at {r['id']}")
        flag = r["erosion_472"]
        if r["kind"] == "measurement":
            check(flag == "N" or (r["source_id"],flag) == ("101","N/A"), "Unknown erosion code")
            role = "primary"
        else:
            check(r["kind"] == "lower_limit" and flag == "Y", "Review preserved depths")
            role = "erosion"
        yield pair("pollena",r["id"],role,main,second=ash,
                   source=f"Di Vito et al. (2024) workbook E{r['workbook_row']} and F{r['workbook_row']}",
                   note="Erosion assessment "+flag+" in column M.")


def kml(rows):
    table = {(int(r["loc_id"]),r["unit"]):r for r in fuji("nihon-review/units")}
    abscissa = {int(r["loc_id"]):r for r in fuji("magill-review/phase-marks") if r["phase"] == "B"}
    check(len(abscissa) == 35, "Reread Magill B")
    for r in read_csv(AUDITS/"fuji-1707/layer-table.csv"):
        n = int(r["loc_id"])
        station = f"HO-A-{n:03d}"
        item = rows[station]
        a = item["value_cm"]
        b = r["B"].removesuffix("kg/m^2")
        if not a or not b or Decimal(b) <= 0:
            continue
        check(n == 46 or (abscissa[n]["comparison"] == "Matches cm" and
                          abscissa[n]["point_label"] == r["B"]), "B plotting convention")
        source = f"Miyaji et al. (2011) KML location {n}, A and B in cm"
        note = ""
        if n == 46:
            note = "B lacks the corresponding Magill axis reading."
        if n in (6,28):
            check(all(Decimal(table[(n,k)]["table_cm"]) == Decimal(v)
                      for k,v in (("A",a),("B",b))), "Measured section mismatch")
            source = f"Nihon University Table 2, {table[(n,'A')]['station']}, A and B"
            yield pair("whole",station,"table",a,whole=table[(n,"HS")]["table_cm"],
                       source=source.removesuffix(", A and B")+", A and summed local column",
                       note="Local total includes A by construction.")
        yield pair("opening",station,"primary",a,second=b,source=source,
                   alternative="A 4 from KML" if n == 28 else "",note=note)


def maps(rows):
    checks = subset(fuji("miyaji-review/marks"),"mark")
    for r in rows.values():
        if r["survey"] != "Miyaji 1984 4B" or not r["paired"]:
            continue
        key, linked = r["id"][5:], r["paired"][5:]
        m = checks[key]
        total = rows[r["paired"]]
        check(m["total_mark"] == linked and total["paired"] == r["id"] and
              m["preserved_cm"] == r["whole_cm"] == total["whole_cm"] and
              m["basal_cm"] == r["source_value_cm"], f"Paired marks {key} and {linked}")
        if key == "B060":
            check(r["whole_cm"] == ">450" and r["outcome"] == "reassigned", "Review MK-4")
            continue
        role = "conflict" if r["outcome"] == "conflict" else "primary"
        check(r["outcome"] in ("repeat","cluster","add","conflict"), "Review local mark")
        alternative = {"B026":"whole 265 in 1988", "B054":"A 2 in first pass",
                       "B075":"A 2 if broken numeral"}.get(key,"")
        yield pair("whole",r["id"],role,r["source_value_cm"],whole=r["whole_cm"],
                   source=f"Miyaji (1984) Fig. 4, {key} and {linked}", alternative=alternative,
                   note=f"Printed Ho-Ia, candidate outcome {r['outcome']}. Residual by subtraction.")


def trenches(rows):
    observations = defaultdict(list)
    for r in fuji("gsj-review/observations"):
        if r["book"] == "732_3":
            observations[r["site_id"]].append(r)
    direct = {r["site_id"]:r for r in fuji("gsj-review/sites") if r["category"] == "separate"}
    check(len(direct) == 6, "Recheck GSJ separated beds")
    arithmetic = {v["cell"]:int(v["value"]) for v in fuji("gsj-review/kamitakatsuka-check")
                  if v["book"] == "732_3"}
    check(arithmetic["A7"]-arithmetic["A6"] == 25 and arithmetic["B7"] == 15 and
          arithmetic["A8"] == 190 and arithmetic["D5"] == 180, "Kamitakatsuka conflict")
    for k,v in direct.items():
        station = "GS732-"+k
        cells = sorted(observations[k], key=lambda r:int(r["row"]))
        above, bottom = cells[-2:]
        a = bottom["bed_cm"]
        check(a == v["trial_cm"] == rows[station]["source_value_cm"] and
              "白色" in bottom["facies"] and sum(Decimal(z["bed_cm"]) for z in cells) ==
              Decimal(v["surviving_hoei_cm"]), f"GSJ {station} check bed order")
        note = "A contribution identified as basal white pumice."
        role = "valley" if k == "011130-1" else "log"
        if role == "valley":
            note = "Tarōbō valley. Ambiguous identity with TRB02, impact-fractured bombs."
        if k in ("031029-2","031029-3","031030-4","011130-1"):
            check("暗色安山岩軽石" in above["facies"] or "黒色軽石" in above["facies"], "Check dark bed")
            yield pair("opening",station,role,a,second=above["bed_cm"],note=note,
                       source=f"OFR 732 book 3 {k}, B{bottom['row']} and B{above['row']}",
                       alternative="second 25 from A7 minus A6" if k == "031029-2" else "")
        yield pair("whole",station,role,a,whole=v["surviving_hoei_cm"],note=note,
                   source=f"OFR 732 book 3 {k}, B{bottom['row']} and whole section",
                   alternative="whole 190 from A8" if k == "031029-2" else "")


def coordinates(r):
    return float(r["longitude"]), float(r["latitude"])


def independent(r):
    """Use the original graticule alone for predictor geometry on both 1984 panels."""
    if r.get("survey") in ("Miyaji 1984 4A","Miyaji 1984 4B"):
        return float(r["original_lon"]),float(r["original_lat"])
    return coordinates(r)


def vertices(italy, japan):
    # Include the unsplit, unlisted and withdrawn rows that can connect aliases.
    eligible = ("Miyaji 2011", "Miyaji 1984 4A", "Miyaji 1984 4B", "GSJ OFR 732")
    sites = {"Italy":{r["id"]:r for r in italy if r["kind"]},
             "Japan":{k:r for k,r in japan.items() if r["survey"] in eligible}}
    check(len(sites["Italy"]) == 123 and len(sites["Japan"]) == 277, "Exposure frame changed")
    return sites


def separation(a, b):
    if "utm33n_e_m" in a:
        return math.hypot(*(float(a[k])-float(b[k]) for k in ("utm33n_e_m","utm33n_n_m")))
    return GEOD.inv(*coordinates(a), *coordinates(b))[2]


def joins(sites):
    """Location and identity links. A guard against possible reuse does not assert coidentity."""
    reasons = defaultdict(set)

    def join(first, second, basis):
        check(first != second and first in sites and second in sites, "Missing linked exposure")
        reasons[tuple(sorted((first,second)))].add(basis)

    for k,r in sites.items():
        if r["paired"]:
            join(k,r["paired"],"Fig. 4 panels")
        if r["outcome"] in ("repeat","cluster","conflict","reassigned") and r["compare"] in sites:
            join(k,r["compare"],"candidate alias")
    for x,y in (("010",11),("025",1),("032",38),("103",85),("074",48)):
        join("MY84-B"+x, f"HO-A-{y:03d}", "alternative identity")
    join("GS732-031101-1","HO-A-006","named Dainichido")
    for x in (60,65,67):
        for y in (40,60,61,62):
            join(f"MY84-B{x:03d}",f"HO-A-{y:03d}","Makuiwa uncertainty")
    return reasons


def graph(region, sites):
    primary, buffered = RANGES[region]
    aliases = joins(sites) if region == "Japan" else {}
    edges = []
    for a,b in combinations(sorted(sites),2):
        length = separation(sites[a],sites[b])
        raw = (length if region == "Italy" else
               GEOD.inv(*independent(sites[a]), *independent(sites[b]))[2])
        identity = sorted(aliases.get((a,b),()))
        if min(length,raw) <= buffered or identity:
            edges.append(dict(region=region, first=a, second=b, metres=f"{length:.3f}",
                              original_metres=f"{raw:.3f}", primary=min(length,raw) <= primary or bool(identity),
                              basis=" + ".join(identity) if identity else "proximity"))
    return edges


def components(sites, edges, wide):
    neighbors = {k:set() for k in sites}
    for edge in edges:
        if edge["primary"] or wide:
            a,b = edge["first"],edge["second"]
            neighbors[a].add(b)
            neighbors[b].add(a)
    labels = {}
    for anchor in sorted(neighbors):
        if anchor in labels:
            continue
        todo = {anchor}
        while todo:
            k = todo.pop()
            labels[k] = anchor
            todo.update(neighbors[k]-labels.keys())
    return labels


def exposure_data(italy, japan):
    fixed = json.loads((AUDITS/POLLENA/"provenance.json").read_bytes())
    trials = json.loads((AUDITS/FUJI/"opening-study/alternatives.json").read_bytes())
    vents = {"Italy":fixed["vent_lonlat"], "Japan":trials["core"]["vent_lonlat"]}
    sites = vertices(italy,japan)
    exposure, links = [], []
    for region, nodes in sites.items():
        edges = graph(region,nodes)
        core, wide = (components(nodes,edges,w) for w in (False,True))
        links.extend(edges)
        for k,r in nodes.items():
            lon,lat = independent(r)
            radius = GEOD.inv(*vents[region],lon,lat)[2]
            if region == "Italy":
                source, status = "Di Vito et al. (2024)", r["kind"]
            else:
                source, status = r["survey"], r["outcome"]
            exposure.append(dict(region=region,site=k,survey=source,locality=r["site"],decision=status,
                                 longitude=lon,latitude=lat,origin_km=f"{radius*.001:.6f}",
                                 primary=core[k],wide=wide[k]))
    return subset(exposure,"site"),links,vents


def sources():
    for name, digest in PINS.items():
        check(sha256((AUDITS/name).read_bytes()).hexdigest() == digest, "Changed source "+name)
    italy = read_csv(AUDITS/POLLENA/"localities.csv")
    japan = subset(fuji("opening-candidate/localities"),"id")
    pairs = [*pollena(italy),*kml(japan),*maps(japan),*trenches(japan)]
    check(len({(p["panel"],p["site"]) for p in pairs}) == len(pairs), "Repeated pair")
    exposures,edges,vents = exposure_data(italy,japan)
    return pairs,exposures,edges,vents



def edited(panel, source):
    rows = {r["site"]:r.copy() for r in source if r["panel"] == panel}
    for k, row in rows.items():
        if not row["alternative"]:
            continue
        a,b,c = (Decimal(row[t]) for t in ("first_cm","second_cm","total_cm"))
        if panel == "opening" and k == "HO-A-028":
            a = Decimal(4)
            c = a+b
        elif panel == "whole" and k in ("MY84-B054","MY84-B075"):
            a = Decimal(2)
            b = c-a
        elif panel == "whole" and k == "MY84-B026":
            c = Decimal(265)
            b = c-a
        elif k == "GS732-031029-2":
            b += 10
            c += 10
        else:
            raise ValueError("Alternative needs a declared interpretation")
        check(a+b == c and 0 < min(a,b), "Invalid partition in alternate reading")
        row.update(first_cm=fmt(a), second_cm=fmt(b), total_cm=fmt(c))
    return rows


def folds(pairs, exposure):
    sensitive = {"pollena":{"DV472-101"}, "opening":{"HO-A-028","HO-A-046"},
                 "whole":{f"MY84-B{k:03d}" for k in (9,26,28,54,71,75)}}
    jobs = []
    for p in PANELS:
        targets = {r["site"]:r for r in pairs if r["panel"] == p}
        training = {s for s,r in targets.items() if r["role"] == "primary"}
        check(sensitive[p] <= training, "Verify sensitivity choices")
        for design in ("registered","wider","strict","alternative"):
            if p == "pollena" and design == "alternative":
                continue
            quantities = edited(p,pairs) if design == "alternative" else targets
            members = training-sensitive[p] if design == "strict" else training
            field = "wide" if design == "wider" else "primary"
            groups = {k:e[field] for k,e in exposure.items()}
            for site in sorted(targets):
                if site not in members and site in training:
                    continue
                if design == "strict" and site not in members:
                    continue
                block = groups[site]
                exclude = {s for s in members if groups[s] == block}
                active = sorted(members-exclude)
                weights = Counter(groups[s] for s in active)
                n = len(weights)
                check(n >= 4 and site not in active, "Insufficient or contaminated training set")
                signature = [(s,weights[groups[s]],exposure[s]["origin_km"],quantities[s]["first_cm"],
                              quantities[s]["second_cm"]) for s in active]
                jobs.append(dict(design=design, panel=p, role=targets[site]["role"], held=site,
                                 group=block, members=" ".join(active), n=len(active), groups=n,
                                 tied_exclusions=" ".join(sorted(exclude-{site})),
                                 excluded_from_panel=" ".join(sorted(set(targets)-set(active))),
                                 protected_locations=" ".join(sorted(k for k,v in groups.items() if v == block)),
                                 weighted_training_sha256=sha256(json_bytes(signature)).hexdigest()))
    return jobs


def source_frame():
    pairs,exposures,edges,vents = sources()
    check(Counter((r["panel"],r["role"]) for r in pairs) == {
        ("pollena","primary"):37, ("pollena","erosion"):17,
        ("opening","primary"):34, ("opening","log"):3, ("opening","valley"):1,
        ("whole","primary"):30, ("whole","conflict"):3, ("whole","log"):5,
        ("whole","table"):2, ("whole","valley"):1}, "Paired survey inventory")
    jobs = folds(pairs,exposures)
    supplements = []
    for p in PANELS:
        supplements.extend(r for r in edited(p,pairs).values() if r["alternative"])
    return dict(pairs=pairs, alternate=supplements, locations=list(exposures.values()),
                links=edges, targets=jobs),vents


def build():
    frames,vents = source_frame()
    outputs = {f"{name}.csv":csv_bytes(list(rows[0]),rows) for name,rows in frames.items()}
    summary = []
    for d in ("registered","wider","strict","alternative"):
        for p in PANELS:
            selected = [r for r in frames["targets"] if r["panel"] == p and r["design"] == d]
            if not selected:
                continue
            cases = [r for r in selected if r["role"] == "primary"]
            summary.append(dict(design=d, panel=p, main=len(cases), main_groups=len({r["group"] for r in cases}),
                                challenges=len(selected)-len(cases), least_training_groups=min(r["groups"] for r in selected),
                                training_arrays=len({r["weighted_training_sha256"] for r in selected})))
    outputs["summary.csv"] = csv_bytes(list(summary[0]),summary)
    distinct = {p:len({r["weighted_training_sha256"] for r in frames["targets"] if r["panel"]==p})
                for p in PANELS}
    receipt = dict(source_root="data/audits", sha256=PINS, origins=vents, grouping_metres=RANGES,
                   unique_weighted_training_arrays=distinct,
                   rows={k:len(v) for k,v in frames.items()},
                   outputs={f:sha256(body).hexdigest() for f,body in outputs.items()})
    outputs["receipt.json"] = json_bytes(receipt)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HOME/"design")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    products = build()
    if not args.verify:
        args.out.mkdir(parents=True,exist_ok=True)
    for name,body in products.items():
        if args.verify:
            check((args.out/name).read_bytes() == body, "Different "+name)
        else:
            (args.out/name).write_bytes(body)
    print(products["summary.csv"].decode("utf-8-sig").rstrip())


if __name__ == "__main__":
    main()
