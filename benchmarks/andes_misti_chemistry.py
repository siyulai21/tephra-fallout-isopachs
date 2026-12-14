"""Compare the C100 SW and SE beds using whole-rock chemistry.

All close matches here are hypotheses about composition. They cannot by
themselves establish the physical identity, date or continuity of a layer.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

import numpy as np

from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_c100 as cs


SRC = cs.SRC
OUT = cs.OUT/"chemistry"
SW = "MIS-VR21-021D"
SE = "33t-MST-R22-038C"
MAJOR = "SiO2 TiO2 Al2O3 Fe2O3 MnO MgO CaO Na2O K2O P2O5".split()
TRACE = "Rb Sr Y Zr Nb Ba La Ce Nd Th".split()
IMMOBILE = "Y Zr Nb La Ce Nd Th".split()
IRON = (2*55.845+3*15.999)/(2*(55.845+15.999))
LAB = {"a": "Hamilton", "b": "WSU", "c": "Legros1998"}


def study_table():
    with (SRC/"table3.csv").open(encoding="utf-8", newline="") as f:
        labels, *vectors = zip(*csv.reader(f), strict=True)
    if len(labels) != 37 or len(vectors) != 11:
        raise ValueError("Check whole-rock table dimensions")
    return [dict(zip(labels, column, strict=True)) for column in vectors]


def check_paper(path):
    """Read selected numeric cells and explicit blanks by PDF text origin.

    Table 3 is rotated. We use the xMin of the row label for row alignment
    and yMax of each printed sample ID for column alignment. No shift into
    the next field is allowed for missing or below-limit values.
    """
    b = subprocess.check_output(["pdftotext", "-f", "10", "-l", "12",
                                 "-bbox-layout", str(path), "-"])
    pages = ET.fromstring(b).findall(".//{*}page")
    records = study_table()
    expected = [r["variable"] for r in records]
    majors = list(records[0])[4:17]
    found = []
    for page, body in enumerate(pages, 10):
        words = [(float(t.get("xMin")), float(t.get("yMax")), t.text)
                 for t in body.findall(".//{*}word")]
        ids = sorted(((y, text) for x, y, text in words if 63 < x < 66.5 and text in expected),
                     reverse=True)
        if [name for y, name in ids] != expected:
            raise ValueError("Review sample IDs")
        notes = sorted(((y, text) for x, y, text in words
                        if 63 < x < 66.5 and text in LAB), reverse=True)
        if [text for _, text in notes] != [r["footnote"] for r in records]:
            raise ValueError("Review analytical laboratories")
        for x, y, text in words:
            if (page == 10 and 714 < y < 717 and 120 < x < 273):
                name = majors[round((x-121.45)/12.48)]
                if not name.startswith(text):
                    raise ValueError(f"Review oxide {text}")
            elif (710 < y < 713 and text in TRACE and 93 < x < 516
                  and (page < 12 or x < 300)):
                name = ("ICP_" if page == 12 or (page == 11 and x > 225) else "") + text
            else:
                continue
            row = [(v, z) for u, v, z in words if abs(u-x) < 1 and 50 < v < 666]
            n = 0
            for (start, sample), r in zip(ids, records, strict=True):
                cells = [z for v, z in row if abs(v-start) < 1]
                if cells != ([r[name]] if r[name] else []):
                    raise ValueError(f"Review Table 3 p.{page} {name} {sample}: {cells}")
                n += len(cells)
            if n != len(row):
                raise ValueError(f"Unassigned values in Table 3 {name}")
            found.append(name)
    if sorted(found) != sorted(list(records[0])[4:]):
        raise ValueError(f"Check row coverage: {found}")


def allowed(value):
    return bool(value) and not value.startswith(("<", ">", "b.d.")) and float(value) > 0


def rounded_interval(value):
    """Ordinary half of the last printed place. No hidden precision assumed."""
    if not allowed(value):
        raise ValueError("Need an uncensored positive value")
    half = .5*10**-len(value.partition(".")[2])
    v = float(value)
    if not v > half:
        raise ValueError("Rounding reaches zero")
    return v-half, v+half


@dataclass(frozen=True)
class Assay:
    code: str
    field: str
    clast: str
    lab: str
    rock: str
    process: str
    raw: dict
    dry: dict
    icp: dict

    def values(self, subset, method):
        src = {"primary": self.raw, "dry": self.dry, "ICP": self.icp}[method]
        amounts, exclusions = [], []
        for name in subset:
            value = src.get(name, "")
            factor = 1.
            if name == "Fe2O3" and not value and src.get("FeO"):
                value, factor = src["FeO"], IRON
            if not allowed(value):
                exclusions.append(f"{name}={value or 'blank'}")
            else:
                amounts.append(float(value)*factor)
        if exclusions:
            return None, " ".join(exclusions)
        return np.asarray(amounts), ""


def published():
    entries = []
    for r in study_table():
        code, field = r["variable"], r["field"]
        if field != code and (code != field+"c" and code != field+"f"):
            raise ValueError(f"Review split code {code}")
        icp = {k[4:]: v for k, v in r.items() if k.startswith("ICP_")}
        entries.append(Assay(code, field, r["pumice"], LAB[r["footnote"]], "pumice",
                             "fall", r, {}, icp))
    return entries


def lab(columns):
    """Convert Annex 2 into labelled rows without altering printed strings."""
    assays = []
    records = cs.sample_register(columns)
    if geo.tab(records) != (cs.OUT/"laboratory.csv").read_bytes():
        raise ValueError("Use the same C100 station receipt")
    for row, (i, j, names, values) in zip(records, columns, strict=True):
        raw = dict(zip(names[6:19], values[6:19], strict=True))
        raw.update(zip(names[31:62], values[31:62], strict=True))
        dry = dict(zip(names[19:30], values[19:30], strict=True))
        if (len(raw) != 44 or len(dry) != 11 or not set(MAJOR+TRACE) <= set(raw)
                or not set(MAJOR) <= set(dry)):
            raise ValueError(f"Changed chemistry rows in {i}.{j}")
        field = f"{row['easting']}_{row['northing']}"
        assays.append(Assay(row["code"], field, "", "INGEMMET", row["material"],
                            row["deposit"], raw, dry, {}))
    return assays


def clr(sample):
    log = np.log(np.asarray(sample))
    return log-log.mean(axis=-1, keepdims=True)


def distance(a, b):
    """RMS of centred log ratio differences. Inputs are already centred."""
    return np.mean((a-b)**2, axis=-1)**.5


def ratio_range(first, second, *, rounding):
    if len(first) != len(second) or len(first) < 2:
        raise ValueError("Need at least two common components")
    if rounding:
        lo, hi = np.array([rounded_interval(x) for x in first]).T
        u, v = np.array([rounded_interval(x) for x in second]).T
    else:
        lo = hi = np.array(first, dtype=float)
        u = v = np.array(second, dtype=float)
    if not min(lo.min(), u.min()) > 0:
        raise ValueError("Every component must be positive")
    lower = np.log(lo/v)
    upper = np.log(hi/u)
    d = float(max(0., lower.max()-upper.min()))
    tolerance = math.tanh(d/4)

    def possible(e):
        # A common multiplicative scale lambda must let the enlarged
        # interval for each first value meet lambda times the second.
        return all(x*(1-e)*b*(1-e) <= a*(1+e)*y*(1+e)
                   for x, y in zip(lo, v, strict=True)
                   for a, b in zip(hi, u, strict=True))

    if not possible(tolerance+1e-12) or (tolerance > 1e-12 and possible(tolerance-1e-12)):
        raise ValueError("Feasibility check failed")
    return tolerance, int(lower.argmax()), int(upper.argmin()), possible(.02), possible(.05)


def conflict(anchors, subset, study):
    a, b = (anchors[key].raw for key in (SW, SE))
    raw = [a[k] for k in subset], [b[k] for k in subset]
    ratios = np.log(np.array(raw[0], float)/np.array(raw[1], float))
    signed = ratios-ratios.mean()
    results = []
    for rounding in (False, True):
        tol, high, low, at2, at5 = ratio_range(*raw, rounding=rounding)
        results.append(dict(study=study, rounding=int(rounding), components=len(subset),
                            high=subset[high], low=subset[low],
                            rms=round(float(np.mean(signed**2)**.5), 8),
                            relative=round(tol, 8), feasible_2pct=int(at2), feasible_5pct=int(at5)))
    parts = [dict(study=study, component=element, ln_sw_over_se=round(float(ratio), 8),
                  centred=round(float(value), 8))
             for element, ratio, value in zip(subset, ratios, signed, strict=True)]
    return results, parts


def table_check(study, c100):
    """Arithmetic consistency without an assumption of exact displayed sums."""
    records = []
    for assay in study+c100:
        row = assay.raw
        iron = "FeO" if row.get("FeO") else "Fe2O3"
        names = [k if k != "Fe2O3" else iron for k in MAJOR]
        dry = sum(float(row[k]) for k in names)
        total = dry+float(row.get("LOI") or 0)
        sum_label = row.get("Total") or row["TOTAL"]
        raw_fields = names+(["LOI"] if row.get("LOI") else [])
        lower, upper = np.array([rounded_interval(row[key]) for key in raw_fields]).sum(axis=0)
        s0, s1 = rounded_interval(sum_label)
        result = dict(id=assay.code, iron=iron, has_loi=int(bool(row.get("LOI"))),
                      sum_minus_label=round(total-float(sum_label), 6),
                      overlaps_with_rounding=int(s0 <= upper+1e-10 and s1 >= lower-1e-10),
                      dry_minus_label="", dry_sum_minus_100="",
                      dry_max_difference="", dry_oxide="", dry_incompatible="")
        if assay.dry:
            printed_dry = float(row["Suma sin H2O"])
            delta = {k: 100*float(row[k])/dry-float(assay.dry[k]) for k in names}
            high = max(names, key=lambda k: abs(delta[k]))
            incompatible = []
            for k in names:
                lo, hi = rounded_interval(row[k])
                other = np.array([rounded_interval(row[o]) for o in names if o != k])
                p, q = rounded_interval(assay.dry[k])
                if (q < 100*lo/(lo+other[:, 1].sum())-1e-10
                        or p > 100*hi/(hi+other[:, 0].sum())+1e-10):
                    incompatible.append(k)
            result.update(
                dry_minus_label=round(dry-printed_dry, 6),
                dry_sum_minus_100=round(sum(float(assay.dry[k]) for k in names)-100, 6),
                dry_max_difference=round(abs(delta[high]), 6), dry_oxide=high,
                dry_incompatible=" ".join(incompatible))
        records.append(result)
    return records


def silica_bands(assays):
    """Inventory on dry basis, distinguishing Si bins from TAS names."""
    counts = Counter()
    for record in assays:
        s = float(record.dry["SiO2"])
        alk = sum(float(record.dry[x]) for x in ("Na2O", "K2O"))
        if 52 <= s < 57:
            band = "52_57"
            line = 5+(s-52)*(5.9-5)/5
        elif 57 <= s < 63:
            band = "57_63"
            line = 5.9+(s-57)*(7-5.9)/6
        elif 63 <= s < 69:
            band = "63_69"
            line = 7+(s-63)*(8-7)/6
        elif 69 <= s < 77:
            band = "69_77"
            line = None
        else:
            raise ValueError("Check silica bins")
        flag = "unclassified" if line is None else ("above" if alk > line else "below_or_equal")
        counts[band, flag] += 1
    return [dict(silica=band, relation=flag, n=n) for (band, flag), n in sorted(counts.items())]


@dataclass(frozen=True)
class Comparison:
    name: str
    subset: list
    h_method: str = "primary"
    c_method: str = "primary"
    component_stress: bool = False


def comparisons():
    def omit(names):
        return [v for v in MAJOR if v not in names]
    yield Comparison("major", MAJOR)
    yield Comparison("no_Fe", omit({"Fe2O3"}))
    yield Comparison("no_alkalis", omit({"Na2O", "K2O"}))
    yield Comparison("no_alkalis_Mn_P", omit({"Na2O", "K2O", "MnO", "P2O5"}))
    yield Comparison("published_dry", MAJOR, c_method="dry")
    yield Comparison("trace", TRACE)
    yield Comparison("immobile", IMMOBILE)
    yield Comparison("trace_ICP", TRACE, h_method="ICP")
    yield Comparison("immobile_ICP", IMMOBILE, h_method="ICP")
    common = [v for v in TRACE if v not in ("Sr", "Zr")]
    yield Comparison("eight", common)
    yield Comparison("eight_ICP", common, h_method="ICP")
    for base, elements in (("major", MAJOR), ("trace", TRACE)):
        for element in elements:
            yield Comparison(f"{base}_omit_{element}", [k for k in elements if k != element],
                             component_stress=True)


def prepared(assays, comparison, method):
    entries, failures = {}, []
    for assay in assays:
        raw, why = assay.values(comparison.subset, method)
        if why:
            failures.append(dict(study=comparison.name, id=assay.code,
                                 lab=assay.lab, reason=why))
        else:
            entries[assay.code] = clr(raw)
    return entries, failures


def by_field(items):
    groups = defaultdict(list)
    for item in items:
        groups[item.field].append(item)
    return groups


def reference(items, data, *, pool=False):
    """Equal field weight. The optional stress gives equal clast-column weight."""
    grouped = [[item] for item in items] if pool else by_field(items).values()
    return np.mean([np.mean([data[v.code] for v in group], axis=0) for group in grouped], axis=0)


def references(usable):
    yield "equal_field", usable, False
    yield "equal_column", usable, True
    for group in by_field(usable):
        subset = [record for record in usable if record.field != group]
        if subset:
            yield "omit_"+group, subset, False
    for kind in ("1", "2"):
        for keep in ((kind,), (kind, "Both")):
            subset = [record for record in usable if record.clast in keep]
            if subset:
                yield "type_"+"_".join(keep), subset, False
    selections = {
        "paired_fields": lambda r: r.clast != "Both",
        "both_only": lambda r: r.clast == "Both",
        "Hamilton": lambda r: r.lab == "Hamilton", "WSU": lambda r: r.lab == "WSU",
        "LOI_le3": lambda r: r.raw["LOI"] and float(r.raw["LOI"]) <= 3,
        "LOI_measured": lambda r: r.raw["LOI"],
    }
    for name, applies in selections.items():
        subset = [record for record in usable if applies(record)]
        if subset:
            yield name, subset, False


def rank(value, values):
    """Minimum rank for ties, omitting missing assays."""
    return int(1+np.count_nonzero(values < value-1e-12))


def ranked(ids, vec, target, members):
    selected = np.array([i in members for i in ids])
    d = distance(vec, target)
    return d[selected], {k: (float(v), rank(v, d[selected])) for k, v in zip(ids, d, strict=True)
                         if k in members}


def matched_analyses(c100, records):
    """Keep repeated interpreted beds together for a lithologic contrast."""
    names = {}
    groups = {
        "Cogollo": "020A 029A 034A", "Pampa_de_los_huesos": "031C 037A",
        "Las_Franjas": "021I 026P 027C", "Autopista": "011A 026R",
        "Felsico_II": "029C 033Bi 033Bs 034B 038A",
        "Estratificada_SE": "031B 031D 037B", "Conchito": "020D 035F",
        "Clasto_soportado_pobre_en_liticos": "037D 040D",
        "Liticos_oxidados_base": "033C 038B",
    }
    by_number = {v.code.split("-")[-1]: v for v in c100}
    if len(by_number) != len(c100):
        raise ValueError("C100 sample suffixes no longer unique")
    for name, suffixes in groups.items():
        for suffix in suffixes.split():
            code = by_number[suffix].code
            if code in names:
                raise ValueError("Check C100 bed groups")
            names[code] = name
    return [(v, names[v.code]) for v in records if v.code in names]


def analyse(comparison, c100, study):
    name = comparison.name
    h, missing_h = prepared(study, comparison, comparison.h_method)
    c, missing_c = prepared(c100, comparison, comparison.c_method)
    regular = [sample for sample in study if sample.code in h and sample.lab != "Legros1998"]
    original = [v for v in study if v.code in h and v.lab == "Legros1998"]
    if not regular or not {SW, SE} <= set(c):
        raise ValueError("Missing one of the three references")
    ids, vec = list(c), np.stack(list(c.values()))
    centre = reference(regular, h)
    overall = {SW: c[SW], SE: c[SE], "H23": centre}
    all_ids = set(c)
    falls = {v.code for v in c100 if v.code in c and v.rock == "pumice" and v.process == "fall"}
    rankings, controls, pairs, comparison_methods = [], [], [], []
    for label, target in overall.items():
        all_d, all_ranks = ranked(ids, vec, target, all_ids-{label})
        falls_d, fall_ranks = ranked(ids, vec, target, falls-{label})
        for code, (d, r) in all_ranks.items():
            if comparison.component_stress and code not in {SW, SE} and r > 1:
                continue
            rankings.append(dict(study=name, reference=label, candidate=code,
                                 rms=round(d, 8), rank=r, count=len(all_d),
                                 fall_rank=fall_ranks.get(code, (None, ""))[1],
                                 fall_count=len(falls_d)))
    variants = list(references(regular))
    if comparison.h_method == "primary" and name in ("trace", "immobile", "eight"):
        matched = [r for r in regular if not r.values(comparison.subset, "ICP")[1]]
        variants.append(("match_ICP", matched, False))
        for record in matched:
            one = h[record.code]
            two = clr(record.values(comparison.subset, "ICP")[0])
            comparison_methods.append(dict(study=name, id=record.code, lab=record.lab,
                                           rms=round(float(distance(one, two)), 8)))
    for case, included, pool in variants[:1] if comparison.component_stress else variants:
        v = reference(included, h, pool=pool)
        d, entries = ranked(ids, vec, v, all_ids)
        _, subset = ranked(ids, vec, v, falls)
        controls.append(dict(
            study=name, scenario=case, n=len(included), fields=len(by_field(included)),
            retained=" ".join(v.code for v in included),
            shift_rms=round(float(distance(centre, v)), 8),
            first=ids[d.argmin()], first_rms=round(float(min(d)), 8),
            sw_rms=round(entries[SW][0], 8), sw_rank=entries[SW][1],
            se_rms=round(entries[SE][0], 8), se_rank=entries[SE][1], count=len(d),
            sw_rank_fall=subset[SW][1], se_rank_fall=subset[SE][1], count_fall=len(subset)))
    if not comparison.component_stress:
        for a, b in combinations(regular+original, 2):
            group = ("Legros" if a in original or b in original else
                     "same_field" if a.field == b.field else "different_field")
            pairs.append(dict(study=name, source="H23", group=group, first=a.code, second=b.code,
                              rms=round(float(distance(h[a.code], h[b.code])), 8)))
        for v in regular+original:
            for label, target in overall.items():
                group = "Legros" if v in original else "study"
                pairs.append(dict(study=name, source="reference", group=group,
                                  first=label, second=v.code,
                                  rms=round(float(distance(target, h[v.code])), 8)))
        for (a, ga), (b, gb) in combinations(
                matched_analyses(c100, [r for r in c100 if r.code in c]), 2):
            if ga == gb:
                pairs.append(dict(study=name, source="C100", group=ga,
                                  first=a.code, second=b.code,
                                  rms=round(float(distance(c[a.code], c[b.code])), 8)))
    return {"ranking": rankings, "reference": controls, "pairwise": pairs,
            "excluded": missing_h+missing_c, "instruments": comparison_methods}


def compute(columns):
    study, c100 = published(), lab(columns)
    anchors = {sample.code: sample for sample in c100 if sample.code in (SW, SE)}
    outputs = defaultdict(list)
    outputs["mass-check"] = table_check(study, c100)
    outputs["silica"] = silica_bands(c100)
    for spec in comparisons():
        for name, rows in analyse(spec, c100, study).items():
            outputs[name].extend(rows)
        if spec.h_method == spec.c_method == "primary":
            margins, signed = conflict(anchors, spec.subset, spec.name)
            outputs["tolerance"].extend(margins)
            if not spec.component_stress:
                outputs["components"].extend(signed)
    return {name+".csv": geo.tab(rows) for name, rows in outputs.items()}


def offline_checks():
    """Check the released transforms without needing the original archive."""
    ranks = geo.read(OUT/"ranking.csv")
    missed = geo.read(OUT/"excluded.csv")
    keys = [r["code"] for r in geo.read(cs.OUT/"laboratory.csv")]
    views = defaultdict(list)
    for r in ranks:
        views[r["study"], r["reference"]].append(r)
    for cmp in comparisons():
        if cmp.component_stress:
            continue
        excluded = {r["id"] for r in missed if r["study"] == cmp.name}
        for name in ("H23", SW, SE):
            group = views[cmp.name, name]
            if {r["candidate"] for r in group} != set(keys)-excluded-{name}:
                raise ValueError(f"Check coverage of {cmp.name}/{name}")
            values = sorted(group, key=lambda r: float(r["rms"]))
            for i, r in enumerate(values):
                if int(r["count"]) != len(values) or int(r["rank"]) > i+1:
                    raise ValueError("Check sorted ranks")
    parts = geo.read(OUT/"components.csv")
    for r in geo.read(OUT/"tolerance.csv"):
        study = r["study"]
        if int(r["rounding"]) or "_omit_" in study:
            continue
        subset = [row for row in parts if row["study"] == study]
        signed = np.array([float(v["ln_sw_over_se"]) for v in subset])
        centred = signed-signed.mean()
        tol = math.tanh((signed.max()-signed.min())/4)
        if (len(centred) != int(r["components"]) or abs(tol-float(r["relative"])) > 2e-8
                or abs(np.mean(centred**2)**.5-float(r["rms"])) > 2e-8):
            raise ValueError(f"Check tolerance calculation {study}")
        if max(abs(centred-np.array([float(v["centred"]) for v in subset]))) > 2e-8:
            raise ValueError("Check centred log ratios")


def receipts():
    records = {"source/"+name: geo.digest(SRC/name)
               for name in ("PLAN.md", "SCOPE.md", "table3.csv", "publications.csv")}
    records["stations"] = geo.digest(cs.OUT/"stations.json")
    records["paper"] = next(r["sha256"] for r in geo.read(geo.SRC/"geometry-sources.csv")
                            if r["key"] == "F1")
    return records


def run(*, directory=None, write=False):
    names = ("components", "excluded", "instruments", "mass-check", "pairwise",
             "ranking", "reference", "silica", "tolerance")
    outputs = {name+".csv" for name in names}
    if write and directory is None:
        raise ValueError("Writing requires the original files")
    if directory is None:
        files = {name: (OUT/name).read_bytes() for name in outputs}
    else:
        paths = cs.filemap(directory)
        check_paper(geo.source(directory, "F1"))
        files = compute(cs.analyses(paths["saca-rock.docx"]))
        if set(files) != outputs:
            raise ValueError("Incomplete chemistry files")
    ids = receipts()
    for name in sorted(files):
        ids[name] = sha256(files[name]).hexdigest()
    files["receipts.json"] = geo.encoded(ids)
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        if write:
            (OUT/name).write_bytes(data)
        elif (OUT/name).read_bytes() != data:
            raise ValueError(f"Check {name}")
    offline_checks()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
