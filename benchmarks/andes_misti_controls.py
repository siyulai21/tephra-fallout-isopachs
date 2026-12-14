"""Critique Sacarosa / Granular correlation using the C100 control design.

The comparison to a convex mixture is intentionally generous. It allows any
weights on the available source clasts. The witnesses certify a numerical
statement conditional on the displayed analytical values, not an eruption.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from benchmarks import andes_misti_c100 as cs
from benchmarks import andes_misti_chemistry as ch
from benchmarks import andes_misti_geometry as geo


OUT = cs.OUT/"controls"
PROBES = (ch.SW, ch.SE, "33t-MST-R22-038B", "MIS-VR21-020D")
SCALE = 10**10
F = Fraction


def closure(values):
    """Exact dry-oxide proportions including total Fe as Fe2O3."""
    iron = F(2*55845+3*15999, 2*(55845+15999))
    raw = [F(values[k]) if values[k] else F(values["FeO"])*iron for k in ch.MAJOR]
    if not all(v > 0 for v in raw):
        raise ValueError("Need positive mass fractions")
    return [v/sum(raw) for v in raw]


def certificate_weights(x):
    """Represent near-simplex witnesses by integers summing to SCALE."""
    if abs(sum(x)-1) > 1e-6 or min(x) < -1e-7:
        raise ValueError("LP did not give weights in a simplex")
    q = [round(float(max(0., v))*SCALE) for v in x]
    q[q.index(max(q))] += SCALE-sum(q)
    if min(q) < 0 or sum(q) != SCALE:
        raise ValueError("Check feasible witnesses")
    return q


def bounds(ratios, weights, contrast):
    """Validate lower and upper witnesses using fractions.

    With Y_ij = source_i[j]/target[j] - 1, a feasible mixture w attains
    ||w'Y||_infinity. A contrast v of unit or smaller 1-norm lower-bounds
    the error of every mixture by min_i (Yv)_i. The direction of each
    inequality is checked independently even if the solver is approximate.
    """
    if min(weights) < 0 or sum(weights) != SCALE or sum(map(abs, contrast)) > SCALE:
        raise ValueError("Witness norm or sign failed")
    if len(weights) != len(ratios) or any(len(v) != len(contrast) for v in ratios):
        raise ValueError("Witness dimensions changed")
    achieved = [sum(a*b for a, b in zip(x, weights, strict=True))/SCALE
                for x in zip(*ratios, strict=True)]
    separates = [sum(a*b for a, b in zip(row, contrast, strict=True))/SCALE
                 for row in ratios]
    hi, lo = max(map(abs, achieved)), max(0, min(separates))
    if not F(0) <= lo <= hi or hi-lo > F(1, 10**7):
        raise ValueError("Contrast or mixture does not certify the optimum")
    return math.floor(lo*SCALE), math.ceil(hi*SCALE)


def solve(ratios):
    x = np.asarray(ratios, dtype=float)
    n, m = x.shape
    matrix = np.column_stack((np.vstack((x.T, -x.T)), -np.ones(2*m)))
    with warnings.catch_warnings():
        # SciPy forwards the HiGHS thread option and reports that fact.
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        fit = linprog(np.r_[np.zeros(n), 1.], A_ub=matrix, b_ub=np.zeros(2*m),
                      A_eq=np.r_[np.ones(n), 0.][None, :], b_eq=[1.],
                      method="highs-ds", options={"threads": 1, "dual_feasibility_tolerance": 1e-9,
                                                   "primal_feasibility_tolerance": 1e-9})
    if not fit.success:
        raise ValueError(f"LP failed: {fit.message}")
    w = certificate_weights(fit.x[:-1])
    if fit.fun <= 1e-10:
        v = [0]*m
    else:
        raw = certificate_weights(-fit.ineqlin.marginals)
        v = [raw[i]-raw[i+m] for i in range(m)]
    lo, hi = bounds(ratios, w, v)
    return lo, hi, w, v


def sources():
    return {a.code: (a.field, closure(a.raw)) for a in ch.published() if a.lab != "Legros1998"}


def target_rows(assays):
    """Publish four derived oxide profiles as exact relative dry fractions."""
    refs = sources()
    by_code = {a.code: a for a in assays}
    for code in PROBES:
        target = closure(by_code[code].raw)
        for j, oxide in enumerate(ch.MAJOR):
            x = target[j]
            low, high = sorted(t[j] for _, t in refs.values())[::len(refs)-1]
            outside = float(max(low-x, x-high, F(0))/x)
            yield dict(id=code, oxide=oxide, fraction=str(x), dry_pct=round(100*float(x), 5),
                       study_low=round(100*float(low), 5), study_high=round(100*float(high), 5),
                       min_abs_fractional_difference=round(outside, 8))


def experiments(records):
    refs = sources()
    for code in PROBES:
        t = {r["oxide"]: F(r["fraction"]) for r in records if r["id"] == code}
        if set(t) != set(ch.MAJOR) or sum(t.values()) != 1:
            raise ValueError("Broken target mass closure")
        for omit in ["none"]+sorted({f for f, _ in refs.values()}):
            ids = [k for k, (field, _) in refs.items() if field != omit]
            ratios = [[x/t[k]-1 for k, x in zip(ch.MAJOR, refs[label][1], strict=True)]
                      for label in ids]
            yield code, omit, ids, ratios


def certify(records, saved=None):
    """If witnesses exist, replay exactly without re-solving the minimax LP."""
    outputs = []
    for code, omit, ids, matrix in experiments(records):
        if saved is None:
            lo, hi, w, v = solve(matrix)
        else:
            row, = (r for r in saved if r["id"] == code and r["omit_field"] == omit)
            w = [int(row["w_"+label]) for label in ids]
            v = [int(row["v_"+oxide]) for oxide in ch.MAJOR]
            lo, hi = bounds(matrix, w, v)
        rec = dict(id=code, omit_field=omit, n=len(ids), denominator=SCALE,
                   lower=lo, upper=hi, fractional_gap=(hi-lo)/SCALE)
        weights = dict(zip(ids, w, strict=True))
        rec.update({"w_"+label: weights.get(label, "") for label in sources()})
        rec.update({"v_"+key: value for key, value in zip(ch.MAJOR, v, strict=True)})
        outputs.append(rec)
    return outputs


def panels(assays):
    """All same-sized subsets, with availability-specific and fixed memberships."""
    papers = [r for r in ch.published() if r.lab != "Legros1998"]
    fields = ch.by_field(papers)
    studies = [("major", ch.MAJOR), ("trace", ch.TRACE)]
    for category, elements in studies:
        h = np.array([a.values(elements, "primary")[0] for a in papers])
        x = np.full((len(assays), len(elements)), np.nan)
        for i, assay in enumerate(assays):
            for j, element in enumerate(elements):
                value = assay.raw[element]
                if ch.allowed(value):
                    x[i, j] = float(value)
        complete = np.isfinite(x).all(axis=1)
        groups = np.stack([np.mean(np.log(h[[r.field == f for r in papers]]), axis=0)
                           for f in fields])
        ref = {"all": groups.mean(axis=0)}
        for i, field in enumerate(fields):
            ref["only_"+field] = groups[i]
            ref["omit_"+field] = np.delete(groups, i, axis=0).mean(axis=0)
        for subset in combinations(range(len(elements)), 7):
            labels = [elements[i] for i in subset]
            active = np.isfinite(x[:, subset]).all(axis=1)
            selections = {"available": active}
            if category == "trace":
                selections["complete"] = complete
            for membership, mask in selections.items():
                ids = [a.code for a, keep in zip(assays, mask, strict=True) if keep]
                delta = np.log(x[mask][:, subset])[None, :, :]-np.stack(
                    list(ref.values()))[:, None, subset]
                values = np.mean((delta-delta.mean(axis=2, keepdims=True))**2, axis=2)**.5
                for key, d in zip(ref, values, strict=True):
                    nearest, second = np.argsort(d, kind="stable")[:2]
                    a, b = d[ids.index(ch.SW)], d[ids.index(ch.SE)]
                    yield dict(panel=category, membership=membership, reference=key,
                               elements=" ".join(labels), n=len(ids), first=ids[nearest],
                               first_rms=round(float(d[nearest]), 8), second=ids[second],
                               margin=round(float(d[second]-d[nearest]), 8),
                               sw_rank=ch.rank(a, d), se_rank=ch.rank(b, d))


def panel_summary(rows):
    keys = sorted({(r["panel"], r["membership"], r["reference"]) for r in rows})
    output = []
    for name, membership, ref in keys:
        sample = [r for r in rows
                  if (r["panel"], r["membership"], r["reference"]) == (name, membership, ref)]
        if len(sample) != 120 or len({r["elements"] for r in sample}) != 120:
            raise ValueError("Incomplete component sensitivity")
        front = Counter(r["first"] for r in sample)
        key, n = front.most_common(1)[0]
        rec = dict(panel=name, membership=membership, reference=ref, distinct=len(front),
                   most_frequent=key, times=n)
        for field in ("sw", "se"):
            ranks = [int(s[field+"_rank"]) for s in sample]
            rec[field+"_top"] = ranks.count(1)
            rec[field+"_five"] = sum(x <= 5 for x in ranks)
            rec[field+"_best"] = min(ranks)
            rec[field+"_median"] = float(np.median(ranks))
            rec[field+"_worst"] = max(ranks)
        output.append(rec)
    return output


def pair_tests(assays):
    """Recognise repeated mapped bed names while blocking the same log or grid."""
    links = {r["code"]: r["log_no"] for r in geo.read(cs.OUT/"attachments.csv") if r["code"]}
    names = {a.code: s for a, s in ch.matched_analyses(assays, assays)}
    blocks = Counter(links.values())
    if sum(blocks.values()) != len(assays):
        raise ValueError("Check the map and assay register")
    for label, elements in (("major", ch.MAJOR), ("trace", ch.TRACE), ("immobile", ch.IMMOBILE)):
        vectors, _ = ch.prepared(assays, ch.Comparison(label, elements), "primary")
        for query in assays:
            q = query.code
            if q not in names and q not in (ch.SW, ch.SE):
                continue
            qname = names.get(q, "unresolved_SW_SE")
            if q in names:
                target = [s for s, n in names.items() if n == qname and s != q]
            else:
                target = [ch.SE if q == ch.SW else ch.SW]
            available = [s.code for s in assays if links[s.code] != links[q]
                         and s.field != query.field and s.code in vectors]
            eligible = [k for k in target if k in available]
            result = dict(panel=label, query=q, bed=qname, candidates=len(available),
                          expected=" ".join(target), retained=" ".join(eligible),
                          first="", first_rms="", nearest_expected="", rank="", rms="",
                          state="")
            if q not in vectors:
                result["state"] = "query_censored"
            else:
                distances = ch.distance(np.stack([vectors[k] for k in available]), vectors[q])
                i = int(distances.argmin())
                result.update(first=available[i], first_rms=round(float(distances[i]), 8))
                if not eligible:
                    result["state"] = "no_control_remains"
                else:
                    d, code = min((distances[available.index(k)], k) for k in eligible)
                    result.update(nearest_expected=code, rms=round(float(d), 8),
                                  rank=ch.rank(d, distances), state="tested")
            yield result


def same_column(assays):
    links = {r["code"]: r["log_no"] for r in geo.read(cs.OUT/"attachments.csv") if r["code"]}
    for label, elements in (("major", ch.MAJOR), ("trace", ch.TRACE), ("immobile", ch.IMMOBILE)):
        values, _ = ch.prepared(assays, ch.Comparison(label, elements), "primary")
        for query, other in ((ch.SW, ch.SE), (ch.SE, ch.SW)):
            against = float(ch.distance(values[query], values[other]))
            for sample in assays:
                c = sample.code
                if links[c] != links[query] or c == query:
                    continue
                record = dict(panel=label, query=query, log_no=links[c], candidate=c,
                              sw_se_rms=round(against, 8), rms="", nearer="")
                if c in values:
                    d = float(ch.distance(values[query], values[c]))
                    record.update(rms=round(d, 8), nearer=int(d < against))
                yield record


def trace_check(assays):
    """Record selected ratio diagnostics and the reporting limit as printed."""
    for sample in assays:
        v = sample.raw
        name = sample.code
        item = dict(id=name, prefix=name.rsplit("-", 1)[0], rb_limit="", rb_th="",
                    upper_rb_th="", rb_per_pct_k2o="", upper_rb_per_pct_k2o="")
        x = v["Rb"]
        if ch.allowed(x):
            item.update(rb_th=round(float(x)/float(v["Th"]), 4),
                        rb_per_pct_k2o=round(float(x)/float(v["K2O"]), 4))
        elif x.startswith("<"):
            item.update(rb_limit=x, upper_rb_th=round(float(x[1:])/float(v["Th"]), 4),
                        upper_rb_per_pct_k2o=round(float(x[1:])/float(v["K2O"]), 4))
        else:
            raise ValueError("Inspect Rb qualifier")
        for first, second in (("La", "Ce"), ("Ce", "Pr"), ("Pr", "Nd"), ("Ce", "Nd"),
                              ("Nd", "Sm"), ("Th", "Nd"), ("Ba", "Th"), ("Cs", "Th")):
            if not allowed_pair(v, first, second):
                raise ValueError("Need to account for trace limit")
            item[first+"_"+second] = round(float(v[first])/float(v[second]), 6)
        yield item


def allowed_pair(v, first, second):
    return ch.allowed(v[first]) and ch.allowed(v[second])


def additional_panels(records, saved=None):
    """Exploratory controls after identifying P2O5 as the binding component.

    Expand to the two older Legros analyses, or omit P2O5. When omitting
    phosphorus, close both target and sources anew on the remaining nine.
    """
    papers = ch.published()
    all_keys = [v.code for v in papers]
    result = []
    for code in PROBES:
        target = {r["oxide"]: F(r["fraction"]) for r in records if r["id"] == code}
        for allow_old, drop in ((1, 0), (0, 1), (1, 1)):
            oxide_list = [k for k in ch.MAJOR if k != "P2O5" or not drop]
            t_sum = sum(target[q] for q in oxide_list)
            ratios, ids = [], []
            for item in papers:
                if item.lab == "Legros1998" and not allow_old:
                    continue
                ids.append(item.code)
                source = dict(zip(ch.MAJOR, closure(item.raw), strict=True))
                s_sum = sum(source[q] for q in oxide_list)
                ratios.append([source[q]*t_sum/(target[q]*s_sum)-1 for q in oxide_list])
            if saved is None:
                lo, hi, w, v = solve(ratios)
            else:
                row, = (r for r in saved if r["id"] == code and int(r["include_older"]) == allow_old
                        and int(r["drop_P"]) == drop)
                w = [int(row["w_"+label]) for label in ids]
                v = [int(row["v_"+oxide]) for oxide in oxide_list]
                lo, hi = bounds(ratios, w, v)
            rec = dict(id=code, include_older=allow_old, drop_P=drop, n=len(ids),
                       denominator=SCALE, lower=lo, upper=hi, fractional_gap=(hi-lo)/SCALE)
            weights = dict(zip(ids, w, strict=True))
            separation = dict(zip(oxide_list, v, strict=True))
            rec.update({"w_"+label: weights.get(label, "") for label in all_keys})
            rec.update({"v_"+key: separation.get(key, "") for key in ch.MAJOR})
            result.append(rec)
    return result


def paper_controls(directory):
    files = cs.filemap(directory)
    assays = ch.lab(cs.analyses(files["saca-rock.docx"]))
    return {"targets": list(target_rows(assays)), "subsets": list(panels(assays)),
            "named": list(pair_tests(assays)), "local": list(same_column(assays)),
            "traces": list(trace_check(assays))}


def run(*, directory=None, write=False, solve_again=False):
    if directory is None and write:
        raise ValueError("Regeneration requires the original data")
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
    names = ("targets", "subsets", "named", "local", "traces")
    def read(key):
        return geo.read(OUT/(key+".csv"))
    source = (paper_controls(directory) if directory else {key: read(key) for key in names})
    for name, check in (("mixture", certify), ("posthoc", additional_panels)):
        # Witnesses may not be unique. Verify exactly, or recompute from scratch.
        source[name] = check(source["targets"], saved=None if write else read(name))
        if solve_again:
            fresh = check(source["targets"])
            for one, two in zip(fresh, source[name], strict=True):
                if max(one["lower"], two["lower"]) > min(one["upper"], two["upper"]):
                    raise ValueError("Inconsistent optimum")
    source["subset-summary"] = panel_summary(source["subsets"])
    files = {key+".csv": geo.tab(rows) for key, rows in source.items()}
    receipts = {"design": geo.digest(cs.SRC/"CONTROLS.md"),
                "primary": geo.digest(ch.OUT/"receipts.json")}
    for key in sorted(files):
        receipts[key] = sha256(files[key]).hexdigest()
    files["receipt.json"] = geo.encoded(receipts)
    for name, data in files.items():
        if write:
            (OUT/name).write_bytes(data)
        elif (OUT/name).read_bytes() != data:
            raise ValueError(f"Review {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--solve-again", action="store_true")
    run(**vars(parser.parse_args()))
