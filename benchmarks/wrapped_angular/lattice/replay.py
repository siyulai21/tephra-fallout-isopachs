"""Replay the archived saturation footprint comparison. No model is imported."""
from pathlib import Path
import argparse
import contextlib
import csv
import gzip
import io
import json
import math
import os
import sys
import tempfile

if not __debug__:
    raise RuntimeError("Assertions must remain enabled")
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import guard
import inputs
import packet as p
import overlap as scoring
import summaries

CELLS=("shape","layout","comparator","level_cm","scheme")
COMP=("capped","inspected")
COLUMNS=("fp_term","fn_term","change")

@contextlib.contextmanager
def csvfile(path,columns):
    with contextlib.ExitStack() as stack:
        stream=stack.enter_context(path.open("xb"))
        if path.suffix==".gz":
            stream=stack.enter_context(gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0))
        handle=stack.enter_context(io.TextIOWrapper(stream,encoding="utf-8",newline=""))
        writer=csv.DictWriter(handle,fieldnames=columns,lineterminator="\n")
        writer.writeheader()
        def output(row):
            assert row.keys()==set(columns)
            assert all(math.isfinite(x) for x in row.values() if isinstance(x,(float,np.floating)))
            writer.writerow(row)
        yield output


def table(folder,name,rows,default=None):
    columns=list(rows[0]) if rows else default
    assert columns
    with csvfile(folder/name,columns) as add:
        for r in rows:
            add(r)


def cell_label(j):
    return dict(radius_bin=scoring.RINGS[j//4],quadrant=scoring.SECTORS[j%4])


def cell_means(records):
    aggregated=[]
    for key in sorted(records):
        shape,layout,other,level,scheme=key
        n=2 if scheme=="sobol2048" else 8
        sample=np.stack(records[key])
        assert sample.shape==(n,24,2)
        for j in range(24):
            fp=math.fsum(sample[:,j,0])/n
            fn=math.fsum(sample[:,j,1])/n
            aggregated.append(dict(zip(CELLS,key),**cell_label(j),fp_term=fp,fn_term=fn,change=fp+fn))
    macro=[]
    for scheme in summaries.SCHEMES:
        for second in COMP:
            for level in scoring.LEVELS:
                selected=[r for r in aggregated if r["scheme"]==scheme and r["level_cm"]==level
                          and r["comparator"]==second]
                assert len(selected)==12*24
                identity=dict(scheme=scheme,comparator=second,level_cm=level)
                def add(kind,tag,items):
                    assert len(items)==12
                    macro.append(dict(identity,partition=kind,category=tag,**scoring.average(items,COLUMNS)))
                for j in range(24):
                    x=cell_label(j)
                    add("joint",x["radius_bin"]+" / "+x["quadrant"],
                        [r for r in selected if r["radius_bin"]==x["radius_bin"] and r["quadrant"]==x["quadrant"]])
                for key,tags in [("radius_bin",scoring.RINGS),("quadrant",scoring.SECTORS)]:
                    for tag in tags:
                        rows=[r for r in selected if r[key]==tag]
                        assert len(rows)==12*(4 if key=="radius_bin" else 6)
                        macro.append(dict(identity,partition=key,category=tag,
                                          **{k:math.fsum(r[k] for r in rows)/12 for k in COLUMNS}))
    return aggregated,macro


def measured(log_truth, label, idx, level, w, cell, margin):
    """Per-grid reduction from masks. The verified margins make both envelopes equal."""
    real = log_truth >= math.log(level)
    pred = label > idx
    areas = np.vstack([np.bincount(cell[subset], weights=w[subset], minlength=24)
                       for subset in (real & pred, ~real & pred, real & ~pred)]).T
    hit, fp, fn = map(math.fsum, areas.T)
    union = math.fsum(w[real | pred])
    p.check(union > 0)
    intersection = math.fsum(w[real & pred])
    truth, estimated = math.fsum(w[real]), math.fsum(w[pred])
    scoring.close(hit+fp, estimated)
    scoring.close(hit+fn, truth)
    scoring.close(hit, intersection)
    scoring.close(math.fsum(areas.flat), union)
    x = intersection / union
    error = float(np.min(abs(log_truth-math.log(level))))
    p.check(error > 2*p.EPS and margin > 2*p.EPS)
    return dict(truth_km2=truth, predicted_km2=estimated, intersection_km2=intersection,
                union_km2=union, false_positive_km2=fp, false_negative_km2=fn, iou=x,
                lower=x, upper=x, truth_near=0, cdf_near=0, truth_margin=error, cdf_margin=margin), areas


def reduce(folder, meta, records, data, seal, reference, study):
    """Use the frozen hierarchy and separate union denominators."""
    folder.mkdir(mode=0o700)
    unit_rows=[]
    contrast_rows=[]
    diagnostic=[]
    boundary=[]
    by_cell={}
    summaries_by_unit=[]
    common=["shape","layout","level_cm","scheme","shift","pair","grid_seed"]
    extra=["radius_bin","quadrant"]
    names_a=common+extra+["treatment","intersection_km2","false_positive_km2","false_negative_km2"]
    names_b=common+extra+["comparator","fp_term","fn_term","change"]
    with csvfile(folder/"cells.csv.gz",names_a) as cells, csvfile(folder/"cell_deltas.csv.gz",names_b) as changes:
        for bi, block in enumerate(p.BLOCKS):
            shape, text = block.split("-")
            layout = int(text)
            for label in p.ARMS:
                name = f"{block}-{label}"
                record = records[name]
                checks = record["diagnostics"]
                summaries_by_unit.append(dict(
                    name=name, receipt_sha256=p.hash_blob(p.encode(record)),
                    archive_sha256=record["archive_sha256"],
                    source_survey_sha256=record["identity"]["previous"]["survey_sha256"],
                    source_archive_sha256=record["identity"]["previous"]["npz_sha256"],
                    effective_mode=checks["mode"], max_bridge_log=checks["bridge_log_max"],
                    weight_sum=checks["weight_sum"], retained=checks["retained"], **record["resources"]))
            for gi, grid, sl in p.grids(meta):
                geometry = summaries.grid_name(grid)
                log_truth = data["truth.f64"][bi, sl]
                sector = data["cell.u8"][bi, sl]
                w = data["nodes.f64"][sl, 4]
                for level_idx, level in enumerate(p.LEVELS):
                    identity = dict(shape=shape, layout=layout, level_cm=level, scheme=geometry,
                                    shift=grid["shift"], pair=grid["pair"], grid_seed=grid["seed"])
                    outcome = {}
                    for ai, label in enumerate(p.ARMS):
                        pred = data["bands.u8"][bi, ai, sl]
                        j, native, erfc, median, at_median = data["controls.f64"][bi, ai, gi, level_idx]
                        outcome[label] = measured(log_truth, pred, level_idx, level, w, sector,
                                                  float(abs(native-.5)))
                        row, arr = outcome[label]
                        unit_rows.append(dict(identity, treatment=label, **row))
                        if gi < 2:
                            old = reference[shape, layout, "event" if label=="censored" else label]
                            scoring.close(row["iou"], float(old[f"iou_{level:g}_{grid['seed']}"]))
                        diagnostic.append(dict(identity, treatment=label, closest_index=int(j),
                            native_cdf=float(native), erfc_cdf=float(erfc), median_log=float(median),
                            erfc_gap=float(abs(native-erfc)), median_cdf_gap=float(abs(at_median-.5)),
                            direct_agrees=int((native<=.5)==(median>=math.log(level)))))
                        for j,(hit,fp,fn) in enumerate(arr):
                            cells(dict(identity,**cell_label(j),treatment=label,intersection_km2=hit,
                                       false_positive_km2=fp,false_negative_km2=fn))
                    for other in COMP:
                        value,error=scoring.delta(outcome["censored"],outcome[other])
                        contrast_rows.append(dict(identity,comparator=other,**value))
                        key=shape,layout,other,level,geometry
                        by_cell.setdefault(key,[]).append(error)
                        for j,(fp,fn) in enumerate(error):
                            changes(dict(identity,**cell_label(j),comparator=other,fp_term=fp,
                                         fn_term=fn,change=fp+fn))
    assert len(unit_rows)==36*18*4 and len(contrast_rows)==24*18*4
    unit_pair,unit_avg,unit_macro=summaries.gather(unit_rows,summaries.IOU)
    delta_pair,delta_avg,delta_macro=summaries.gather(contrast_rows,summaries.CHANGE)
    assessment=summaries.primary(delta_macro)
    individual=summaries.stability(contrast_rows,delta_pair,delta_avg)
    means,macro=cell_means(by_cell)
    for r in delta_macro:
        if r["stage"]=="mean" and r["shape"]==r["layout"]=="all":
            for axis in ("joint","quadrant","radius_bin"):
                related=[row for row in macro if row["partition"]==axis and
                         all(row[k]==r[k] for k in ["scheme","level_cm","comparator"])]
                for term in COLUMNS:
                    scoring.close(r[term],math.fsum(item[term] for item in related))
    for name,values in [("shifts",unit_rows),("shift_changes",contrast_rows),("pairs",unit_pair),
                        ("pair_changes",delta_pair),("means",unit_avg),("mean_changes",delta_avg),
                        ("cohorts",unit_macro),("cohort_changes",delta_macro),
                        ("persistence",assessment),("sensitivity",individual),
                        ("cell_means",means),("cell_cohorts",macro),("cdf_controls",diagnostic)]:
        table(folder,name+".csv.gz" if len(values)>1500 else name+".csv",values)
    table(folder,"boundary.csv",boundary,common+["treatment","index","cdf","log_true","area_km2"])
    assert len(summaries_by_unit) == 36
    table(folder, "timing.csv", summaries_by_unit)
    # The manifest refers to the original computation. Preserve the original provenance,
    # including the independent reference-score receipt, separately from this reader.
    receipt = json.loads((study/"tables/manifest.json").read_bytes())
    p.check(receipt["precalculation_receipt"] == p.INVENTORY)
    p.check(receipt["plan"] == p.PLAN and receipt["preflight_sha256"] == p.PREFLIGHT)
    p.check(all(seal["scoring"][f] == digest for f, digest in receipt["scores"].items()))
    (folder/"manifest.json").write_bytes(p.encode(receipt))
    out = "".join(f"{p.file_hash(path)}  {path.name}\n" for path in sorted(folder.iterdir()))
    (folder/"SHA256SUMS").write_text(out)


def compare(directory, reference, expected):
    archived = inputs.listfiles(reference, expected)
    check = {f.name for f in directory.iterdir()} - {"SHA256SUMS"}
    p.check(check == set(archived), "Wrong set of output files")
    different_headers = 0
    for name, digest in archived.items():
        actual = directory / name
        if p.file_hash(actual) == digest:
            continue
        if name.endswith(".gz") and gzip.decompress(actual.read_bytes()) == gzip.decompress(
                (reference / name).read_bytes()):
            different_headers += 1
            continue
        raise ValueError(f"Replay mismatch at {name}")
    return different_headers


def verify(study, calibration, output):
    inputs.listfiles(study/"tables", p.SCORES)
    inputs.listfiles(study/"guard", inputs.GUARD)
    scoring.manufactured()
    summaries.manufacturing()
    meta, records, data, seal, old, distance = inputs.verified(study, calibration)
    output.mkdir(mode=0o700)
    reduce(output/"tables", meta, records, data, seal, old, study)
    headers = compare(output/"tables", study/"tables", p.SCORES)
    guard.verify(output, meta, data)
    headers += compare(output/"guard", study/"guard", inputs.GUARD)
    print("Verified 36 units, 2592 unit scores, 1728 changes and 4800 signs under three cutoff rules.")
    print("Maximum independent log-thickness discrepancy", distance)
    print("Matching decompressed files with different compression", headers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = inputs.CODE.parents[2]/"comparisons/wrapped-angular-covariance/calibration"
    parser.add_argument("--calibration", type=Path, default=folder,
                        help="Root of the earlier public instrument and synthetic studies")
    parser.add_argument("--study", type=Path, help="Explicit folder containing ordinal.zip")
    parser.add_argument("--write-new", type=Path, help="New directory to retain the replay")
    args = parser.parse_args()
    study = args.study or args.calibration/"instrument/lattice"
    if args.write_new:
        verify(study, args.calibration, args.write_new)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            verify(study, args.calibration, Path(tmp)/"replay")


if __name__ == "__main__":
    main()
