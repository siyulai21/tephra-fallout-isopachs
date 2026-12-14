"""Recover and independently register the Kōfuji S-18 lower limit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import label

from benchmarks.european_airfall import ROOT, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.pacific_fuji_osawa import distance, pixels, point, registration, terrain_check
from benchmarks.pacific_fuji_registration import HISTORY
from benchmarks.pacific_fuji_sources import FOLDER, table
from benchmarks.sakurajima_satsuma import csv_bytes

DIGESTS = {
    "east-plates.json": "9a977b6d7d11e9ac05c0572a2ebbb0f2736d494ba9537c74ed04898b26d2bc86",
    "east-marks.csv": "a14f0bee01fdd7d66971a045719cbd4b56ead0ce4d75969ee96a01dea7e09a18",
}
BASE = {
    "fuji-s18": "def86c7b668bc6eaef4449424fd3c155ed605151651efb821bfdc92b6d4b282c",
    "fuji-s22": "e601ff8a41706952787d721289a7505efb303cb9d96ec9467292f431d6a92358",
}
PREVIOUS = {
    "localities.csv": "8cd386d09e1d3925fd76dde5bb042ef65ef8e6244fe558934e59d99bd3a3a05f",
    "archive-sites.json": "c619fdf443c5544094a6e6864188723cc5cedc3e87732b9d043b5c36b04cb7da",
    "reported.csv": "bc530ccdb4a384fb360d3cabc9e7829af4af4ad9b0894b97d54b08b5553ba4cb",
    "fitting.csv": BASE["fuji-s18"],
}
SLUG = "fuji-s18"
AUDIT = ROOT / "data/audits" / SLUG / "east-review"
REFERENCE = "Yamamoto et al. (2020), doi:10.9795/bullgsj.71.517, p. 553 Fig. 31 (YA20-F31-009)"
REVIEW = ("The S-18 map prints >80 cm. The companion maps show the 39 cm S-19 "
          "and 200 cm S-22 of Loc. 173 at the same site. Table 3 assigns KF10 "
          "to S-18. Its chemistry alone does not identify the unit.")


def sources():
    for name, wanted in DIGESTS.items():
        if sha256((HISTORY/name).read_bytes()).hexdigest() != wanted:
            raise ValueError(f"Check map source {name}")
    return read_csv(HISTORY/"east-marks.csv"), json.loads((HISTORY/"east-plates.json").read_bytes())


def frame_id(m):
    return m["id"].split("-")[1]


def verify_papers(papers):
    marks, info = sources()
    works = json.loads((FOLDER/"upstream.json").read_bytes())["literature"]
    for name, spec in info["artwork"].items():
        path = papers["TA16" if name == "F11" else "YA20"]
        if sha256(path.read_bytes()).hexdigest() != works[spec["citation"]]["sha256"]:
            raise ValueError("Check PDF edition")
        page = str(spec["page_pdf"])
        with TemporaryDirectory() as tmp:
            subprocess.run(["pdfimages", "-png", "-f", page, "-l", page, str(path), str(Path(tmp)/"raw")],
                           check=True)
            image = Image.open(Path(tmp)/f"raw-{spec['image_index']:03}.png").convert("L")
        if (list(image.size) != spec["dimensions_px"]
                or sha256(image.tobytes()).hexdigest() != spec["luminance_sha256"]):
            raise ValueError(f"Check native raster {name}")
        a = np.asarray(image)
        for m in marks:
            if frame_id(m) != name:
                continue
            x, y = pixels(m)
            i, j = int(x), int(y)
            if a[j, i] >= 110:
                raise ValueError(f"Off dot {m['id']}")
            if m["pick"] == "centroid":
                c = label(a[j-15:j+15, i-15:i+15] < 110)[0]
                row, col = np.where(c == c[15, 15])
                if max(abs(col.mean()+i-14.5-x), abs(row.mean()+j-14.5-y)) > .050001:
                    raise ValueError(f"Dot centroid changed {m['id']}")


def relative_check(src, dst, target):
    """Register figure to figure without geographic coordinates or the tested site."""
    ties = sorted(k for k in src.keys() & dst.keys()
                  if src[k]["control"] == dst[k]["control"] == "1" and k != target)
    p = np.array([[*pixels(src[k]), 1] for k in ties])
    q = np.array([pixels(dst[k]) for k in ties])
    x = np.array([*pixels(src[target]), 1])
    y = np.array(pixels(dst[target]))

    def solve(use):
        transform, _, rank, _ = np.linalg.lstsq(p[use], q[use], rcond=None)
        if rank != 3:
            raise ValueError("Insufficient common map controls")
        return transform

    indices = np.arange(len(ties))
    matrix = solve(indices)
    omitted = np.array([solve(indices != i) for i in indices])
    errors = np.linalg.norm(np.einsum("ij,ijk->ik", p, omitted)-q, axis=1)
    return dict(start=src[target]["id"], end=dst[target]["id"], ties=ties,
                predicted_xy_px=np.round(x@matrix, 3).tolist(), actual_xy_px=y.tolist(),
                displacement_px=round(float(np.linalg.norm(x@matrix-y)), 3),
                maximum_displacement_omit_one_px=round(float(max(np.linalg.norm(x@t-y) for t in omitted)), 3),
                control_loo_median_px=round(float(np.median(errors)), 3),
                control_loo_maximum_px=round(float(max(errors)), 3))


def chemistry(f):
    """Tabulate the non-unique chemical support, with the paper's normalization."""
    data = table(f.hashes, "702_3")
    keep = ["E", "I", "L", "AB", "AC", "AD"]
    if [data[3][c] for c in keep] != ["SiO2", "MgO", "K2O", "Sr", "Y", "Zr"]:
        raise ValueError("Check ICP table")
    if [(data[i]["A"], data[i]["B"], data[i]["C"]) for i in (94, 95, 96)] != [
            ("KF08", "S-22", "173"), ("KF09", "S-19", "173"), ("KF10", "S-18", "173")]:
        raise ValueError("Check Kōfuji sequence")
    result = []
    for i, r in data.items():
        if r.get("B") not in {"S-18", "S-19", "S-22", "Hdn", "Arm"}:
            continue
        total = sum(float(r[c]) for c in "EFGHIJKLMN")
        item = dict(row=i, sample=r["A"], unit=r["B"], loc=r["C"],
                    oxide_sum_pct=round(total, 5), LOI_pct=r["O"])
        for col in keep[:3]:
            item[data[3][col]+"_dry_pct"] = round(100*float(r[col])/total, 4)
        for col in keep[3:]:
            item[data[3][col]+"_ppm"] = round(float(r[col]), 4)
        result.append(item)
    return result


def check_maps(f, ledger, terrain=None):
    marks, info = sources()
    terrain_check({r["id"]: r for r in ledger[SLUG]}, info["terrain"], terrain)
    controls, checked, by_loc, figures = [], [], {}, {}
    for name, panel in info["artwork"].items():
        picked = [m for m in marks if frame_id(m) == name]
        unit = panel["unit"]
        base = ledger["fuji-s22" if unit == "S-22" else SLUG]
        loc = {str(r["loc"]): dict(r) for r in base if r["loc"]}
        if len(loc) != 233:
            raise ValueError("Incomplete geographic table")
        if unit == "S-19":
            for key, r in loc.items():
                r["thickness_702_cm"] = f.survey[int(key)+3].get("AK", "")
        origin = point(loc["124"]) if unit == "S-19" else f.vent
        rows, summary = registration(name, picked, loc, panel["registration_check"], origin)
        if unit == "S-19":
            summary["reference"] = "Loc. 124"
        controls.append(summary)
        by_loc[name] = {r["loc_702"]: r for r in rows if r["loc_702"]}
        if len(by_loc[name]) != sum(bool(m["loc_702"]) for m in picked):
            raise ValueError(f"Nonunique proposed registration at {name}")
        for m in rows:
            near = sorted((distance(point(m), point(r)), r["id"]) for r in base
                          if r["longitude"] and not r["loc"] and r["history_group"] != "GSJ field map")
            m.update(nearest_other=near[0][1], nearest_other_m=round(near[0][0], 1))
            figures[m["id"]] = m
        checked.extend(rows)
    if len(figures) != len(marks):
        raise ValueError("Duplicated or unknown mark")
    for name, label_cm in [("F31", ">80"), ("F32", "39"), ("F38", "200")]:
        m = by_loc[name]["173"]
        if (m["control"], m["nearest_702"], m["label_cm"]) != ("0", 173, label_cm):
            raise ValueError("Check Kōfuji plate tie")
    relative = [relative_check(by_loc["F31"], by_loc[name], "173") for name in ("F32", "F38")]
    return checked, controls, relative


def apply_s18(rows, vent):
    """Preserve table identity at two sites and add a held mark near the summit."""
    marks, info = sources()
    selected = [m for m in marks if frame_id(m) == "F31"]
    loc = {str(r["loc"]): r for r in rows if r["loc"]}
    checked, _ = registration("F31", selected, loc, info["artwork"]["F31"]["registration_check"], vent)
    labels = {m["id"]: m for m in checked}
    if any((labels[k]["label_cm"], labels[k]["nearest_702"]) != (z, n) for k, z, n in [
            ("YA20-F31-009", ">80", 173), ("YA20-F31-055", "8", 143), ("YA20-F31-022", "430", 93)]):
        raise ValueError("Check S-18 map recovery")
    target = next(r for r in rows if r["id"] == "FJ702-173")
    if (target["reading"], target["chemical_samples"], target["thickness_702_cm"]) != (
            "occurrence_only", "KF10", ""):
        raise ValueError("Review prior Kōfuji record")
    target.update(reading="", source_value_cm=">80", source_class="GSJ field map",
                  reference=target["reference"]+" / "+REFERENCE)
    accept(target, "lower_limit", "80", REVIEW)
    other = loc["143"]
    other.update(source_value_cm="8", source_class="GSJ field map",
                 reference=other["reference"]+" / "+REFERENCE.replace("F31-009", "F31-055"))
    hold(other, "attribution_uncertain", labels["YA20-F31-055"]["review"])
    key = "YA20-F31-022"
    m = labels[key]
    mark = dict.fromkeys(rows[0], "")
    mark.update(record(key, "East summit (YA20-F31-022)", m["longitude"], m["latitude"], "430",
                       "GSJ field map", REFERENCE.replace("F31-009", "F31-022")))
    mark.update(site_id=key, history_group="GSJ field map")
    hold(mark, "unresolved_horizon", m["review"])
    rows.append(mark)


def build(survey=None, terrain=None, proposal_dir=None):
    from benchmarks.pacific_fuji import Fuji, registry

    f = survey or Fuji()
    ledger = {}
    for slug in BASE:
        rows, _ = f.reviewed(slug)
        if csv_bytes(list(rows[0]), rows) != (ROOT/"data/audits"/slug/"localities.csv").read_bytes():
            raise ValueError(f"Review base ledger {slug}")
        ledger[slug] = rows
    previous, _ = f.reviewed(SLUG, pre_east=True)
    prior = publication_files(SLUG, f.vent, "Previous S-18 edition", previous, Path("reported.csv"),
                              Path("fitting.csv"), source_dir=FOLDER)
    if any(sha256(v).hexdigest() != PREVIOUS[p.name] for p, v in prior.items() if p.name in PREVIOUS):
        raise ValueError("Check 85-site edition")
    native = f.survey[176]
    if [native.get(c, "") for c in ("A", "C", "AI", "AJ", "AK", "AS")] != [
            "173", "4111602", "", "", "39", "200"]:
        raise ValueError("Review GSJ 702 Table 1")
    checks, controls, relative = check_maps(f, ledger, terrain)
    files = {}
    for filename, values in [("map-checks.csv", checks), ("map-registration.csv", controls),
                             ("chemistry.csv", chemistry(f))]:
        files[AUDIT/filename] = csv_bytes(list(values[0]), values)
    updated = {s: sha256((ROOT/"data"/registry(s)["file"]).read_bytes()).hexdigest() for s in BASE}
    if (updated["fuji-s22"] != BASE["fuji-s22"] or
            updated[SLUG] != "caf36c7522e8b92ae2176aee1c925c0c1d0c17a70f02e8f905de61ed30e8396e"):
        raise ValueError("Check new input identities")
    if proposal_dir is not None:
        files.update({proposal_dir/p.name: v for p, v in prior.items() if p.name in PREVIOUS})
    meta = dict(source_sha256=DIGESTS, previous_s18_sha256=PREVIOUS, fitting_sha256=updated,
                cross_checks=relative,
                derived_sha256={p.name: sha256(v).hexdigest() for p, v in files.items() if p.parent == AUDIT},
                changes=dict(admitted=["FJ702-173"], held=["FJ702-143", "YA20-F31-022"]))
    files[AUDIT/"provenance.json"] = json_bytes(meta)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="append", nargs=2, metavar=("CODE", "PDF"))
    parser.add_argument("--terrain", type=Path, help="Directory containing dem/")
    parser.add_argument("--proposal-dir", type=Path, help="Optional output for the previous 85-site survey")
    parser.add_argument("--verify", action="store_true", help="Compare outputs without writing")
    args = parser.parse_args()
    if args.paper:
        verify_papers({k: Path(v) for k, v in args.paper})
    for path, content in build(terrain=args.terrain, proposal_dir=args.proposal_dir).items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Check derived file {path}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)


if __name__ == "__main__":
    main()
