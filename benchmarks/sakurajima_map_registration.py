"""Check the historical map positions against independent, tabulated excavations.

Run with PyMuPDF installed alongside the project's normal Python dependencies.
The page coordinates in the transcripts are PDF points measured from top left.
"""
import argparse
import csv
import json
from pathlib import Path

import fitz
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from benchmarks.sakurajima_satsuma import GEOD, SRC as WORKBOOKS, sheet

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/sources/sakurajima-historical"
AUDIT = ROOT / "data/audits/Sakurajima-historical"


def symbols(page, color, width):
    return np.array([tuple((p["rect"].tl + p["rect"].br) * .5) for p in page.get_drawings()
                     if p["fill"] == color and abs(p["rect"].width-width) < .04
                     and abs(p["rect"].height-width) < .04 and p["rect"].y0 < 560])


def transform(xy, matrix):
    return np.c_[xy, np.ones(len(xy))] @ matrix


def metres(first, second):
    return GEOD.inv(first[:, 0], first[:, 1], second[:, 0], second[:, 1])[2]


def check(unit, page, station_column):
    registration = json.loads((SOURCES / f"{unit}-registration.json").read_text())
    points = list(csv.DictReader((SOURCES / f"{unit}-literature.csv").open()))
    blue = symbols(page, (0., 0., 1.), 2.83)
    blue = blue[np.lexsort((blue[:, 0], blue[:, 1]))]
    assert [p["id"] for p in points] == [f"{unit}-L{i:02}" for i in range(1, len(blue)+1)]
    np.testing.assert_allclose(blue, [[float(p["s1_x_pt"]), float(p["s1_y_pt"])] for p in points], atol=.0001, rtol=0)
    tab = np.array([[float(p["lon"]), float(p["lat"])] for p in points])
    mat = np.array(registration["transform"])
    np.testing.assert_allclose(transform(blue, mat), tab, atol=.000051, rtol=0)
    red = registration["reference"]
    xy = np.array([[r["x"], r["y"]] for r in red])
    ll = np.array([[r["lon"], r["lat"]] for r in red])
    loo = []
    for i in range(len(xy)):
        keep = np.arange(len(xy)) != i
        coef = np.linalg.lstsq(np.c_[xy[keep],np.ones(keep.sum())], ll[keep], rcond=None)[0]
        loo.extend(metres(transform(xy[[i]], coef), ll[[i]]).tolist())
    # These black squares were not used to register either plate.
    sites = [(r["A"], float(r["E"]), float(r["D"])) for n,r in sheet(WORKBOOKS / "gsj-737.xlsx",1)
             if n > 1 and station_column in r]
    black = transform(symbols(page,(0.,0.,0.),1.98), mat)
    target = np.array([[lon,lat] for _,lon,lat in sites])
    ii,jj = linear_sum_assignment(cdist(black,target))
    assert len(ii) == len(black) == len(sites)
    errors = metres(black[ii],target[jj])
    return dict(candidates=len(points), registration_sites=len(red), leave_one_field_section_out_max_m=max(loo),
                independent_excavations=len(sites), independent_rms_m=float(np.sqrt(np.mean(errors**2))),
                independent_max_m=float(max(errors)), independent_checks=[
                    dict(site=sites[j][0],error_m=round(float(err),2)) for j,err in zip(jj,errors)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    with fitz.open(SOURCES / "Nishihara-Fig-S1.pdf") as doc:
        checks = {u:check(u,doc[idx],c) for u,idx,c in [("P2",14,"M"),("P3",13,"N")]}
    path=AUDIT / "map-checks.json"
    if args.write:
        path.write_text(json.dumps(checks,indent=2)+"\n")
    else:
        previous = json.loads(path.read_text())
        for u, result in checks.items():
            for field in ("independent_rms_m","independent_max_m","leave_one_field_section_out_max_m"):
                np.testing.assert_allclose(result[field], previous[u][field], atol=.02)
            assert previous[u]["independent_checks"] == result["independent_checks"]
