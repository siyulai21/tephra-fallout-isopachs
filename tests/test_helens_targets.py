"""Replay the two Mount St Helens fixed forecasts, without changing training."""
import csv
import gzip
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from math import dist, log, prod
from pathlib import Path
from statistics import fmean

import pytest

from benchmarks import target_robustness as tr

ROOT = Path(tr.__file__).resolve().parents[1]
FIXED = ROOT / "comparisons/wrapped-angular-covariance/idw-control/helens-fixed"
AUDIT = ROOT / "data/audits/mount-st-helens-1980/reinspection"
SOURCE = ROOT / "data/sources/mount-st-helens-1980"
MASKS = (("geographic", "3"), ("distal", "0"))
MOSCOW = {"MSH-SW328", "MSH-SW344"}
SPOKANE = {"MSH-JD_UNKNOWN3", "MSH-JD_UNKNOWN4"}
TB = {f"MSH-TB{i}" for i in range(4, 35)}
TB_ALL = TB | {"MSH-TB1", "MSH-TBUNKNOWN"}


def read(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest
    return list(csv.DictReader(raw.decode().splitlines()))


@pytest.fixture(scope="module")
def masks():
    a, b = tr.point_masks(FIXED / "pairs.csv", MASKS, expected_sha256=tr.ARCHIVE_SHA256)
    assert a.keys() - b.keys() == {"MSH-JD1"} and b.keys() - a.keys() == {"MSH-JD21"}
    shared = a.keys() & b.keys()
    assert len(shared) == 51
    return a, b, shared


def test_field_crosswalk_and_spokane(masks):
    a, b, shared = masks
    loc = read(AUDIT / "localities.csv", "83ee88d924e2403e17648d598e555b61311e03264d42c0040b3ca01e39ef44a9")
    loads = read(AUDIT / "loading/sites.csv", "682e9ff1772fec8e842990d5af826fbc183150151b60e37edf2868b825929738")
    sites = {r["id"]: r for r in loc}
    by_load = {r["id"]: r for r in loads}
    assert len(sites) == len(loc) == 294 and len(by_load) == len(loads) == 235
    targets = a.keys() | b.keys()
    assert len(sites.keys() - targets) == 241 and len(by_load.keys() - targets) == 182
    assert Counter(by_load[k]["group"] for k in shared) == {"TB": 33, "SW": 15, "JD": 2, "WH_UNKNOWN": 1}
    assert {k for k in shared if by_load[k]["group"] == "TB"} == TB_ALL
    legacy = read(AUDIT.parent / "localities.csv", "eaa8d121fa761b03c45070649b34772d2cdbcc243281b6c988b470d2ad900264")
    for k in SPOKANE | {"MSH-TBUNKNOWN"}:
        before, = [r for r in legacy if r["id"] == k]
        for field in ("source_class", "profile", "source_line", "value_cm", "decision"):
            assert before[field] == sites[k][field]
        assert "unresolved" in sites[k]["profile"]
        assert sites[k]["source_class"] == ("JD" if k in SPOKANE else "TB")
    rows = (SOURCE / "MSH80_location-thickness.txt").read_bytes()
    assert sha256(rows).hexdigest() == "81acc2e032413d66bc38c8e90bf4b766cf91598646feb010f13dd36a946a5256"
    native = rows.decode().splitlines()
    assert native[3].split("\t")[6] == "MM"
    for k, pair in (a | b).items():
        site, load = sites[k], by_load[k]
        assert site["kind"] == "measurement" and site["accepted_id"] == k
        assert load["source_line"] == site["source_line"]
        rec = native[int(site["source_line"]) - 1].split("\t")
        assert k == "MSH-" + rec[0]
        assert Fraction(rec[6]) == Fraction(load["source_mm"]) == Fraction(site["source_mm"]) == 10 * pair.target
        assert Fraction(site["value_cm"]) == pair.target
    timing = read(SOURCE / "reinspection/durant-chronology.csv",
                  "65b2bcc70e2de685e651310fc9b72ab5acaca3eac6d6f0857eca563cf907c5de")
    # Use the zone 11 interpretation checked in reinspection/TIMING.md.
    reference = {(r["easting_m"], r["northing_m"]) for r in timing if r["place"] == "Spokane WA"}
    assert reference == {("476470", "5281604")}

    def xy(k):
        assert sites[k]["utm_zone"] == "11"
        return int(sites[k]["easting"]), int(sites[k]["northing"])

    numbered = [k for k in sites if k.startswith("MSH-JD") and k[6:].isdigit()]
    for k, near, far in zip(sorted(SPOKANE), [9682, 11075], [60064, 56768], strict=True):
        assert round(dist(xy(k), (476470, 5281604))) == near
        assert min((round(dist(xy(k), xy(j))), j) for j in numbered) == (far, "MSH-JD17")


def test_archived_scores_and_trace_bounds(masks):
    a, b, shared = masks
    receipt = json.loads((FIXED / "receipt.json").read_bytes())
    source = read(ROOT / "data/replay/mount-st-helens-1980-reinspection-fitting.csv",
                  receipt["signed_revision"]["input"])
    ids = {j: r["EvidenceID"] for j, r in enumerate(source, 2)}
    # Changes in absolute error and negative log score in the order of the published table.
    expected = [
        [(1.8090523, -.0571297), (1.8411306, .0002031), (1.8956592, -.0068178),
         (1.8633763, -.0719188), (.8887876, .3084462), (.7988696, -.0433491)],
        [(1.6653355, -.5067275), (1.6995045, -.3240998), (1.7479804, -.3363417),
         (1.7181232, -.4036618), (.6764438, -.1796945), (.5471682, -.6102537)],
    ]
    # Shared sites only. Signed error, number covered and number underpredicted.
    controls = [((-1.5036517, 23, 42), (-3.5976398, 22, 51)),
                ((-1.4296032, 20, 37), (-3.5339079, 18, 50))]
    wood = {k for k in shared if k.startswith("MSH-SW")} - MOSCOW
    assert len(wood) == 13
    for i, mask in enumerate((a, b)):
        arms = []
        for j, arm in enumerate(("legacy", "revised")):
            name = f"{arm}/{'-'.join(MASKS[i])}.json.gz"
            raw = gzip.decompress((FIXED / name).read_bytes())
            assert sha256(raw).hexdigest() == receipt["uncompressed_sha256"][name]
            data = json.loads(raw)["data"]
            p = data["result"]["predictions"]
            fit = data["identity"]
            train = [ids[k] for k in fit["training_rows"]]
            assert len(train) == len(set(train)) == (128, 154)[j]
            eligible = set(list(ids.values())[:(180, 206)[j]])
            assert set(train) == eligible - mask.keys()
            held = [ids[k] for k in fit["target_rows"]]
            assert len(held) == 52 and set(held) == mask.keys() and p["kind"] == ["point"] * 52
            scores = {}
            for n, k in enumerate(held):
                row = mask[k]
                assert abs(p["observed"][n] - log(row.target)) < 1e-10
                assert abs(p["bed"][n] - log((row.before, row.after)[j])) < 1e-10
                scores[k] = p["bed"][n] - p["observed"][n], -p["score"][n], .025 <= p["cdf"][n] <= .975
            common = [scores[k] for k in shared]
            residuals, _, covered = zip(*common, strict=True)
            measures = fmean(residuals), sum(covered), sum(r < 0 for r in residuals)
            assert measures == pytest.approx(controls[i][j], abs=5e-8)
            arms.append(scores)
        old, new = arms
        groups = (mask.keys(), shared, shared - MOSCOW, shared - SPOKANE, shared - TB_ALL, wood)
        for group, answer in zip(groups, expected[i], strict=True):
            error = fmean(abs(new[k][0]) - abs(old[k][0]) for k in group)
            delta = fmean(new[k][1] - old[k][1] for k in group)
            assert (error, delta) == pytest.approx(answer, abs=5e-8)
        # All possible single omissions on the full and shared sets.
        for group, negative in zip(groups[:2], ((43, 29), (52, 51))[i], strict=True):
            totals = [sum(new[k][1] - old[k][1] for k in group - {skip}) for skip in group]
            assert min(map(abs, totals)) > 1e-10 * len(group)
            assert sum(x < 0 for x in totals) == negative
            changes = [abs(new[k][0]) - abs(old[k][0]) for k in group]
            assert sum(changes) - max(changes) > 0
        trace, = mask.keys() - shared
        gain = old[trace][1] - new[trace][1]
        assert gain == pytest.approx((2.981101, 9.820742)[i], abs=5e-7)
        fixed = sum(abs(new[k][0]) - abs(old[k][0]) for k in shared)
        width = abs(new[trace][0] - old[trace][0])
        bounds = [(fixed - width) / 52, (fixed + width) / 52]
        # Either extreme is attained by setting the depth to one of the two forecasts.
        pair = mask[trace]
        direct = [(fixed + log(pair.ratio(x / pair.target))) / 52 for x in (pair.after, pair.before)]
        assert direct == pytest.approx(bounds, abs=1e-10)
        exact = tr.separate([pair] + [mask[k] for k in shared], indices=[0])
        assert [log(x) / 52 for x in exact] == pytest.approx(bounds, abs=1e-10)
        assert bounds == pytest.approx([(1.8023962, 1.8090523), (1.6653355, 1.6683080)][i], abs=5e-8)


def test_montana_common_factor(masks):
    a, b, shared = masks
    names = sorted(shared)
    ties = [(0.02486235, 0.02533991), (0.02316081, 0.02364792)]
    for sample, expected in zip((a, b), ties, strict=True):
        rows = [sample[k] for k in names]
        for reference in (False, True):
            for butte in (False, True):
                group = TB | ({"MSH-TB1"} if reference else set()) | ({"MSH-TBUNKNOWN"} if butte else set())
                indices = [i for i, name in enumerate(names) if name in group]
                (kind, lo, hi), = tr.switches(rows, indices)
                assert kind == "bracket" and 0 < hi - lo < 1e-12
                assert float(lo) == pytest.approx(expected[reference], abs=5e-9)
                for scale in (lo, hi):
                    ratio = prod(row.ratio(scale if i in indices else 1) for i, row in enumerate(rows))
                    assert (ratio < 1 if scale == lo else ratio > 1)
