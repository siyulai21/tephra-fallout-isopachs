"""Post-study joins. Do not use these to select strata, cutoffs or proposal sizes."""

from collections import Counter
import csv
from decimal import Decimal as D
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]/"comparisons/wrapped-angular-covariance"
SCREEN = ROOT/"calibration/screen"
STUDY = SCREEN/"occupancy"


def records(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def test_alternate_assignment_and_bivariate_integrals():
    checks = {row["survey"]: row for row in records(STUDY/"checks.csv")}
    losses = {row["survey"]: row for row in records(STUDY/"losses.csv") if row["level"] == "full"}
    prior = ROOT/"enco-huilo"
    other = {row["slug"]: row for row in records(prior/"checks.csv")}
    populations = {row["slug"]: row for row in records(prior/"populations.csv")
                   if row["population"] == "occupied"}
    assert set(checks) == set(losses) and len(checks) == 29
    assert set(other) == set(populations) == {"mocho-huilo", "sakurajima-satsuma"}
    for name, row in other.items():
        study = checks[name]
        point = populations[name]
        assert row["posterior_sha256"] == study["posterior_sha256"]
        assert row["input_sha256"] == study["input_sha256"] == point["input_sha256"]
        assert row["assignment_hash"] == study["assignment_sha256"]
        assert point["components"] == study["full_labels"]
        lost = D(point["lost_order128"])
        assert D(losses[name]["lower"]) < lost < D(losses[name]["upper"])
        assert abs(lost-D(losses[name]["estimate_min"])) < D(".211e-6")


def test_transfer_of_fixed_absent_sets_to_saved_geometry():
    """State variation moves any fixed label probability by at most the state limit."""
    checks = {row["survey"]: row for row in records(STUDY/"checks.csv")}
    geometry = {row["survey"]: row for row in records(SCREEN/"geometry/bounds.csv")}
    assert len(checks) == 29 and set(checks) == set(geometry)
    levels = ("full", "regional", "transport")
    lost = {(row["survey"], row["level"]): row for row in records(STUDY/"losses.csv")}
    assert len(lost) == 116
    above = Counter()
    for name, record in checks.items():
        assert record["unique"] == "True" and record["status"] == "complete"
        bound = geometry[name]
        for field in ("input_sha256", "posterior_sha256", "metadata_sha256", "effective"):
            assert record[field] == bound[field]
        delta = D(bound["state_tv"])
        assert D(0) <= delta < D("16.63e-6")
        for level in levels:
            row = lost[name, level]
            lower, upper = D(row["lower"])-delta, D(row["upper"])+delta
            for column, threshold in (("vs_20ppm", D("20e-6")), ("vs_tail", D(".025"))):
                assert lower > threshold or upper < threshold
                assert row[column] == ("above" if lower > threshold else "below")
                if lower > threshold:
                    above[(column, level)] += 1
    assert [above["vs_20ppm", level] for level in levels] == [25, 22, 22]
    assert [above["vs_tail", level] for level in levels] == [11, 7, 0]


def test_projected_counts_and_point_capacities():
    """Count isotropic aliases from the original full-space membership totals."""
    summary = records(STUDY/"checks.csv")
    cells = {(r["survey"], int(r["stratum"])): int(r["components"])
             for r in records(STUDY/"strata.csv")}
    losses = {r["survey"]: D(r["upper"]) for r in records(STUDY/"losses.csv")
              if r["level"] == "full"}
    assert len(summary) == 29 and len(cells) == 290
    for row in summary:
        name = row["survey"]
        counts = [cells[name, k]+cells[name, k+5] for k in range(5)]
        assert sum(counts) == 225792
        assert counts[0] == int(row["full_labels"]) and counts[1] == 0
        regional = int(row["regional_labels"])
        transport = int(row["transport_labels"])
        # A covered regional label has 16 covariance choices and one mean,
        # except that an isotropic member has three equivalent means.
        # Transport also combines four amplitude/power pairs.
        i_reg, rem = divmod(sum(counts[:3])-16*regional, 32)
        assert rem == 0
        i_tr, rem = divmod(sum(counts[:4])-64*transport, 128)
        assert rem == 0
        assert 0 <= i_tr <= min(transport, 4*6)
        assert i_tr <= i_reg <= min(regional, 4*i_tr)
        slot = D(row["capacity_slots"])
        actual = D(row["capacity_occupied"])
        assert D(0) <= slot <= actual <= losses[name]+D("1e-15")
        if row["bounds"] == "0":
            # Ranking and then thresholding exact point evidence retains the
            # highest-weight set at this cardinality, up to numerical roundoff.
            assert slot == actual and abs(actual-losses[name]) < D("1e-15")
