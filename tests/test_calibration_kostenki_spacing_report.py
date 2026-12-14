"""Fixed-grid ledger, spacing controls and no-inference cases on manufactured inputs."""

from copy import deepcopy

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_kostenki_bounds as base
from benchmarks.wrapped_angular import calibration_kostenki_spacing_report as report


def coarse():
    weights = np.array([.15, .3, .1, .45])
    law = base.Law(weights, [-2., -1., .3, .5], [1., .7, .6, 1.1], [.81, .81, .81, .5])
    sites = [dict(site=i, radius_m=size, azimuth_deg=0) for i, size in enumerate(report.geo.RADII)]
    values = dict(direct_mean=np.tile(law.mean[:, None], (1, 4)),
                  diagonal=np.tile(law.common_variance[:, None], (1, 4)),
                  noise=np.array([.9, .9, .9, 1.]), fraction=np.array([0., 0., 0., .5]),
                  length=np.array([1., 1., 1., 3.]))
    scales = dict(D=.1, d2=.25, L=.2, H=.1)
    limits = {r: {k: np.repeat(scale*r/1000., 4) for k, scale in scales.items()}
              for r in report.geo.RADII}
    return law, values, limits, sites


def test_stable_packet_tie():
    law, vectors, _, _ = coarse()
    assert report.selected(vectors, law.weight) == [1, 3]
    assert report.selected(vectors, [.3, .3, .2, .2]) == [0, 3]


def test_small_ledger_passes_including_both_categories(monkeypatch):
    monkeypatch.setattr(base, "STEPS", (32, 128, 256))
    rows = report.tables(*coarse())
    assert len(rows["controls"]) == 48 and len(rows["probes"]) == 12 and len(rows["disks"]) == 4
    assert {r["packet_index"] for r in rows["controls"]} == {1, 3}
    assert all(p["lower_slack"] >= 0. and p["upper_slack"] >= 0. for p in rows["probes"])
    assert len(rows["decisions"]) == 3
    assert all(r["direction"] in ("covered", "unresolved") for r in rows["decisions"])
    bad = deepcopy(rows["survival"])
    bad[1]["radius_m"] = 15
    with pytest.raises(ValueError, match="disk"):
        report.decisions(bad)


def test_largest_disk_is_conditional_and_unresolved_is_permitted():
    entries = [dict(thickness_cm=t, radius_m=r, cells=2048, minus_left=.01, minus_right=.011,
                    plus_left=b, plus_right=b+.0002, status="high" if b < .025 else "unresolved")
               for t in base.READINGS for r, b in zip(report.geo.RADII, [.02, .021, .03, .04], strict=True)]
    assert [r["largest_resolved_m"] for r in report.decisions(entries)] == [10, 10, 10]
    for e in entries:
        e.update(status="unresolved", plus_left=.03, plus_right=.04)
    assert all(r["largest_resolved_m"] is None for r in report.decisions(entries))
    with pytest.raises(ValueError, match="outside location"):
        report.probes([dict(site=0, radius_m=0, azimuth_deg=0)], [.03],
                      {0: dict(thickness_cm=1., minimum_survival=.01, maximum_survival=.02)})
