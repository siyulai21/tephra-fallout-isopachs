"""Portability and falsification checks for the artificial footprint diagnostic."""

import csv
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "benchmarks/wrapped_angular/lattice"
CALIBRATION = ROOT / "comparisons/wrapped-angular-covariance/calibration"
STUDY = CALIBRATION / "instrument/lattice"


def standalone(name):
    spec = importlib.util.spec_from_file_location(name, CODE/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_ties_and_both_endpoint_disagreements():
    arithmetic = standalone("arithmetic")
    counts = arithmetic.controls()
    assert counts["exact_signed_change"] == 0 and counts["binary_signed_change"] < 0
    assert counts["near_outside_xor"] > 0 and counts["xor_outside_near"] > 0
    assert counts["real_changed"] > 0 and counts["dyadic_changed"] > 0


def test_integer_weight_jumps_across_significand_scales():
    a = standalone("arithmetic")
    weights = [2.**(-900), 2.**(-64), 2.**63]
    original = a.Weights(weights)
    marked = np.array([True, False, True])
    result = a.Q(original.area(marked), original.d)
    assert result == a.Q(2**63) + a.Q(1,2**900)
    assert result > a.Q(float(result))
    assert a.exact_mean([a.Q(1,7), -a.Q(1,7), a.Q(1,2**700)])[0] == 1


def test_grid_identity_boundaries_ties_and_corrupted_probabilities():
    p = standalone("packet")
    meta, receipts, arrays = p.read(STUDY/"ordinal.zip", standalone_checksum())
    p.check_content(meta, receipts, arrays)
    assert arrays["bands.u8"].shape == (12, 3, 86016)
    # Manufactured law with nested median decisions, plus an out-of-order class,
    # an inadmissible cutoff tie and an incorrect nearest-boundary receipt.
    cdf = np.broadcast_to(np.array([.25,.38,.75,.94])[:, None], (4,p.NODES)).copy()
    selected = np.zeros((18,4,4))
    ordinal, _ = p.classify(cdf, selected, meta)
    assert np.all(ordinal == 2)
    for row, val in ((1,.5),(2,.1),(2,float("nan"))):
        test = cdf.copy()
        test[row,21] = val
        with pytest.raises(ValueError):
            p.classify(test, selected, meta)
    selected[1,0,2] = 2.
    with pytest.raises(ValueError):
        p.classify(cdf, selected, meta)
    reordered = json.loads(json.dumps(meta))
    reordered["grids"][3]["shift"] = 0
    with pytest.raises(ValueError):
        list(p.grids(reordered))


def standalone_checksum():
    return "1ea026f486aa5f6dba4004f786c8cd3d56d1e8353beb473c3f695583def4c6b2"


def test_tampered_archive_does_not_reach_decoder(tmp_path):
    p = standalone("packet")
    bad = tmp_path/"bad.zip"
    bad.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        p.read(bad, standalone_checksum())


def test_completion_flags_and_diagnostics_even_after_rehash(tmp_path):
    p = standalone("packet")
    fields = ("cdf_exact", "labels_exact", "targets_exact", "weights_exact",
              "counts_exact", "old_quantiles_exact")
    flags = dict.fromkeys(fields, True)
    name = "synthetic"
    baseline = dict(profile={"fit_sec":100.}, retained=2000, checks={"passed":True})
    report = dict(baseline, profile={"fit_sec":42.})
    (tmp_path/"archive.npz").write_bytes(b"placeholder")

    def write(updated, diagnostic):
        (tmp_path/"comparison.json").write_bytes(p.encode(updated))
        (tmp_path/"diagnostics.json").write_bytes(p.encode(diagnostic))
        record = dict(name=name, verified=updated, raw_sha256=p.file_hash(tmp_path/"archive.npz"),
                      diagnostics_sha256=p.file_hash(tmp_path/"diagnostics.json"))
        (tmp_path/"complete.json").write_bytes(p.encode(record))

    write(flags, report)
    assert p.regenerated_receipt(tmp_path, name, baseline)[1] == report
    for changed in ({}, dict(flags, extra=True), {k: True for k in fields[1:]},
                    dict(flags, cdf_exact=False), dict(flags, cdf_exact=1),
                    dict(flags, cdf_exact="false")):
        write(changed, report)
        with pytest.raises(ValueError, match="Incomplete or nonboolean comparison"):
            p.regenerated_receipt(tmp_path, name, baseline)
    for changed in (dict(report, retained=2001), dict(report, checks={"passed":1})):
        write(flags, changed)
        with pytest.raises(ValueError, match="diagnostics differ"):
            p.regenerated_receipt(tmp_path, name, baseline)
    write(flags, report)
    (tmp_path/"comparison.json").write_bytes(p.encode({}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        p.regenerated_receipt(tmp_path, name, baseline)


def test_figure_case_and_aggregate_directions_and_metadata():
    chart = standalone("figure")
    values = chart.values(STUDY/"tables")
    for level, expected, direction in (("1.0", 7, -1), ("32.0", 0, 1)):
        coarse, fine = values[level,2048], values[level,8192]
        assert len(coarse) == len(fine) == 13
        paired = [x+y for x,y in zip(coarse, fine, strict=True)]
        assert sum(min(v) < 0 < max(v) for v in paired[:-1]) == expected
        assert all(direction*x > 0 for x in paired[-1])
        if level == "32.0":
            assert max(paired[0]) < 0 and all(min(v) > 0 for v in paired[1:])
    image = (STUDY/"figure.png").read_bytes()
    chart.clean_png(image)
    with pytest.raises(ValueError, match="Unexpected PNG metadata"):
        chart.clean_png(image[:8]+b"\x00\x00\x00\x00tEXt"+image[8:])


def test_all_archived_signed_tables_and_three_cutoff_rules(tmp_path):
    # The two earlier releases may also be supplied from a separately verified checkout.
    earlier = Path(os.environ.get("TEPHRA_CALIBRATION_RELEASE", CALIBRATION))
    fresh = tmp_path/"verified"
    cmd = [sys.executable, "-I", "-B", str(CODE/"replay.py"), "--write-new", str(fresh),
           "--study", str(STUDY), "--calibration", str(earlier)]
    subprocess.run(cmd, check=True, cwd=tmp_path)
    summary = json.loads((fresh/"guard/summary.json").read_bytes())
    assert summary["comparisons"] == 4800 and summary["special_locations"] == 0
    for route in ("rounded", "dyadic", "real"):
        count = summary["summary"][route]
        assert count["near_zero_count"] == 24 and count["sign_disagreements"] == {}
    with (fresh/"tables/persistence.csv").open(newline="",encoding="utf-8") as f:
        reported = {(r["comparator"], float(r["level_cm"])):r for r in csv.DictReader(f)}
    assert len(reported) == 8
    for level, direction in ((1,-1),(32,1)):
        entry = reported["capped",level]
        assert entry["primary"] == "stable across pairs"
        assert int(entry["fresh_shift_negative" if direction < 0 else "fresh_shift_positive"]) == 16
    assert sha256((STUDY/"tables/SHA256SUMS").read_bytes()).hexdigest() == standalone("packet").SCORES
