"""An older, missing or only partly copied field must not satisfy a planned case."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks import field_candidates as fc


def example():
    return fc.roster()["fuji-s22"]


def test_first_field_roster_agrees_with_audit_generators():
    from benchmarks import pacific_fuji as fuji
    from benchmarks import spurr_1992 as spurr
    from benchmarks import st_vincent_airfall as stv

    expected = {k: fuji.registry(k) for k in fuji.CASES}
    expected.update({stv.case(unit): stv.registry(unit) for unit in ("U1", "U2")})
    for figure in spurr.DATE:
        rec = spurr.registry(figure)
        expected[rec["slug"]] = rec
    entries = fc.roster()
    assert set(expected) <= entries.keys()
    for slug, rec in expected.items():
        assert entries[slug]["record"] == rec
    for entry in entries.values():
        assert set(fc.inputs(entry, fc.ROOT / "data")) == set(fc.evidence_fields(entry))
    assert example()["sites"] == 134
    sp = fc.identity(entries["spurr-1992-june"])
    assert sp["continuation"] == "crosswind-polar" and sp["validation_design"] == "wrapped-outer-only-v1"
    assert "validation_sha256" in sp and "validation_sha256" not in fc.identity(example())


def test_aniakchak_preserves_each_incomplete_bed_and_interval():
    from collections import Counter
    import csv
    import io

    from benchmarks import aniakchak_1931 as alaska

    entry = fc.roster()["aniakchak-1931-t1"]
    assert entry["record"] == alaska.registry()
    raw = fc.inputs(entry, fc.ROOT / "data")

    def table(key):
        return list(csv.DictReader(io.StringIO(raw[key].decode("utf-8-sig"))))

    field, fit = table("reported_file"), table("file")
    assert entry["sites"] == len(field) == 37
    assert Counter(r["Kind"] for r in field) == {"measurement": 24, "interval": 7, "lower_limit": 6}
    for obs, mapped in zip(field, fit, strict=True):
        assert obs["EvidenceID"] == mapped["EvidenceID"]
        if obs["Kind"] == "lower_limit":
            assert mapped["Kind"] == "measurement"
            assert mapped["Thickness"] == mapped["Reported_lower_limit_cm"] == obs["Limit_cm"]
        else:
            assert not mapped["Reported_lower_limit_cm"]
            for col in ("Kind", "Lower_cm", "Upper_cm", "Thickness"):
                assert obs[col] == mapped[col]


def test_identify_the_lake_panel_even_when_counts_tie():
    import csv
    import io

    entry = fc.roster()["chaiten-2008"]
    assert entry["sites"] == 330
    bodies = fc.inputs(entry, fc.ROOT / "data")
    for kind in ("file", "reported_file"):
        rows = list(csv.DictReader(io.StringIO(bodies[kind].decode("utf-8-sig"))))
        assert [r["EvidenceID"] for r in rows[-2:]] == ["S18-Chumilden", "LT-LTT-1"]
        assert float(rows[-1]["Thickness"]) == 3
    receipt = json.loads(bodies["audit"])
    assert receipt["cases"]["principal"]["sha256"] == entry["sha256"]["reported_file"]
    assert receipt["fitting_sha256"] == entry["sha256"]["file"]


def test_standalone_no_history_no_results_or_packages(tmp_path):
    import shutil

    entry = example()
    p = tmp_path / "benchmarks"
    p.mkdir()
    script = Path(fc.__file__)
    shutil.copyfile(script, p / script.name)
    roster = tmp_path / "docs/research/field-candidates.json"
    roster.parent.mkdir(parents=True)
    roster.write_text(json.dumps({"schema": 1, "candidates": [entry]}))
    data = tmp_path / "data"
    for k in fc.FIELDS:
        dest = data / entry["record"][k]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fc.ROOT / "data" / entry["record"][k], dest)
    before = set(tmp_path.rglob("*"))
    cmd = [sys.executable, "-IBS", str(p / script.name)]
    done = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "134 sites" in done.stdout and "No result packets inspected" in done.stdout
    assert len(done.stdout.splitlines()) == 2
    assert set(tmp_path.rglob("*")) == before
    done = subprocess.run(
        cmd + ["--results", str(tmp_path), "--require-all"], cwd=tmp_path, capture_output=True, text=True
    )
    assert done.returncode == 1 and "0/1" in done.stdout and "absent in supplied roots" in done.stdout
    assert set(tmp_path.rglob("*")) == before


def test_one_csv_only_when_explicit(tmp_path):
    entry = fc.roster()["soufriere-st-vincent-2021-u1"]
    assert entry["sites"] == 59
    fc.stage(entry, tmp_path / "single", fc.ROOT / "data")
    assert set(fc.inputs(entry, tmp_path / "single/data")) == {"file", "audit", "archive_evidence"}
    del entry["shared_csv"]
    with pytest.raises(ValueError, match="Missing reported"):
        fc.inputs(entry, fc.ROOT / "data")
    with pytest.raises(ValueError, match="second reported"):
        fc.evidence_fields(dict(example(), shared_csv=True))


def test_invalid_and_duplicate_keys(tmp_path):
    path = tmp_path / "roster.json"
    entry = example()
    path.write_text(json.dumps(dict(schema=1, candidates=[entry, entry])))
    with pytest.raises(ValueError, match="duplicate"):
        fc.roster(path)
    entry["revision"] = entry["revision"][:8]
    path.write_text(json.dumps(dict(schema=1, candidates=[entry])))
    with pytest.raises(ValueError, match="full"):
        fc.roster(path)


def test_stage_one_preserves_registry_and_does_not_replace(tmp_path):
    stage = tmp_path / "stage"
    data = fc.ROOT / "data"
    source = (data / "datasets.json").read_bytes()
    entry = example()
    fc.stage(entry, stage, data)
    assert json.loads((stage / "data/datasets.json").read_bytes())["datasets"] == [entry["record"]]
    assert fc.inputs(entry, stage / "data") == fc.inputs(entry, data)
    assert (data / "datasets.json").read_bytes() == source
    with pytest.raises(FileExistsError):
        fc.stage(entry, stage, data)
    (stage / "data" / entry["record"]["reported_file"]).write_text("wrong edition")
    with pytest.raises(ValueError, match="Wrong edition"):
        fc.inputs(entry, stage / "data")
    entry["sites"] = 128
    with pytest.raises(ValueError, match="site roster"):
        fc.inputs(entry, data)


@pytest.mark.parametrize("name", ["../outside", "/tmp/file", "a/../../outside", ""])
def test_unsafe_file_names(tmp_path, name):
    with pytest.raises(ValueError, match="Unsafe"):
        fc.contained(tmp_path, name)


def test_reject_escaped_case(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    (root / "fuji-s22").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="leaves"):
        fc.inspect(example(), [root])


def test_incomplete_old_and_unauthenticated_receipts(tmp_path):
    entry = example()
    first = tmp_path / "first"
    folder = first / "fuji-s22"
    assert not fc.inspect(entry, [first])[1]
    folder.mkdir(parents=True)
    assert "without" in fc.packet(entry, folder)
    receipt = folder / "artifacts.json"
    for key in ("input_sha256", "inventory_sha256", "numerical_backend", "engine_sha256", "continuation"):
        identity = fc.identity(entry)
        identity[key] = "older"
        receipt.write_text(json.dumps({"identity": identity}))
        assert key in fc.packet(entry, folder)
        assert not fc.inspect(entry, [first])[1]
    receipt.write_text(json.dumps({"identity": fc.identity(entry), "artifacts_sha256": {}}))
    assert fc.packet(entry, folder) == "failed fit verification"
    receipt.write_bytes(b"{")
    assert "invalid" in fc.packet(entry, folder)


def test_multiple_survivors_never_choose_most_recent(tmp_path, monkeypatch):
    entry = example()
    a, b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setattr(fc, "packet", lambda e, f: "verified")
    assert fc.inspect(entry, [a])[1]
    description, ok = fc.inspect(entry, [a, b])
    assert not ok and "multiple" in description


def test_historical_reader_cannot_assess_modern_releases(tmp_path, monkeypatch):
    fit, volume = fc.readers()
    for mod in (fit, volume):
        with monkeypatch.context() as patch:
            patch.setattr(mod, "__file__", str(tmp_path / "legacy.py"))
            with pytest.raises(ImportError, match="current checkout"):
                fc.readers()


def test_replaced_packet_during_read(tmp_path, monkeypatch):
    entry = example()
    fit, volume = fc.readers()
    receipt = tmp_path / "artifacts.json"
    receipt.write_text(json.dumps({"identity": fc.identity(entry)}))
    (tmp_path / "report.json").write_text(json.dumps({"observations": {"sites": entry["sites"]}}))
    monkeypatch.setattr(fit, "verified_release", lambda *args: True)

    def replace(*args):
        receipt.write_text(json.dumps({"identity": {}}))
        return True

    monkeypatch.setattr(volume, "verified_estimates", replace)
    assert "receipt changed" in fc.packet(entry, tmp_path)
    assert not (tmp_path / ".wrapped-publication.lock").exists()


def test_detect_active_writer_without_modifying_or_waiting(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    lock = tmp_path / ".wrapped-publication.lock"
    (tmp_path / "artifacts.json").write_text("{")
    with lock.open("wb") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert "progress" in fc.packet(example(), tmp_path)
    assert "invalid" in fc.packet(example(), tmp_path)
    assert lock.read_bytes() == b""


def test_lock_created_during_read(tmp_path):
    with pytest.raises(ValueError, match="Lock appeared"):
        with fc.stable_folder(tmp_path):
            (tmp_path / ".wrapped-publication.lock").touch()
