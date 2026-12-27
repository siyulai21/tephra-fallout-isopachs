"""A lost process handle neither validates a packet nor releases its publication lock."""

from hashlib import sha256
import json
import os

import pytest

from benchmarks.wrapped_angular import transport_status as status
from src.empirical_isopach.models.wrapped_angular.report import publication_lock
from src.empirical_isopach.thickness_area.estimates import verified_estimates


def test_snapshot_preserves_older_edition_and_all_transport_combinations(tmp_path):
    rows = status.subjects()
    assert [r["slug"] for r in rows] == sorted(r["slug"] for r in rows)
    (msh,) = [r for r in rows if r["slug"] == "mount-st-helens-1980"]
    assert msh["identity"]["input_sha256"].startswith("1ef2870a1110a026")
    altered = tmp_path / "inputs.json"
    altered.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match="edition"):
        status.subjects(altered)
    states = list(status.inventory(tmp_path / "run", tmp_path / "historical"))
    assert len(states) == 87 and all(x["state"] == "missing" for x in states)
    assert not (tmp_path / "run").exists()
    for row in rows:
        for mode in status.MODES:
            wanted = status.candidate(row, mode)
            assert wanted["continuation"] == mode and mode in wanted["protocol"]
            for key in ("name", "input_sha256", "inventory_sha256", "observation_model"):
                assert wanted[key] == row["identity"][key]
            assert wanted["engine_sha256"] == status.ENGINE
    with pytest.raises(ValueError, match="transport"):
        status.candidate(rows[0], "local-direction")


@pytest.mark.skipif(os.name != "posix", reason="Read-only, nonblocking flock probe uses the POSIX backend")
def test_writer_beats_stale_receipt_and_lock_file_alone_is_never_a_writer(tmp_path):
    assert status.inspect(tmp_path, {}) == dict(state="empty", lock="absent")
    assert not (tmp_path / status.LOCK).exists()
    with publication_lock(tmp_path):
        (tmp_path / "artifacts.json").write_text("stale")
        assert status.inspect(tmp_path, {}) == dict(state="writing", lock="busy")
    assert status.inspect(tmp_path, {}) == dict(state="invalid fit", lock="free")
    other = tmp_path / "abandoned"
    other.mkdir()
    (other / ".wrapped-fit-interrupted").mkdir()
    assert status.inspect(other, {})["state"] == "partial"


def test_real_receipt_is_compared_with_expected_history_and_settings(published_artifacts):
    # The same publication reader handles any edition. Use a live catalogue
    # record to test it even if the catalogue later gains new observations.
    folder = status.ROOT / "eruptions/mocho-enco/results/wrapped-angular-covariance"
    raw = (folder / "artifacts.json").read_bytes()
    identity = json.loads(raw)["identity"]
    # Historical checks pin the volume edition. The current reader must still reject it.
    assert verified_estimates(folder, folder / "volume-methods", archived=True)
    assert not verified_estimates(folder, folder / "volume-methods")
    assert status.validate(folder, identity, sha256(raw).hexdigest()) == "verified"
    assert status.validate(folder, identity, "0" * 64) == "wrong reference"
    assert status.validate(folder, {**identity, "engine_sha256": "0" * 64}) == "invalid fit"
    assert status.validate(folder, {**identity, "input_sha256": "0" * 64}) == "invalid fit"
