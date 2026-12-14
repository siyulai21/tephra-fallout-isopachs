"""Offline checkpoint handoff. All receipts and forecasts here are manufactured."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import stat
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_checkpoint as checkpoint
from benchmarks.wrapped_angular import calibration_handoff as transfer
from benchmarks.wrapped_angular import calibration_handoff_format as fmt
from benchmarks.wrapped_angular import calibration_join as joiner
from benchmarks.wrapped_angular import calibration_summary as summary
from benchmarks.wrapped_angular import calibration_trial as runner
from benchmarks.wrapped_angular.calibration_design import EARTH, LATITUDE, MODES, PROBE_POWER
from benchmarks.wrapped_angular.calibration_inputs import read
from benchmarks.wrapped_angular.calibration_runs import STUDY, digest, draw_summary, survey_hash


MODE = MODES[1]
NAME = "single-72437-inspected"
RECEIPT = f"{MODE}/{NAME}.json"
ARRAYS = f"{MODE}/{NAME}.npz"


def fixture(root):
    """One provisional fit with a fake interval and an intentionally failed screen."""
    folder = root/MODE
    folder.mkdir(parents=True)
    with ZipFile(STUDY/"historical"/(MODE+".zip")) as archive:
        (folder/"engine.json").write_bytes(archive.read("engine.json"))
    samples, xy, _ = read(STUDY/"synthetic"/"inputs.npz")
    data, = [data for name, *_info, data in samples if name == NAME]
    draws = np.ones((2, 1024))
    maps = np.broadcast_to(np.array([-1., 0., 1.])[:, None], (3, len(xy)))
    np.savez_compressed(root/ARRAYS, draws=draws, log_cm=maps)
    identity = dict(engine_sha256=digest(folder/"engine.json"), survey_sha256=survey_hash(data),
                    latitude=LATITUDE, transport=MODE,
                    probe_sha256=sha256(np.asarray(xy, dtype="<f8").tobytes()).hexdigest())
    fit = dict(screen_retained=.9, min_relative_ess=1., max_ep_residual=0.,
               log_evidence_scramble_range=0., passed=False)
    q = [1., 1., 1.]
    steps = [dict(regional_draws_per_population=n, quantiles_km3=q,
                  population_quantiles_km3=[q, q], split_relative_difference=[0.]*3,
                  maximum_field_quadrature_relative_difference=0.,
                  sample_refinement=None if n == 256 else [0.]*3) for n in (256, 1024)]
    joint = dict(probabilities=[.025, .5, .975], refinement=steps, quantiles_km3=q, passed=True)
    trial = dict(identity=identity, mode=MODE, sites=len(data.xy), upper=int(data.censored.sum()),
                 minima=int(data.reported_minimum.sum()), max_radius_km=float(EARTH.rho(data.xy).max()),
                 fit_checks=fit, map_passed=True, map_error=[0.]*3, volumes_km3=q, beyond_survey_km3=0.,
                 joint_volume=joint, passed=False, tail=draw_summary(draws), archive_sha256=digest(root/ARRAYS))
    (root/RECEIPT).write_bytes(fmt.canonical(trial))


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    folder = tmp_path_factory.mktemp("trusted")
    source, target = folder/"worker", folder/"private.zip"
    fixture(source)
    status = transfer.pack(source, target)
    assert status == dict(verified=1, sha256=digest(target))
    return source, target, status


def rebuild(path, archive, alter):
    with ZipFile(archive) as source:
        files = {name: source.read(name) for name in source.namelist()}
    alter(files)
    with ZipFile(path, "w") as output:
        for key, value in files.items():
            output.writestr(fmt.member(key), value)
    return digest(path)


def test_verified_warning_round_trip_and_immutable_destination(package, tmp_path):
    source, archive, status = package
    fresh = tmp_path/"restored"
    report = transfer.restore(archive, status["sha256"], fresh)
    assert report == status and not (fresh/".INCOMPLETE").exists()
    assert {path.relative_to(source): digest(path) for path in source.rglob("*") if path.is_file()} == {
        path.relative_to(fresh): digest(path) for path in fresh.rglob("*") if path.is_file()}
    assert sum(c["warning"] for c in transfer.progress(fresh).values()) == 1
    original = tmp_path/"same.zip"
    assert transfer.pack(fresh, original) == status
    assert original.read_bytes() == archive.read_bytes()
    chained = tmp_path/"next.zip"
    updated = transfer.pack(fresh, chained, status["sha256"])
    assert updated["sha256"] != status["sha256"]
    with ZipFile(chained) as members:
        assert json.loads(members.read(fmt.HEADER))["parent_sha256"] == status["sha256"]
    with pytest.raises(FileExistsError):
        transfer.pack(fresh, original)
    with pytest.raises(FileExistsError):
        transfer.restore(archive, status["sha256"], fresh)
    with pytest.raises(ValueError, match="outside"):
        transfer.pack(fresh, fresh/"extra.zip")
    wrong = tmp_path/"wrong"
    with pytest.raises(ValueError, match="trusted digest"):
        transfer.restore(archive, "0"*64, wrong)
    assert not wrong.exists()


@pytest.mark.parametrize("bad", ("../outside", "/absolute", "folder\\member", "./manifest.json",
                                 "extra.json", "local-direction/unregistered.json"))
def test_no_extraction_from_extra_or_escaping_members(package, tmp_path, bad):
    _, archive, _ = package
    path, target = tmp_path/"altered.zip", tmp_path/"restore"
    checksum = rebuild(path, archive, lambda files: files.update({bad: b"private"}))
    with pytest.raises(ValueError):
        transfer.restore(path, checksum, target)
    assert not target.exists() and not (tmp_path/"outside").exists()


def test_member_bytes_are_bound_even_with_a_fresh_outer_digest(package, tmp_path):
    _, archive, _ = package
    path, target = tmp_path/"bad.zip", tmp_path/"restore"
    checksum = rebuild(path, archive, lambda files: files.update({RECEIPT: b"{}"}))
    with pytest.raises(ValueError, match="Damaged"):
        transfer.restore(path, checksum, target)
    assert not target.exists()


def test_bad_numerical_receipt_is_never_released(package, tmp_path):
    _, archive, _ = package
    path, target = tmp_path/"bad.zip", tmp_path/"restore"

    def alter(files):
        row = json.loads(files[RECEIPT])
        row["passed"] = True
        files[RECEIPT] = fmt.canonical(row)
        header = json.loads(files[fmt.HEADER])
        header["files"][RECEIPT] = fmt.record(files[RECEIPT])
        files[fmt.HEADER] = fmt.canonical(header)

    checksum = rebuild(path, archive, alter)
    with pytest.raises(ValueError, match="Failed prospective receipt"):
        transfer.restore(path, checksum, target)
    assert [child.name for child in target.iterdir()] == [".INCOMPLETE"]


def test_links_comments_and_duplicates_are_rejected(package, tmp_path):
    source, archive, status = package
    link = tmp_path/"link"
    link.symlink_to(source)
    with pytest.raises(FileExistsError):
        transfer.restore(archive, status["sha256"], link)
    with pytest.raises(ValueError):
        transfer.pack(link, tmp_path/"never.zip")
    root = tmp_path/"worker"
    (root/MODE).mkdir(parents=True)
    (root/RECEIPT).symlink_to(source/RECEIPT)
    with pytest.raises(ValueError):
        transfer.source_tree(root)
    with ZipFile(archive) as existing:
        names = existing.namelist()
        header = existing.read(fmt.HEADER)
    raw = tmp_path/"temporary.zip"
    with ZipFile(raw, "w") as output:
        info = fmt.member(fmt.HEADER)
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        output.writestr(info, header)
    with pytest.raises(ValueError):
        transfer.restore(raw, digest(raw), tmp_path/"unexpected")
    with pytest.raises(ValueError):
        fmt.inventory(names[1:]+[RECEIPT])
    with ZipFile(raw, "w") as output:
        output.writestr(fmt.member(fmt.HEADER), header)
        output.comment = b"unexpected"
    with pytest.raises(ValueError):
        transfer.restore(raw, digest(raw), tmp_path/"unexpected")
    assert not (tmp_path/"unexpected").exists()


def test_bounded_metadata_and_array_schema():
    for bad in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e9999}', b'[]'):
        with pytest.raises(ValueError):
            fmt.object_value(bad)
    for names in ((RECEIPT, ARRAYS), (f"{MODE}/engine.json", ARRAYS), (f"{MODE}/engine.json", RECEIPT)):
        with pytest.raises(ValueError):
            fmt.inventory(names)
    for cloud in (np.ones((1, 1024)), np.ones((2, 1024), dtype=np.int64), np.empty((2, 1024), object),
                  np.full((2, 1024), np.inf)):
        packet = BytesIO()
        np.savez_compressed(packet, draws=cloud, log_cm=np.zeros((3, 2*(1 << PROBE_POWER))))
        with pytest.raises(ValueError):
            fmt.packet(packet.getvalue())
    packet = BytesIO()
    np.savez_compressed(packet, draws=np.ones((2, 1024)), log_cm=np.zeros((3, 4)))
    with pytest.raises(ValueError):
        fmt.packet(packet.getvalue())
    with pytest.raises(ValueError):
        fmt.directory(BytesIO(b"malformed directory"*5), 2, fmt.MAX_PACKET)


def test_private_parent_required_on_both_sides(package, tmp_path):
    source, archive, status = package
    public = tmp_path/"shared"
    public.mkdir()
    public.chmod(0o755)
    with pytest.raises(ValueError, match="owner-only"):
        transfer.pack(source, public/"private.zip")
    with pytest.raises(ValueError, match="owner-only"):
        transfer.restore(archive, status["sha256"], public/"restore")
    assert not list(public.iterdir())


def test_corrupt_quantile_never_appears_in_cli_diagnostics(tmp_path, monkeypatch, capsys):
    source, out = tmp_path/"input", tmp_path/"unused"
    fixture(source)
    path = source/RECEIPT
    row = json.loads(path.read_text())
    row["joint_volume"]["quantiles_km3"][1] = 987654.
    path.write_bytes(fmt.canonical(row))
    # The unguarded API is still diagnostic on manufactured records.
    with pytest.raises(AssertionError, match="987654"):
        transfer.progress(source)
    for module, args in (
        (checkpoint, ["--run", source, "--next"]),
        (joiner, ["--inputs", source, "--output", out]),
        (summary, ["--bundle", source, "--release", out]),
        (transfer, ["pack", "--run", source, "--archive", out]),
    ):
        monkeypatch.setattr(sys, "argv", ["reader", *map(str, args)])
        with pytest.raises(SystemExit) as exc:
            module.main()
        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "Private checkpoint" in captured.err
        assert "987654" not in captured.err and "Traceback" not in captured.err
        assert "Missing identity" not in captured.err and not out.exists()


def test_restore_cli_failure_does_not_echo_json_payload(package, tmp_path, monkeypatch, capsys):
    _, archive, _ = package
    path, target = tmp_path/"bad.zip", tmp_path/"restore"
    digest = rebuild(path, archive, lambda files: files.update({fmt.HEADER: b'{"PRIVATE": NaN}'}))
    monkeypatch.setattr(sys, "argv", ["reader", "restore", "--archive", str(path),
                                    "--sha256", digest, "--output", str(target)])
    with pytest.raises(SystemExit):
        transfer.main()
    captured = capsys.readouterr()
    assert not target.exists() and captured.out == ""
    assert "Private checkpoint" in captured.err and "PRIVATE" not in captured.err


@pytest.mark.parametrize("stage", ("before", "after", "dangling"))
def test_interrupted_restore_rejected_before_any_receipt_access(package, tmp_path, monkeypatch, capsys, stage):
    _, archive, status = package
    root = tmp_path/"interrupted"
    marker = root/".INCOMPLETE"
    if stage == "dangling":
        root.mkdir()
        marker.symlink_to(tmp_path/"lost")
        assert not marker.exists() and marker.is_symlink()
    else:
        original = Path.unlink

        def stop_rename(path, destination):
            raise OSError("simulated interruption before rename")

        def stop_unlink(path, *args, **kwargs):
            if path == marker:
                raise OSError("simulated interruption after all renames")
            return original(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            if stage == "before":
                patch.setattr(Path, "rename", stop_rename)
            else:
                patch.setattr(Path, "unlink", stop_unlink)
            with pytest.raises(OSError, match="simulated interruption"):
                transfer.restore(archive, status["sha256"], root)
        assert marker.exists()
        assert (root/RECEIPT).exists() == (stage == "after")

    def forbidden(*args, **kwargs):
        pytest.fail("Attempted to start a fit or access records before rejecting the marker")

    monkeypatch.setattr(runner, "check_loaded", forbidden)
    monkeypatch.setattr(checkpoint, "read", forbidden)
    monkeypatch.setattr(joiner, "read", forbidden)
    destination = tmp_path/"unused"
    with pytest.raises(ValueError, match="Interrupted restore"):
        checkpoint.progress(root)
    with pytest.raises(ValueError, match="Interrupted restore"):
        checkpoint.progress(root, release=True)
    with pytest.raises(ValueError, match="Interrupted restore"):
        joiner.inventory([root])
    with pytest.raises(ValueError, match="Interrupted restore"):
        joiner.join([tmp_path/"other"], root)
    with pytest.raises(ValueError, match="Interrupted restore"):
        runner.experiment(root)
    for module, args in (
        (checkpoint, ["--run", root, "--next"]),
        (joiner, ["--inputs", root, "--output", destination]),
        (summary, ["--bundle", root, "--release", destination]),
        (runner, ["--output", root]),
        (transfer, ["pack", "--run", root, "--archive", destination]),
    ):
        monkeypatch.setattr(sys, "argv", ["reader", *map(str, args)])
        with pytest.raises(SystemExit) as exc:
            module.main()
        captured = capsys.readouterr()
        assert exc.value.code == 2 and captured.out == ""
        assert "Private checkpoint" in captured.err and "Traceback" not in captured.err
        assert not destination.exists()


def test_archive_digest_is_incremental_and_rewinds():
    class LimitedStream(BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 1024*1024
            return super().read(size)

    data = b"evidence"*300000
    stream = LimitedStream(data)
    stream.seek(200)
    assert transfer.archive_digest(stream) == sha256(data).hexdigest()
    assert stream.tell() == 0
