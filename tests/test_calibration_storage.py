"""Interruptions with fictional predictions. No new prospective scores or real fits."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_checkpoint as checkpoint
from benchmarks.wrapped_angular import calibration_footprints as maps
from benchmarks.wrapped_angular import calibration_join as joiner
from benchmarks.wrapped_angular import calibration_replay as replay
from benchmarks.wrapped_angular import calibration_runs as original
from benchmarks.wrapped_angular import calibration_storage as storage
from benchmarks.wrapped_angular import calibration_summary as summary
from benchmarks.wrapped_angular import calibration_trial as trial
from benchmarks.wrapped_angular.calibration_design import MODES

MODE = MODES[1]
NAME = "single-72437-inspected"


def identity(path):
    return path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes()


@pytest.fixture
def job(monkeypatch, tmp_path):
    monkeypatch.setattr(original, "version_record", lambda mode: {"transport": mode})
    monkeypatch.setattr(original, "survey_hash", lambda data: data)
    monkeypatch.setattr(original, "estimate", lambda *_: ({"passed": False}, {"fake": np.ones(2)}))
    folder = tmp_path / MODE
    engine = storage.setup_run(folder, MODE)
    return folder, NAME, "test-survey", 0.0, MODE, engine


def test_interleaved_engine_registration(tmp_path, monkeypatch):
    folder = tmp_path / MODE
    both = Barrier(2, timeout=10)
    install = storage.publish

    def simultaneous(path, target):
        both.wait()
        install(path, target)

    monkeypatch.setattr(original, "version_record", lambda mode: {"transport": mode})
    with monkeypatch.context() as patch, ThreadPoolExecutor(2) as workers:
        patch.setattr(storage, "publish", simultaneous)
        hashes = list(workers.map(lambda _: storage.setup_run(folder, MODE), range(2)))
    engine = folder / "engine.json"
    before = identity(engine)
    assert hashes == [original.digest(engine)] * 2
    assert list(folder.iterdir()) == [engine]
    with pytest.raises(ValueError, match="Different engine"):
        storage.setup_run(folder, MODES[0])
    assert identity(engine) == before


def test_overlapping_runner_claims_before_estimating_and_resumes_once(job, monkeypatch):
    folder, name, data, latitude, mode, engine = job
    estimating, proceed = Event(), Event()
    calls = []
    estimate = original.estimate

    def delayed(*args):
        calls.append(args)
        estimating.set()
        assert proceed.wait(10)
        return estimate(*args)

    monkeypatch.setattr(original, "estimate", delayed)
    with ThreadPoolExecutor(1) as worker:
        result = worker.submit(storage.run_once, *job)
        try:
            assert estimating.wait(10)
            assert checkpoint.inspect(folder, mode, name, data, None, engine) == "partial"
            assert (folder / f"{name}.npz").stat().st_size == 0
            with pytest.raises(FileExistsError):
                storage.run_once(*job)
        finally:
            proceed.set()
    before = {p: identity(p) for p in folder.iterdir()}
    assert not result.result()["passed"]
    assert storage.run_once(*job) == result.result()
    for changed in (
        ("new", latitude, mode, engine),
        (data, latitude + 1, mode, engine),
        (data, latitude, mode, "other"),
    ):
        with pytest.raises(ValueError):
            storage.run_once(folder, name, *changed)
    assert len(calls) == 1 and before == {p: identity(p) for p in folder.iterdir()}


@pytest.mark.parametrize("step", ["estimate", "staged_json", "copy", "publish", "competing_marker"])
def test_interrupted_fit_keeps_its_reservation(job, monkeypatch, step):
    folder, name, *_ = job
    archive, receipt = folder / f"{name}.npz", folder / f"{name}.json"

    def stop(*args):
        if step == "copy":
            args[1].write(b"unfinished")
        if step == "publish":
            assert archive.read_bytes() == (args[0].parent / archive.name).read_bytes()
        if step == "competing_marker":
            receipt.write_bytes(b"somebody else's receipt")
            return publish(*args)
        raise InterruptedError("Stop")

    publish = storage.publish
    with monkeypatch.context() as patch:
        owner, operation = {
            "estimate": (original, "estimate"),
            "staged_json": (original, "write_json"),
            "copy": (storage, "copyfileobj"),
            "publish": (storage, "publish"),
            "competing_marker": (storage, "publish"),
        }[step]
        patch.setattr(owner, operation, stop)
        with pytest.raises((InterruptedError, FileExistsError)):
            storage.run_once(*job)
    before = identity(archive)
    if step != "competing_marker":
        assert not receipt.exists()
        with pytest.raises(FileExistsError):
            storage.run_once(*job)
    else:
        with pytest.raises(ValueError):
            storage.run_once(*job)
        assert receipt.read_bytes() == b"somebody else's receipt"
    assert before == identity(archive)


@pytest.mark.parametrize("suffix", ["json", "npz", "dangling", "receipt_only", "changed"])
def test_inconsistent_pairs_are_never_overwritten(job, monkeypatch, suffix):
    folder, name, data, _, mode, engine = job
    archive, receipt = folder / f"{name}.npz", folder / f"{name}.json"
    if suffix == "changed":
        storage.run_once(*job)
        archive.write_bytes(b"damaged")
    elif suffix == "receipt_only":
        receipt.write_bytes(b"{}")
    else:
        target = folder.parent / "other"
        if suffix != "dangling":
            target.write_bytes(b"do not replace")
        link = receipt if suffix == "json" else archive
        link.symlink_to(target)
        with pytest.raises(ValueError, match="regular"):
            checkpoint.inspect(folder, mode, name, data, None, engine)
        with pytest.raises(ValueError, match="regular"):
            joiner.install(folder / "engine.json", link, engine)
    monkeypatch.setattr(original, "estimate", lambda *_: pytest.fail("Recomputed an occupied identity"))
    with pytest.raises((FileExistsError, ValueError)):
        storage.run_once(*job)
    if suffix == "receipt_only":
        assert not archive.exists() and receipt.read_bytes() == b"{}"
    elif suffix == "changed":
        assert archive.read_bytes() == b"damaged"
    else:
        assert link.is_symlink() and (not target.exists() or target.read_bytes() == b"do not replace")


def test_map_partial_and_completed_paths(job, monkeypatch):
    folder, name, *_ = job
    root = folder.parent
    archive = folder / f"{name}.map.npz"
    monkeypatch.setattr(maps, "check_historical", lambda _, modes: modes)
    monkeypatch.setattr(maps, "inputs", lambda: [(name, SimpleNamespace(row_ids=np.array([1])))])
    monkeypatch.setattr(maps, "locations", lambda _: np.zeros((1, 2)))
    monkeypatch.setattr(maps, "survey_hash", lambda _: "survey")
    monkeypatch.setattr(maps, "numerical_checks", lambda _: {"passed": True})
    deposit = SimpleNamespace(quantiles=lambda *_: np.zeros((3, 1)))
    monkeypatch.setattr(maps, "fit", lambda *_a, **_k: (deposit, None, None, {"training_rows": [1]}))
    maps.refit(root, [MODE])
    before = identity(archive)
    monkeypatch.setattr(maps, "fit", lambda *_a, **_k: pytest.fail("Reused an occupied path"))
    maps.refit(root, [MODE])
    assert identity(archive) == before
    other = root / "stranded" / MODE
    storage.setup_run(other, MODE)
    partial = other / archive.name
    partial.write_bytes(b"interrupted map")
    with pytest.raises(FileExistsError):
        maps.refit(other.parent, [MODE])
    assert partial.read_bytes() == b"interrupted map"


def test_trial_cli_protects_exceptions_and_reports_only_success(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["trial", "--output", str(tmp_path)])

    def interrupted(*_):
        print("PRIVATE")
        print("PRIVATE", file=sys.stderr)
        raise AssertionError("PRIVATE")

    monkeypatch.setattr(trial, "experiment", interrupted)
    with pytest.raises(SystemExit) as exc:
        trial.main()
    output = capsys.readouterr()
    assert exc.value.code == 2 and not output.out
    assert "Private checkpoint" in output.err and "PRIVATE" not in output.err
    monkeypatch.setattr(trial, "experiment", lambda *_: print("PRIVATE"))
    trial.main()
    output = capsys.readouterr()
    assert "finished" in output.out and "PRIVATE" not in output.out and not output.err


def test_no_implicit_or_occupied_release(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["summary", "--bundle", str(tmp_path)])
    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(summary, "tables", lambda *args: calls.append(args))
        with pytest.raises(SystemExit):
            summary.main()
        assert calls == []
        patch.setattr(sys, "argv", ["summary", "--verify"])
        summary.main()
        assert calls == [(summary.STUDY / "synthetic", None)]
    saved = tmp_path / "trials.csv"
    saved.write_bytes(b"previous")
    monkeypatch.setattr(summary, "require_complete", lambda *_a, **_k: None)
    with pytest.raises(ValueError, match="contents"):
        summary.tables(tmp_path, source=tmp_path / "worker")
    assert identity(saved)[2] == b"previous" and list(tmp_path.iterdir()) == [saved]


@pytest.mark.parametrize("failure", ["building", "installation", "collision", "marker", "damaged_input"])
def test_interrupted_release_remains_ineligible(tmp_path, monkeypatch, failure):
    root = tmp_path / "release"
    root.mkdir()
    existing = root / "inputs.npz"
    existing.write_bytes(b"frozen")
    before = identity(existing)
    marker = root / ".INCOMPLETE"
    publish, unlink = storage.publish, Path.unlink

    def stop(path, target):
        if target.name == "b.csv":
            if failure == "installation":
                raise InterruptedError
            if failure == "collision":
                target.write_bytes(b"other")
        publish(path, target)

    def keep(path, *args, **kwargs):
        if failure == "marker" and path == marker:
            raise InterruptedError
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(storage, "publish", stop)
    monkeypatch.setattr(Path, "unlink", keep)
    with pytest.raises((ValueError, InterruptedError, FileExistsError)):
        with storage.release_files(root, {"inputs.npz", "a.csv", "b.csv"}, optional={"inputs.npz"}) as stage:
            assert marker.exists() and (stage / existing.name).read_bytes() == b"frozen"
            with pytest.raises(ValueError, match="Interrupted"):
                with storage.release_files(root, set()):
                    pytest.fail("Allowed a second publisher")
            if failure == "building":
                raise InterruptedError
            if failure == "damaged_input":
                (stage / existing.name).write_bytes(b"changed")
            (stage / "a.csv").write_bytes(b"first")
            (stage / "b.csv").write_bytes(b"second")
    assert marker.exists() and identity(existing) == before
    if failure == "collision":
        assert (root / "b.csv").read_bytes() == b"other"
    if failure == "marker":
        assert (root / "a.csv").read_bytes() == b"first" and (root / "b.csv").read_bytes() == b"second"
    for operation in (checkpoint.progress, summary.tables, maps.table, replay.historical_table):
        with pytest.raises(ValueError, match="Interrupted"):
            operation(root)


def test_release_adds_only_checked_files_and_rejects_links(tmp_path):
    original = tmp_path / "volume.zip"
    original.write_bytes(b"volume")
    before = identity(original)
    expected = {"volume.zip", "map.zip"}
    with storage.release_files(tmp_path, expected, required={"volume.zip"}) as stage:
        (stage / "map.zip").write_bytes(b"map")
    assert identity(original) == before and (tmp_path / "map.zip").read_bytes() == b"map"
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "inputs.npz").symlink_to(original)
    with pytest.raises(ValueError, match="regular"):
        with storage.release_files(linked, {"inputs.npz"}, optional={"inputs.npz"}):
            pytest.fail("Followed input link")
    assert identity(original) == before and not (linked / ".INCOMPLETE").exists()


@pytest.mark.parametrize("modes", [(), (MODE, MODE), (MODES[0], MODES[0]), ("unknown",)])
@pytest.mark.parametrize("operation", [replay.historical_table, maps.table])
def test_invalid_mode_lists_never_count_twice_or_claim_a_release(tmp_path, operation, modes):
    destination = tmp_path / "archive"
    for worker in (None, tmp_path):
        with pytest.raises(ValueError, match="Invalid historical modes"):
            operation(destination, worker, modes)
    assert not destination.exists()


def test_publisher_cannot_invalidate_release_before_claim(tmp_path, monkeypatch):
    # Competing publisher arrives between inventory and marker creation.
    real_open = Path.open
    marker = tmp_path / ".INCOMPLETE"
    arrivals = []

    def pause(path, *args, **kwargs):
        if path == marker and not arrivals:
            arrivals.append(path)
            with pytest.raises(BlockingIOError):
                with storage.release_files(tmp_path, {"table.csv"}):
                    pytest.fail("Publisher passed an active directory lock")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", pause)
    with storage.release_files(tmp_path, {"table.csv"}) as stage:
        (stage / "table.csv").write_bytes(b"done")
    assert arrivals == [marker]
    with pytest.raises(ValueError, match="contents"):
        with storage.release_files(tmp_path, {"table.csv"}):
            pytest.fail("Reclaimed an existing table")
    assert not marker.exists() and (tmp_path / "table.csv").read_bytes() == b"done"


def test_join_retry_after_mkdir_and_missing_engine_with_stranded_task(tmp_path, monkeypatch):
    from zipfile import ZipFile

    worker, joined = tmp_path / "worker", tmp_path / "combined"
    engine = worker / MODE / "engine.json"
    engine.parent.mkdir(parents=True)
    with ZipFile(original.STUDY / "historical" / f"{MODE}.zip") as archive:
        engine.write_bytes(archive.read("engine.json"))
    before = identity(engine)

    def interrupt(*args):
        raise InterruptedError("Before linking engine")

    with monkeypatch.context() as patch:
        patch.setattr(joiner, "install", interrupt)
        with pytest.raises(InterruptedError):
            joiner.join([worker], joined)
    assert list((joined / MODE).iterdir()) == []
    groups = joiner.join([worker], joined)
    assert sum(row["pending"] for row in groups.values()) == 252
    assert identity(engine) == before and (joined / MODE / "engine.json").read_bytes() == before[2]
    orphan = tmp_path / "bad" / MODE / f"{NAME}.npz"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="Missing engine"):
        joiner.inventory([worker, orphan.parent.parent])
    assert orphan.read_bytes() == b"incomplete" and identity(engine) == before


def test_historical_screen_does_not_replace_an_existing_file(tmp_path, monkeypatch):
    from benchmarks.wrapped_angular import known

    monkeypatch.setattr(replay, "check_loaded", lambda *_: None)
    monkeypatch.setattr(replay, "inputs", lambda: [("fake", None)])
    monkeypatch.setattr(known, "run", lambda *_: replay.pd.DataFrame({"fake": [1]}))
    replay.repeat_screen(tmp_path)
    path = tmp_path / "small-draw.csv"
    before = identity(path)
    assert before[2] == b"fake\n1\n"
    monkeypatch.setattr(known, "run", lambda *_: pytest.fail("Recomputed the screen"))
    with pytest.raises(ValueError, match="Preserve"):
        replay.repeat_screen(tmp_path)
    assert identity(path) == before


def test_staged_inputs_rechecked_before_scoring(tmp_path, monkeypatch):
    source, release = tmp_path / "worker", tmp_path / "archive"
    source.mkdir()
    checks = []

    def inspect(path, *, release=False):
        checks.append(release)
        if release:
            assert all((path / f"{mode}.zip").exists() for mode in MODES)
            raise ValueError("Rejected staged bundle")
        assert source == path

    monkeypatch.setattr(summary, "require_complete", inspect)
    monkeypatch.setattr(summary, "freeze", lambda p: p.write_bytes(b"frozen"))
    monkeypatch.setattr(summary, "read", lambda _: ([], [], []))
    monkeypatch.setattr(summary, "bundle", lambda _folder, _names, p: p.write_bytes(b"incomplete"))
    monkeypatch.setattr(summary, "trial_results", lambda *_: pytest.fail("Scored an unverified bundle"))
    with pytest.raises(ValueError, match="Rejected staged"):
        summary.tables(release, source)
    assert checks == [False, True]
    assert [p.name for p in release.iterdir()] == [".INCOMPLETE"]
