"""Exercise recovery of bounded replication units without running the field study."""

from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular import volume_replication as rep


def trial(n):
    z = np.zeros(n)
    flags = np.zeros(n, bool)
    return dict(
        id=np.zeros(n, int),
        a=z,
        offset=z.copy(),
        d2=z + 1,
        coarse=z.copy(),
        fine=z.copy(),
        final=z.copy(),
        selected=flags,
        failed=flags.copy(),
    )


def test_archive_rejects_incorrect_identity_and_corruptions(tmp_path):
    stream = rep.stream_path(tmp_path, 1, 1, 3)
    draw = trial(rep.N)
    np.savez_compressed(stream, **draw)
    meta = dict(
        sha256=sha256(stream.read_bytes()).hexdigest(),
        seed=[rep.SEED, 3, 1, 1, 3],
        size=rep.N,
        input=rep.CASES[1][3],
        width=119,
        distinct=1,
    )

    def check(**change):
        stream.with_suffix(".json").write_text(json.dumps({**meta, **change}))
        return rep.read_stream(tmp_path, 1, 1, 3)

    fields, info = check()
    assert set(fields) == set(draw) and info == meta
    for change in (
        dict(seed=[rep.SEED, 1, 1, 3]),
        dict(sha256=""),
        dict(size=rep.N - 1),
        dict(width=120),
        dict(input=rep.CASES[0][3]),
        dict(distinct=2),
    ):
        with pytest.raises(ValueError):
            check(**change)
    draw["final"][27] += 1.0
    np.savez_compressed(stream, **draw)
    with pytest.raises(ValueError, match="refinement"):
        check(sha256=sha256(stream.read_bytes()).hexdigest())


def test_replay_seed_and_plateau():
    cdf = np.array([0.0, 0.5, 0.5, 1.0])
    ids, _ = rep.new_stream(cdf, 2, 1, 0, 1)
    assert set(ids) == {1, 3}
    rep.check_ids(cdf, ids, 1, 0, 1)
    with pytest.raises(ArithmeticError):
        rep.check_ids(cdf, ids, 1, 0, 3)
    ids[2] = 2
    with pytest.raises(ArithmeticError):
        rep.check_ids(cdf, ids, 1, 0, 1)


def test_single_unit_resume_orphan_and_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "N", 12)
    table = np.full(225792, -np.inf)
    table[0] = 0.0
    design = SimpleNamespace(
        analyse=lambda: ({"flat": table}, {"controlled": True}),
        features={1: np.ones((1, 3))},
        simulate=lambda ids, normals: trial(len(ids)),
    )
    monkeypatch.setattr(rep, "geometry", lambda i, j: design)
    monkeypatch.setattr(rep, "integrate_samples", lambda design, ids, fields: fields)
    monkeypatch.setattr(
        rep,
        "read",
        lambda *a: (
            trial(4 * rep.sample(np.ones(1), 1, 0, 0, 0)[0].size),
            {"exact": {"flat": {"log_evidence": 0.0}}},
        ),
    )
    # Supplying zero mass on unneeded labels is harmless for this synthetic CDF.
    monkeypatch.setattr(rep, "inversion", lambda x: (np.ones(len(x)), {"count": 0}))

    def run(verify=False):
        rep.run(0, 0, tmp_path, tmp_path, verify, stream=2)

    orphan = rep.stream_path(tmp_path, 0, 0, 2)
    with pytest.raises(FileNotFoundError):
        run(True)
    assert not list(tmp_path.iterdir())
    run()
    expected = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert len(expected) == 2 and orphan.name in expected
    design.simulate = lambda *a: pytest.fail("Do not redraw a completed unit")
    run()
    run(True)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == expected
    receipt = orphan.with_suffix(".json")
    receipt.write_text(json.dumps({**json.loads(receipt.read_text()), "checks": {}}))
    with pytest.raises(ValueError, match="diagnostics"):
        run()
    receipt.rename(tmp_path / "partial")
    with pytest.raises(ValueError, match="Unpaired"):
        run()
    assert expected[orphan.name] == orphan.read_bytes()


@pytest.mark.parametrize(
    "opts",
    [
        ["--stream", "1"],
        ["--conditionals"],
        ["--conditionals", "--verify", "--check-only"],
        ["--check-only", "--only", "enco-local-direction"],
        ["--only", "pollena-local-direction", "--stream", "4"],
    ],
)
def test_selector_mistake_does_not_start_work(tmp_path, monkeypatch, opts):
    folder = tmp_path / "missing"
    monkeypatch.setattr(sys, "argv", ["test", "--output", str(folder), *opts])
    with pytest.raises(SystemExit) as e:
        rep.main()
    assert e.value.code == 2 and not folder.exists()


def test_conditional_replay_uses_regenerated_gaussian_values(monkeypatch):
    monkeypatch.setattr(rep, "N", 13)
    cdf = np.array([0.2, 0.4, 1.0])

    def simulate(ids, z):
        return dict(a=z[:, 0] + ids, d2=z[:, 1] ** 2, offset=0.2 * ids)

    model = SimpleNamespace(simulate=simulate)
    labels, z = rep.new_stream(cdf, 2, 0, 0, 2)
    archive = dict(id=labels, **simulate(labels, z))
    rep.check_conditionals(model, archive, cdf, 2, 0, 0, 2)
    for key in ("a", "d2", "offset"):
        changed = dict(archive)
        changed[key] = np.nextafter(changed[key], np.inf)
        with pytest.raises(AssertionError, match=key):
            rep.check_conditionals(model, changed, cdf, 2, 0, 0, 2)
