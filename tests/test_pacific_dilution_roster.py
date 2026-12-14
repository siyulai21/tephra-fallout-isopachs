"""Only the source lock and old mask membership. No new posterior queries."""
from collections import Counter

from benchmarks import pacific_dilution_roster as source


def test_training_packets_and_prior_disk_masks():
    digest = "759482a9a3ac5b9327a3ffe61f186db3a30467e5213a5d73ca8e841cbae73690"
    frozen = source.rows(source.checked(source.STUDY/"packets.csv", digest))
    survey, masks = source.check_masks()
    assert [r["slug"] for r in frozen] == [s["slug"] for s in survey["surveys"]]
    assert sum(int(r["n_complete"]) for r in frozen) == 4231
    assert sum(int(r["retained"]) for r in frozen) == 246328
    assert len({r["engine_sha256"] for r in frozen}) == 8
    assert Counter(r["mode"] for r in frozen) == {"crosswind-polar":26, "local-direction":5}
    for record, meta in zip(frozen, survey["surveys"], strict=True):
        mask = masks[meta["slug"]]
        for k in ("unit", "status", "targets", "n_train"):
            assert record[k] == mask[k]
        assert record["groups"] == mask["measured_groups"]
        assert record["measured"] == mask["measurement"]
        assert record["input_sha256"] == survey["source_sha256"][meta["fitting"]]
        assert all(len(bytes.fromhex(record[k+"_sha256"])) == 32 for k in ("report", "posterior", "earth"))
    assert len({r["unit"] for r in frozen if r["unit"]}) == 11
    assert sum(int(r["targets"]) for r in frozen) == 183
    assert sum(int(r["measured"]) for r in frozen) == 157
