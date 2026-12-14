"""Check source-only decisions without forecasts, coordinates or measured values."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.wrapped_angular import calibration_campanian_sources as sources

LEDGER = (Path(__file__).resolve().parents[1]
          / "comparisons/wrapped-angular-covariance/calibration/campanian/records.csv")
IDENTITY = "55ba4d3e8b638e3d2c6f7f982193bb75d7794581b07745fa6502d19224638151"


def selected(code="P06-K14", kind="measurement", flag=""):
    return {"EvidenceID": code, "Kind": kind, "Reported_lower_limit_cm": flag}


def source(code="P06-K14", **changes):
    record = dict(id=code, accepted_id=code, basis="catalogue or prior audit",
                  review_group="inherited", reference="Excavation report")
    return {**record, **changes}


def test_only_measurements_without_minimum_flag():
    rows = [selected(), selected("B", "upper_limit"), selected("C", "interval"),
            selected("D", flag="unparsed")]
    assert sources.eligible(rows) == ["P06-K14"]
    assert sources.eligible([{**r, "Thickness": None, "Lon": object()} for r in rows]) == ["P06-K14"]


def test_decisions_use_metadata_only():
    fields = ("longitude", "latitude", "source_value_cm", "prior_value_cm", "decision",
              "bearing_deg", "shift_km", "vent_km", "nearest_km", "source_class", "fold", "cdf")
    record = source(**{f: object() for f in fields})
    assert sources.decisions(["P06-K14"], [record]) == sources.decisions(["P06-K14"], [source()])


def test_alias_has_no_vote_or_citation_link():
    alias = source("alias", accepted_id="P06-K14", reference="https://doi.org/10.1000/from.alias")
    second = source("F13-URL", reference=alias["reference"])
    result = sources.decisions(["P06-K14", "F13-URL"], [alias, source(), second])
    assert [r["aliases"] for r in result] == ["", "alias"]
    assert [r["doi_cluster"] for r in result] == ["F13-URL", "P06-K14"]
    with pytest.raises(ValueError, match="primary"):
        sources.decisions(["alias"], [alias, source()])


@pytest.mark.parametrize("codes, audit", [
    ([], [source()]), (["P06-K14"]*2, [source()]), (["P06-K14"], [source(), source()]),
    (["P06-K14"], [source(accepted_id="other")]), (["P06-K14"], [source(basis="compiler only")]),
    (["unknown"], [source("unknown")]),
])
def test_bad_joins_stop(codes, audit):
    with pytest.raises(ValueError):
        sources.decisions(codes, audit)


def test_normalization_and_transitive_citation_ties():
    tokens = sources.doi_tokens("HTTPS://doi.org/10.1000/B). | http://doi.org/10.1000/a, "
                                "https://doi.org/10.1000/b|other DOI 10.1000/C")
    assert tokens == ("10.1000/a", "10.1000/b")
    links = {"E": tokens[:1], "D": tokens[1:], "C": (), "B": tokens, "A": ()}
    expected = dict(A="A", B="B", C="C", D="B", E="B")
    assert sources.components(links) == sources.components(dict(reversed(links.items()))) == expected


def test_historical_manifest_is_complete_and_rebuildable_from_allowed_fields():
    raw = LEDGER.read_bytes()
    assert sha256(raw).hexdigest() == IDENTITY
    rows = list(csv.DictReader(raw.decode().splitlines()))
    assert len(rows) == 142
    assert {r["evidence_id"] for r in rows if r["trace"] == "named" and r["site_bed"] == "0"} == {
        "T1-LGdM", "T1-MONTEN", "OH-JO2004", "P06-K14", "AEG-KC13",
    }
    assert Counter(r["setting"] for r in rows) == {
        "unknown": 78, "offshore": 50, "lake": 9, "other-core": 1, "land": 3, "shelter": 1,
    }
    assert [r["evidence_id"] for r in rows if r["setting"] == "land" and r["site_bed"] == "1"] == [
        "F13-URL", "P06-B5",
    ]
    assert sorted(Counter(r["doi_cluster"] for r in rows).values()) == [1]*8+[2, 2, 3, 13, 114]
    codes = [r["evidence_id"] for r in reversed(rows)]
    audit = [source(r["evidence_id"], review_group=r["review_group"], basis=r["basis"],
                    reference=" ".join("https://doi.org/"+s for s in r["dois"].split("|") if s))
             for r in reversed(rows)]
    audit += [source(k, accepted_id=v) for k, v in sources.EXPECTED_ALIASES.items()]
    assert sources.manifest(sources.decisions(codes, audit)) == raw


def test_unrecognized_snapshot_rejected(tmp_path):
    path = tmp_path / sources.FITTING
    path.parent.mkdir(parents=True)
    path.write_text("unreviewed")
    with pytest.raises(ValueError, match=sources.REVISION):
        sources.read_table(tmp_path, sources.FITTING)
