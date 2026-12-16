"""Offline, synthetic checks for the director's row locator."""

from hashlib import sha256
import json
import os
import shutil
import subprocess
import sys

import pytest

from scripts import research_sites as sites


PREFIX = "data/audits/Example/event"
SOURCE = "data/inputs/study-reported.csv"
INPUT = "data/inputs/study-fitting.csv"
CASE = "invented-episode"
HEADER = "EvidenceID,Site,Lat,Lon,Thickness,Kind,Limit_cm,Pseudo"
SOURCE_ROWS = (
    'S-09,"Lac Bleu,\nupper",0,2,,lower_limit,10,no',
    "S-090,Monté Sur,1,2,3,measurement,,no",
    "S-19,Valley,2,1,,upper_limit,4,no",
    ",Control,2,3,,lower_limit,2,Yes",
)
REPORT = HEADER + "\n" + "\n".join(SOURCE_ROWS) + "\n"
FITTING = (
    HEADER
    + ",Reported_lower_limit_cm\n"
    + SOURCE_ROWS[0].replace(",,lower_limit,10,no", ",10,measurement,,no,10")
    + "\n"
    + "".join(s + ",\n" for s in SOURCE_ROWS[1:])
)
LEDGER = "EvidenceID,id,notes\nS-09,A,measured\nS-09,B,see S09\nC,S-09,other\n,D,cites S 09\nS-090,E,later\n"


def put(root, name, text):
    f = root / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(text.encode())
    return f


def meta(root, name, value):
    return put(root, name, json.dumps(value))


def example(root):
    record = dict(
        slug=CASE,
        file=INPUT[5:],
        reported_file=SOURCE[5:],
        audit=PREFIX[5:] + "/provenance.json",
        audit_case="principal",
    )
    registry = dict(datasets=[record], schema_version=1, observation_fitting_policy=dict(id=sites.POLICY))
    meta(root, sites.REGISTRY, registry)
    audit = dict(
        cases=dict(principal=dict(sha256=sha256(REPORT.encode()).hexdigest())),
        principal_limits=[dict(evidence_id="S-19", interpreted_upper_cm=4)],
    )
    meta(root, PREFIX + "/provenance.json", audit)
    put(root, SOURCE, REPORT)
    put(root, INPUT, FITTING)
    put(root, PREFIX + "/localities.csv", LEDGER)
    put(root, PREFIX + "/loading/sites.csv", "site_id,report\nS-09,Côte Sud\n")
    return registry, record, audit


def by_role(result):
    return {f["role"]: f for f in result["files"]}


def run(root, *args, ok=True):
    result = subprocess.run(
        [sys.executable, "-ISB", str(root / "scripts/research_sites.py"), *args],
        cwd=root.parent,
        env={**os.environ, "PYTHONPATH": "/unavailable"},
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == (0 if ok else 2), result.stderr
    return result.stdout if ok else result.stderr


@pytest.fixture
def cli(tmp_path):
    example(tmp_path)
    (tmp_path / "scripts").mkdir()
    for name in ("research_sites.py", "research_brief.py"):
        shutil.copyfile(sites.ROOT / "scripts" / name, tmp_path / "scripts" / name)
    return tmp_path


def test_multiline_physical_rows_duplicate_and_missing_keys(tmp_path):
    example(tmp_path)
    record = sites.locate(tmp_path, CASE, exact="S-09")
    table = by_role(record)
    assert table["reported"]["sha256"] == sha256(REPORT.encode()).hexdigest()
    assert record["checks"] == dict(
        source="reported",
        audit_case="principal",
        principal_limits=1,
        fitting_hash=False,
        fitting_from_report=True,
        scientific_validation=False,
    )
    first = dict(record=2, first_line=2, last_line=3, columns=["EvidenceID"], pseudo=False)
    for name in ("reported", "input"):
        assert table[name]["hits"] == [first]
        assert table[name]["rows"] == 4 and table[name]["pseudo_rows"] == 1
        assert table[name]["ids"]["EvidenceID"] == dict(blank=1, repeated=0)
    ledger = table["localities.csv"]
    assert not ledger["registered"] and table["reported"]["registered"]
    assert ledger["ids"] == dict(EvidenceID=dict(blank=1, repeated=1), id=dict(blank=0, repeated=0))
    assert [r["record"] for r in ledger["hits"]] == [2, 3, 4]
    assert ledger["hits"][-1]["columns"] == ["id"]
    assert not table["sites.csv"]["present"] and not table["loading/sites.csv"]["searched"]


def test_exact_identifiers_differ_from_free_text(cli):
    cmd = ("--case", CASE)
    assert run(cli, "--list") == CASE + "\n"
    info = json.loads(run(cli, *cmd, "--id", "S-09", "--json"))
    assert info == sites.locate(cli, CASE, exact="S-09")
    assert info["query"] == "S-09" and info["mode"] == "id"
    text = run(cli, *cmd, "--id", "S-09")
    assert "No primary ID column recognized" in text
    assert "Lac Bleu" not in text and "S-090" not in text
    assert "record 2   lines 2-3" in text
    for other in ("S-9", "s-09", "S09", " S-09 "):
        assert not any(t.get("hits") for t in sites.locate(cli, CASE, exact=other)["files"])
    for q in ("S-09", "s 09", "s09"):
        table = by_role(sites.locate(cli, CASE, phrase=q))
        assert len(table["reported"]["hits"]) == 1
        assert [v["record"] for v in table["localities.csv"]["hits"]] == [2, 3, 4, 5]
        assert table["localities.csv"]["hits"][-1]["columns"] == ["notes"]
        assert table["loading/sites.csv"]["hits"][0]["columns"] == ["site_id"]
    assert "lines 2-3" in run(cli, *cmd, "--find", "bleu upper")
    assert "record 3   lines 4" in run(cli, *cmd, "--find", "MONTE SUR")
    assert "pseudo" in run(cli, *cmd, "--find", "Control")


def test_files_and_registered_only_have_narrow_scope(cli):
    path = cli / PREFIX / "localities.csv"
    path.write_bytes(b"\0")
    info = json.loads(run(cli, "--case", CASE, "--files", "--json"))
    assert by_role(info)["localities.csv"]["present"]
    assert "checks" not in info
    assert "audit" in by_role(info)
    assert "binary content" in run(cli, "--case", CASE, "--find", "x", ok=False)
    subset = json.loads(run(cli, "--case", CASE, "--find", "x", "--registered-only", "--json"))
    assert set(by_role(subset)) == {"reported", "input", "audit"}
    (cli / SOURCE).unlink()
    assert not by_role(sites.locate(cli, CASE))["reported"]["present"]
    assert "Missing registered" in run(cli, "--case", CASE, "--id", "A", ok=False)
    assert run(cli, "--list") == CASE + "\n"
    assert "Unknown case" in run(cli, "--case", "../missing", "--files", ok=False)
    assert "Choose --files" in run(cli, "--case", CASE, ok=False)
    assert "Use a case" in run(cli, "--list", "--files", ok=False)


def test_unregistered_ledger_does_not_set_membership(tmp_path):
    _, _, audit = example(tmp_path)
    put(tmp_path, PREFIX + "/localities.csv", "id,accepted_id\nextra,S-09\n")
    r = by_role(sites.locate(tmp_path, CASE, exact="extra"))
    assert r["localities.csv"]["hits"] and not r["input"]["hits"]
    assert not by_role(sites.locate(tmp_path, CASE, exact="S-09"))["localities.csv"]["hits"]
    assert by_role(sites.locate(tmp_path, CASE, phrase="S-09"))["localities.csv"]["hits"][0]["columns"] == [
        "accepted_id"
    ]
    audit["fitting_sha256"] = "a" * 64
    meta(tmp_path, PREFIX + "/provenance.json", audit)
    with pytest.raises(ValueError, match="fitting hash"):
        sites.locate(tmp_path, CASE, exact="extra")


@pytest.mark.parametrize(
    "edit,fragment",
    [
        ("bom", "Noncanonical"),
        ("changed", "fields disagree"),
        ("column", "fields disagree"),
        ("row", "counts differ"),
        ("source", "Audit hash"),
        ("unknown", "fitting policy"),
        ("duplicate", "Ambiguous"),
        ("limit", "upper limit"),
        ("bad_depth", "reported lower"),
    ],
)
def test_edition_checks(tmp_path, edit, fragment):
    reg, _, audit = example(tmp_path)
    reported = REPORT
    fitting = FITTING
    if edit == "bom":
        fitting = "\ufeff" + fitting
    if edit == "changed":
        fitting = fitting.replace("10,measurement", "9,measurement")
    if edit == "column":
        fitting = fitting.replace("Reported_lower_limit_cm", "Lower")
    if edit == "row":
        fitting = fitting.split(",Control")[0].rstrip("\n")
    if edit == "source":
        reported = reported.replace("Bleu", "Gris")
    if edit == "unknown":
        reg["observation_fitting_policy"]["id"] = "future"
    if edit == "limit":
        audit["principal_limits"][0]["interpreted_upper_cm"] = 60
    if edit == "duplicate":
        reported = reported.replace("S-090", "S-19")
        fitting = fitting.replace("S-090", "S-19")
    if edit == "bad_depth":
        reported = reported.replace(",,lower_limit,10", ",9,lower_limit,10")
    if edit in {"bad_depth", "duplicate"}:
        audit["cases"]["principal"]["sha256"] = sha256(reported.encode()).hexdigest()
    meta(tmp_path, sites.REGISTRY, reg)
    meta(tmp_path, PREFIX + "/provenance.json", audit)
    put(tmp_path, SOURCE, reported)
    put(tmp_path, INPUT, fitting)
    with pytest.raises(ValueError, match=fragment):
        sites.locate(tmp_path, CASE, exact="extra")


def test_no_audit_or_no_separate_report(tmp_path):
    reg, rec, audit = example(tmp_path)
    rec.pop("reported_file")
    audit["cases"]["principal"]["sha256"] = sha256(FITTING.encode()).hexdigest()
    meta(tmp_path, PREFIX + "/provenance.json", audit)
    meta(tmp_path, sites.REGISTRY, reg)
    out = sites.locate(tmp_path, CASE, phrase="upper")
    assert out["checks"]["source"] == "input" and not out["checks"]["fitting_from_report"]
    rec.pop("audit")
    rec.pop("audit_case")
    meta(tmp_path, sites.REGISTRY, reg)
    put(tmp_path, INPUT, "Lat,Lon,Thickness\n1.2,2,4\n")
    out = sites.locate(tmp_path, CASE, exact="S-09")
    assert out["checks"]["source"] is None and set(by_role(out)) == {"input"}
    assert not by_role(out)["input"]["searched"]
    put(tmp_path, INPUT, "Lat,Lon,Thickness\n")
    with pytest.raises(ValueError, match="observation table"):
        sites.locate(tmp_path, CASE, phrase="extra")


@pytest.mark.parametrize(
    "path",
    [
        "../x.csv",
        "/data/inputs/y.csv",
        "inputs/../../y.csv",
        "inputs/s.txt",
        "inputs/./x.csv",
        "inputs/a\\b.csv",
        "inputs/./../y.csv",
        "results/test.csv",
    ],
)
def test_path_is_never_taken_from_query(tmp_path, path):
    reg, rec, _ = example(tmp_path)
    rec["file"] = path
    meta(tmp_path, sites.REGISTRY, reg)
    with pytest.raises(ValueError, match="Expected|path"):
        sites.locate(tmp_path, CASE)


@pytest.mark.parametrize(
    "bad",
    [
        "id,id\n1,2\n",
        "a,\n1,2\n",
        "id\n1,2\n",
        "id\n1\n\n",
        "version https://git-lfs.github.com/spec/v1\noid sha256:" + "b" * 64 + "\nsize 204800\n",
    ],
)
def test_malformed_neighbor_is_not_searched(tmp_path, bad):
    example(tmp_path)
    put(tmp_path, PREFIX + "/sites.csv", bad)
    with pytest.raises(ValueError):
        sites.locate(tmp_path, CASE, phrase="extra")


def test_optional_links_are_not_followed(tmp_path):
    example(tmp_path)
    path = tmp_path / PREFIX / "sites.csv"
    path.symlink_to(tmp_path / INPUT)
    with pytest.raises(ValueError, match="plain local"):
        sites.locate(tmp_path, CASE)
    path.unlink()
    original = path.parent / "loading"
    moved = path.parent / "displaced"
    original.rename(moved)
    original.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="plain local"):
        sites.locate(tmp_path, CASE, phrase="extra")
    assert sites.locate(tmp_path, CASE, registered_only=True)


def test_duplicate_metadata_and_empty_terms(tmp_path):
    reg, rec, _ = example(tmp_path)
    for kw in (dict(exact=" "), dict(phrase=".-"), dict(exact="x", phrase="foo")):
        with pytest.raises(ValueError):
            sites.locate(tmp_path, CASE, **kw)
    reg["datasets"].append(rec)
    meta(tmp_path, sites.REGISTRY, reg)
    with pytest.raises(ValueError, match="unique"):
        sites.registry(tmp_path)
    put(tmp_path, sites.REGISTRY, '{"one":1,"one":2}')
    with pytest.raises(ValueError, match="Duplicate"):
        sites.registry(tmp_path)


def test_no_conversion_preserves_report_bytes_and_header(tmp_path):
    _, _, audit = example(tmp_path)
    raw = "\ufeff" + HEADER + "\r\n" + SOURCE_ROWS[1] + "\r\n"
    put(tmp_path, SOURCE, raw)
    put(tmp_path, INPUT, raw)
    audit["cases"]["principal"]["sha256"] = sha256(raw.encode()).hexdigest()
    audit["principal_limits"] = []
    meta(tmp_path, PREFIX + "/provenance.json", audit)
    info = sites.locate(tmp_path, CASE, exact="S-090")
    assert info["checks"]["fitting_from_report"] and by_role(info)["input"]["rows"] == 1
    put(tmp_path, INPUT, raw.replace("\r\n", "\n"))
    with pytest.raises(ValueError, match="Noncanonical"):
        sites.locate(tmp_path, CASE, exact="S-090")


def test_only_metadata_needed_to_list_scope(tmp_path):
    reg, _, _ = example(tmp_path)
    root = tmp_path / "limited"
    meta(root, sites.REGISTRY, reg)
    info = sites.locate(root, CASE)
    assert all(not f["present"] for f in info["files"])
    assert {f["role"] for f in info["files"] if f["registered"]} == {"input", "reported", "audit"}
    with pytest.raises(ValueError, match="Missing registered"):
        sites.locate(root, CASE, phrase="Creek")


def test_no_agenda_match_still_gives_a_local_route(tmp_path, capsys):
    from scripts.research_brief import find_related

    # Even a malformed registry must stay unopened by the general search.
    put(tmp_path, sites.REGISTRY, "bad registry")
    find_related([], [], "A07", tmp_path)
    text = capsys.readouterr().out
    assert "WORKFLOW.md" in text and "research_sites.py" not in text
    put(tmp_path, "scripts/research_sites.py", "raise AssertionError")
    find_related([], [], "A07", tmp_path)
    text = capsys.readouterr().out
    assert "research_sites.py --case SLUG --files" in text and "tables unopened" in text
