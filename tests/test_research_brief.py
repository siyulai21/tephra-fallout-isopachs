"""A handover should be usable from an export, without access to any private calculation."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts.research_brief import (
    CONCEPTS,
    EXAMPLES,
    GUIDES,
    REGISTER,
    ROOT,
    agenda,
    changes,
    cited_plans,
    choices,
    find_related,
    history_note,
    matcher,
    registered,
)


def make_example(root):
    directory = root / "docs/research"
    (directory / "work").mkdir(parents=True)
    (directory / "README.md").write_text("[Case](work/case.md)\n")
    (root / "ledger").mkdir()
    (root / "ledger/table.csv").write_text("location,depth\n")
    path = directory / "work/case.md"
    path.write_text(
        f"# Could a repeated site explain the peak?\n\nReviewed 2026-12-14 UTC at `{'b' * 40}`.\n\n"
        "## Evidence\n\n[Ledger](../../../ledger/) and [source](https://example.org/).\n\n"
        "## Next test\n\nCheck the original site log.\n\n"
        "## Decision\n\nMerge if the sample IDs match.\n\n## Recovery\n\nRead the table.\n"
    )
    return path


def test_all_research_handovers_readable():
    topics = agenda()
    assert topics and all(t.text and t.action and t.evidence for t in topics)
    assert all(not p.startswith("results/") for t in topics for p in t.evidence)
    assert ROOT == Path(__file__).resolve().parents[1]


def test_export_and_changed_evidence(tmp_path):
    make_example(tmp_path)
    (topic,) = agenda(tmp_path)
    assert topic.action == "Check the original site log."
    assert topic.external == 1 and topic.evidence == ("ledger",)
    assert changes(tmp_path, topic.revision) is None
    assert "unavailable" in history_note(topic, None)
    assert "Recheck" in history_note(topic, ("ledger/table.csv",))
    assert "Recheck" in history_note(topic, ("ledger",))
    assert "Recheck" not in history_note(topic, ("ledger-old/table.csv",))


def test_from_unrelated_cwd_without_site_packages_or_history(tmp_path):
    root = tmp_path / "export"
    make_example(root)
    (root / "scripts").mkdir()
    script = shutil.copy(ROOT / "scripts/research_brief.py", root / "scripts")
    run = subprocess.run(
        [sys.executable, "-IS", script, "--topic", "case", "--changes"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Check the original site log." in run.stdout
    assert "History comparison unavailable" in run.stdout
    assert "External links unverified: 1" in run.stdout


@pytest.mark.parametrize(
    "key, replacement",
    [
        ("2026-12-14", "2026-02-29"),
        ("b" * 40, "main"),
        ("Merge if the sample IDs match.", ""),
        ("## Decision", "## Recovery"),
        ("../../../ledger/", "../../../missing"),
        ("../../../ledger/", "../../../../"),
        ("../../../ledger/", "https://example.org/"),
    ],
)
def test_reject_incomplete_or_ambiguous_handover(tmp_path, key, replacement):
    path = make_example(tmp_path)
    path.write_text(path.read_text().replace(key, replacement))
    with pytest.raises(ValueError):
        agenda(tmp_path)


@pytest.mark.parametrize("line", ["[Case](work/case.md)", "[Other](work/other.md)"])
def test_no_duplicate_or_absent_topics(tmp_path, line):
    make_example(tmp_path)
    index = tmp_path / "docs/research/README.md"
    index.write_text(index.read_text() + line)
    with pytest.raises(ValueError):
        agenda(tmp_path)


def test_unlisted_handover(tmp_path):
    path = make_example(tmp_path)
    path.with_name("orphan.md").write_text(path.read_text())
    with pytest.raises(ValueError, match="orphan"):
        agenda(tmp_path)


def example_plan(root, **values):
    import csv
    from hashlib import sha256

    row = {
        "topic": "case",
        "study": "A geographic contrast",
        "revision": "d" * 40,
        "design": "data/audits/case/PLAN.md",
        "sha256": sha256(b"design\n").hexdigest(),
        "next_check": "Compare two dated contacts.",
        **values,
    }
    index = root / "docs/research/study-register.csv"
    with index.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=REGISTER)
        writer.writeheader()
        writer.writerow(row)
    return index


def test_public_design_register():
    plans = registered(agenda())
    assert len({(s.revision, s.design) for s in plans}) == len(plans)
    for plan in plans:
        assert plan.location().endswith(f"/blob/{plan.revision}/{plan.design}")
        # Reviewed work can be incorporated, amended or still on another branch.
        assert plan.state(ROOT) in {"matches here", "differs here", "absent here"}


def test_plan_without_history_or_scientific_packages(tmp_path):
    root = tmp_path / "export"
    make_example(root)
    example_plan(root)
    (root / "scripts").mkdir()
    tool = shutil.copy(ROOT / "scripts/research_brief.py", root / "scripts")

    def launch():
        return subprocess.run(
            [sys.executable, "-IS", tool, "--topic", "case", "--plans"],
            cwd=tmp_path,
            text=True,
            check=True,
            capture_output=True,
        ).stdout

    (plan,) = registered(agenda(root), root)
    assert plan.state(root) == "absent here"
    out = launch()
    assert plan.next_check in out and plan.location() in out and "absent here" in out
    design = root / plan.design
    design.parent.mkdir(parents=True)
    design.write_bytes(b"design\n")
    assert "matches here" in launch()
    design.write_bytes(b"edited\n")
    assert "differs here" in launch()
    assert not (root / "results").exists()


def test_cross_topic_search_is_offline_and_distinguishes_file_from_study(tmp_path):
    root = tmp_path / "handovers"
    text = make_example(root)
    example_plan(root, study="An older Cordón–Caulle design")
    other = text.with_name("east.md")
    other.write_text(text.read_text().replace("Check the original", "Check the Cordón Caulle"))
    page = root / "docs/research/README.md"
    page.write_text(page.read_text() + "[East](work/east.md)\n")
    (root / "scripts").mkdir()
    tool = shutil.copy(ROOT / "scripts/research_brief.py", root / "scripts")

    def report(*args, code=0):
        r = subprocess.run(
            [sys.executable, "-IS", tool, "--partial", *args], cwd=tmp_path, text=True, capture_output=True
        )
        assert r.returncode == code
        return r.stdout + r.stderr

    assert "No designs filed under this topic" in report("--topic", "east", "--plans")
    output = report("--find", "CORDON-caulle")
    assert "Matched 1/2 handovers and 1/1 registered designs" in output
    assert "east.md" in output and "absent here" in output and "PLAN.md" in output
    assert "0/2 handovers and 1/1" in report("--find", "dated contacts")
    assert "0/2 handovers and 1/1" in report("--find", "audits/case")
    assert "0/2 handovers and 0/1" in report("--find", "unfamiliar name")
    (root / "ledger/table.csv").write_text("hiddenword")
    assert "0/2 handovers and 0/1" in report("--find", "hiddenword")
    assert "do not establish status" in output
    assert "Supply a name" in report("--find", "*#", code=2)
    report("--find", "caulle", "--topic", "east", code=2)
    report("--find", "caulle", "--changes", code=2)
    assert not (root / "results").exists()


def test_design_reader_skips_symbolic_directory(tmp_path):
    root = tmp_path / "export"
    make_example(root)
    example_plan(root)
    (root / "data/audits").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/PLAN.md").write_bytes(b"design\n")
    try:
        (root / "data/audits/case").symlink_to(tmp_path / "outside", target_is_directory=True)
    except OSError:
        pytest.skip("Cannot create symbolic links here")
    (plan,) = registered(agenda(root), root)
    assert plan.state(root) == "symbolic link skipped"


@pytest.mark.parametrize(
    "bad",
    [
        {"topic": "unknown"},
        {"design": "results/private/PLAN.md"},
        {"design": "data/sources/../../private.md"},
        {"design": "data/audits/case/hidden.csv"},
        {"design": "/data/sources/PLAN.md"},
        {"revision": "main"},
        {"sha256": "e" * 63},
        {"next_check": "line\nbreak"},
        {"study": ""},
    ],
)
def test_reject_invalid_registration_without_losing_agenda(tmp_path, bad):
    make_example(tmp_path)
    example_plan(tmp_path, **bad)
    with pytest.raises(ValueError):
        registered(agenda(tmp_path), tmp_path)
    assert agenda(tmp_path)[0].name == "case"


def test_reject_duplicate_study(tmp_path):
    make_example(tmp_path)
    path = example_plan(tmp_path)
    data = path.read_text()
    path.write_text(data + data.splitlines()[1] + "\n")
    with pytest.raises(ValueError):
        registered(agenda(tmp_path), tmp_path)


def test_partial_checkout_keeps_link_and_handover_validation(tmp_path):
    path = make_example(tmp_path)
    source = path.read_text()
    path.write_text(source.replace("../../../ledger/", "../../../evidence-not-in-tree.csv"))
    with pytest.raises(ValueError, match="missing evidence"):
        agenda(tmp_path)
    (record,) = agenda(tmp_path, partial=True)
    assert record.missing == record.evidence == ("evidence-not-in-tree.csv",)
    assert record.external == 1
    for replacement in ("../../../../escape", "%2Fetc/missing", "../../../%2E%2E/escape"):
        path.write_text(source.replace("../../../ledger/", replacement))
        with pytest.raises(ValueError, match="evidence path"):
            agenda(tmp_path, partial=True)
    path.write_text(source.replace("## Next test", "## New heading"))
    with pytest.raises(ValueError, match="Next test"):
        agenda(tmp_path, partial=True)


def test_short_session_from_public_files(tmp_path):
    """Run the documented files in an unrelated directory with no packages, history or work files."""
    root = tmp_path / "short research session"
    manifest = ROOT / "docs/research/short-session.paths"
    paths = manifest.read_text(encoding="utf-8").splitlines()
    assert len(paths) == len(set(paths))
    for item in paths:
        source = ROOT / item
        assert item and not item.startswith(("/", "-", "results/"))
        assert source.resolve().is_relative_to(ROOT)
        assert source.relative_to(ROOT).as_posix() == item
        assert not source.is_symlink()
        (root / item).parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            assert item == "docs/research"
            shutil.copytree(source, root / item)
        else:
            shutil.copyfile(source, root / item)
    assert not (root / ".git").exists()
    assert not (root / "results").exists()
    assert {t.name for t in agenda(root, partial=True)} == {t.name for t in agenda()}
    assert registered(agenda(root, partial=True), root) == registered(agenda())

    def run(path, *args):
        return subprocess.run(
            [sys.executable, "-IS", str(root / path), *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    tool = "scripts/research_brief.py"
    handover = run(tool, "--partial", "--topic", "reclus", "--changes")
    assert "Partial checkout" in handover and "History comparison unavailable" in handover
    assert "Missing from checkout: data/audits/reclus-r1/stern/README.md" in handover
    assert "Missing from checkout: data/audits/reclus-r1/volume-check/README.md" not in handover
    assert "Absent local evidence links" in run(tool, "--partial", "--plans")
    # Check the historical example independently of the modeling environment.
    import csv

    source = root / "data/audits/calbuco-2015/wrapped-sensitivity.csv"
    with source.open(encoding="utf-8", newline="") as f:
        maps = {r["scenario"]: float(r["median_map_km3"]) for r in csv.DictReader(f)}
    assert len(maps) == 14
    assert round(100 * (maps["include-flagged-ones"]/maps["principal"] - 1), 2) == 41.61
    assert "exact.csv  6 rows" in run("benchmarks/andes_reclus_drawing.py", "--exact")
    assert "0.070197232469319" in run("benchmarks/wrapped_angular/enco_coupling.py")
    calbuco = run("benchmarks/calbuco_signed_results.py", "--tables-only")
    assert "probes.csv 60 rows" in calbuco and "signed,extra,-0.083429862549,0" in calbuco
    share = run("benchmarks/wrapped_angular/enco_quantile_share.py")
    assert "psi_upper in [0.0000, 0.4781]" in share and "Rational checks passed" in share
    detection = run("benchmarks/wrapped_angular/volume_detection.py")
    assert "stations · 576 rows" in detection and "shifts · 54 rows" in detection
    assert len(detection.splitlines()) == 6
    instrument = run("benchmarks/wrapped_angular/instrument_audit.py")
    assert "event minus capped -0.579802934 12 lower absolute log errors" in instrument
    assert "diffuse 333667 event total 0.010320  split 0.870226" in instrument
    arcs = run("benchmarks/aniakchak_1931_arcs.py")
    assert "8 arcs, 98 omissions, 6 matched. All require AC-05." in arcs
    assert "sphere  53.0169° to 142.5258°" in arcs
    holdout = run("benchmarks/wrapped_angular/holdout_receipts.py", "--tambora")
    assert "78 individual interventions, no changed blocks" in holdout
    assert "17 to 18 in training, same 6 held out" in holdout
    assert "Line 4  118.72, -8.45  10 cm  added to training" in holdout
    with pytest.raises(subprocess.CalledProcessError):
        run(tool)


@pytest.mark.parametrize(
    "query,accepted,unrelated",
    [
        ("S-22", ["Fuji S22, north", "fuji-s22", "S 22"], ["sites 229", "provides 22–29%", "S22a", "S2-2"]),
        ("cal052", ["V-CAL052", "CAL-052", "cal.052", "CAL 052"], ["CAL52", "Xcal052", "CAL-0521"]),
        ("T84-27", ["T84 27", "T-84-27"], ["T83-27", "T8427", "T8-427", "T84-270"]),
        ("AC05", ["AC-05", "Ac05"], ["AC5", "AC-050"]),
        ("Chaitén 2008", ["Chaiten-2008", "chaitén2008"], ["Chaiten 200", "Chaiten 20080"]),
        ("volcan", ["volcanic"], ["ocean"]),
    ],
)
def test_search_identifiers_without_joining_different_digit_runs(query, accepted, unrelated):
    matches = matcher(query)
    assert all(matches(x) for x in accepted)
    assert not any(matches(x) for x in unrelated)


def test_short_list_covers_commands_in_the_full_selection():
    manifest = (ROOT / "docs/research/short-session.paths").read_text().splitlines()
    scripts = {s for s in manifest if s.startswith("benchmarks/")}
    examples = ["benchmarks/" + entry.split()[0] for _, _, _, entry, _ in EXAMPLES]
    assert len(examples) == len(scripts) and set(examples) == scripts
    # Lattice loss imports ordinal_audit. Running that module directly also
    # needs an archive and four tables omitted from the reduced packets.
    extra = [(entry, set(paths) - set(manifest)) for _, _, _, entry, paths in EXAMPLES]
    assert [(entry, len(missing)) for entry, missing in extra if missing] == [
        ("wrapped_angular/ordinal_audit.py", 5)
    ]


def test_example_needs_each_prerequisite_and_not_its_standalone_reviewer(tmp_path):
    topics = agenda()
    entries = {entry: sources for _, _, _, entry, sources in EXAMPLES}
    for entry in ("contour_error.py", "contour_check.py", "paired_isopachs.py"):
        assert entries[entry] == ()
    assert entries["paired_check.py --quick"] == ("benchmarks/paired_isopachs.py",)
    command = "calbuco_signed_results.py --tables-only"
    paths = entries[command]
    assert len([p for p in paths if p.endswith("-p12.json")]) == 6
    assert len([p for p in paths if p.endswith(".csv")]) == 8
    assert any(p.endswith("/sources/README.md") for p in paths)
    assert all(not p.endswith((".png", ".svg")) for p in paths)
    for name in ("benchmarks/calbuco_signed_results.py", *paths):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    assert any(command in line for line in choices(tmp_path, topics))
    for name in ("benchmarks/calbuco_signed_results.py", *paths):
        path = tmp_path / name
        path.unlink()
        assert all(command not in line for line in choices(tmp_path, topics)), name
        path.touch()


def test_missing_examples_are_searchable_by_case_and_station(capsys, tmp_path):
    topics = agenda()
    plans = registered(topics)
    for alias in ("Van Eaton", "Cz.19", "V-Cz.n.a.1", "cal-022", "V-CAL002", "CAL22", "Cz.191", "CAL052"):
        find_related(topics, plans, alias, tmp_path)
        output = capsys.readouterr().out
        in_design = alias not in ("CAL22", "Cz.191", "CAL052")
        assert ("Historical example / calbuco_signed_results" in output) == in_design
        assert "python -IS benchmarks/" not in output
    assert not any(tmp_path.iterdir())


def test_availability_requires_all_named_examples_without_loading_them(tmp_path):
    topics = agenda()
    for kind, name, question, entry, sources in EXAMPLES:
        assert name in {topic.name for topic in topics}
        assert entry in "\n".join(choices(ROOT, topics))
        for part in ("benchmarks/" + entry.split()[0], *sources):
            path = tmp_path / part
            path.parent.mkdir(parents=True, exist_ok=True)
            # The inventory only asserts presence and never imports the examples.
            path.write_bytes(b"\x00")
        assert question in "\n".join(choices(tmp_path, topics))
        path.rename(tmp_path / (name + "-" + path.name))
        assert question not in "\n".join(choices(tmp_path, topics))


def test_every_displayed_problem_has_a_searchable_route_back_to_its_study(capsys, tmp_path):
    topics = agenda()
    plans = registered(topics)
    guide = (ROOT / "docs/research/SHORT.md").read_text()
    suggestions = choices(ROOT, topics)
    assert {Path(entry.split()[0]).stem for _, _, _, entry, _ in EXAMPLES} == GUIDES.keys()
    assert CONCEPTS.keys() == GUIDES.keys()
    for _, name, q, entry, _ in EXAMPLES:
        key = Path(entry.split()[0]).stem
        title = GUIDES[key]
        heading = f"### {title}\n"
        assert guide.count(heading) == 1
        assert entry in guide.split(heading)[1].split("\n### ")[0]
        label = "docs/research/SHORT.md#" + title.lower().replace(" ", "-")
        command = "python -IS scripts/research_brief.py --partial --topic " + name
        assert any(r.endswith(command) for r in suggestions)
        idx = next(i for i, row in enumerate(suggestions) if q in row)
        assert label in suggestions[idx + 2] and key in suggestions[idx]
        # Search describes examples even when a short packet has no script.
        for query in (q, key, title, label, "python -IS benchmarks/" + entry, *CONCEPTS[key]):
            find_related(topics, plans, query, tmp_path)
            output = capsys.readouterr().out
            assert all(token in output for token in [command, q, key, label, "--available"])
            assert "python -IS benchmarks/" not in output
    assert not any(tmp_path.iterdir())


def test_short_question_search_does_not_require_or_read_example_files(tmp_path):
    root = tmp_path / "tiny"
    (root / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "docs/research", root / "docs/research")
    tool = shutil.copy(ROOT / "scripts/research_brief.py", root / "scripts")

    def run(*args):
        return subprocess.check_output([sys.executable, "-IS", tool, *args], cwd=tmp_path, text=True)

    for query in (
        "named subset",
        "SURVEY-WIDE QUESTION",
        "four negatives",
        "four negative",
        "conditional count",
    ):
        result = run("--partial", "--find", query)
        assert "Synthetic example / report_selection" in result
        assert "SHORT.md#check-a-named-pattern-against-the-survey-count" in result
        assert "--topic andes" in result
        assert "handovers and" in result and "registered designs." in result
    for query in ("proper marginal", "proper marginals", "seven site distribution", "seven-site distributions"):
        result = run("--partial", "--find", query)
        assert "Synthetic example / report_selection" in result
        assert "Synthetic example / report_refitting" in result
        assert "excludes private handovers" in result
    fallback = "docs/research/SHORT.md#a-three-site-calculation-with-no-case-files"
    assert fallback in run("--partial", "--find", "three-site calculation")
    for alias, destination in (
        ("CONDITIONAL independence", "report_moments"),
        ("continuous check", "report_moments"),
        ("absolute tolerance", "polar_area"),
        ("threshold plateau", "polar_area"),
        ("IoU", "nested_isopachs"),
        ("moving peak", "nested_isopachs"),
        ("equal areas", "nested_isopachs"),
        ("same counts", "report_refitting"),
        ("count DISTRIBUTION", "report_refitting"),
        ("asymmetric-loss", "report_extension"),
    ):
        found = run("--partial", "--find", alias)
        assert f"Synthetic example / {destination}" in found and "reproduction checks" in found
        assert "python -IS benchmarks/" not in found
    assert fallback in run("--partial", "--find", "continuous check")
    menu = run("--available")
    assert fallback in menu and "report_selection" not in menu
    assert "original work" in menu and "Next test and Decision" in menu
    for phrase in ("shared visit", "skipped stations", "survey route"):
        assert "Handover match in docs/research/work/volume.md" in run("--partial", "--find", phrase)
    (root / "benchmarks").mkdir()
    script = root / "benchmarks/report_selection.py"
    script.write_text("raise RuntimeError('never index private words')\n")
    updated = run("--available")
    assert "report_selection" in updated and "No complete example" not in updated
    assert "report_selection" not in run("--partial", "--find", "private words")
    (root / "docs/research/SHORT.md").rename(root / "omitted.md")
    result = run("--partial", "--find", "named subset")
    assert "Found 1 in the example index" in result
    assert "SHORT.md, which is absent" in result and "SHORT.md, which is absent" in run("--available")
    assert not (root / "results").exists()


def test_availability_skips_an_external_symbolic_link(tmp_path):
    base = tmp_path / "copy"
    base.mkdir()
    try:
        (base / "benchmarks").symlink_to(ROOT / "benchmarks", target_is_directory=True)
    except OSError:
        pytest.skip("Needs symlinks")
    notes = "\n".join(choices(base, agenda()))
    assert "No complete example" in notes
    assert "python -IS benchmarks" not in notes


def test_real_checkpoint_and_cross_topic_controls():
    topics = agenda()
    assert all(t.checkpoint for t in topics)
    plans = registered(topics)
    pinned = {t.name: {p.design for p in cited_plans(t, plans)} for t in topics}
    root = "comparisons/wrapped-angular-covariance/"
    assert root + "enco-concentration/budget.md" in pinned["numerics"]
    assert {root + "enco-concentration/" + f for f in ("design.md", "likelihood.md")} <= pinned["volume"]
    assert root + "proximal-dilution/ALIGNMENT.md" in pinned["japan"]
    assert root + "calibration/identifiability/contours/PLAN.md" in pinned["extent"]
    assert root + "calibration/instrument/lattice/PLAN.md" in pinned["exposure"]


def test_partial_keeps_section_context_and_separate_evidence(tmp_path):
    path = make_example(tmp_path)
    src = path.read_text().replace(
        "## Evidence", "> A summary alone cannot establish the reading.\n\n## Evidence"
    )
    link = "[Log](../../../ledger/gap.md#entry)"
    path.write_text(src.replace("site log.", link + ".").replace("Read the table.", link + " and " + link))
    (t,) = agenda(tmp_path, partial=True)
    assert not t.missing and t.evidence == ("ledger",)
    assert t.missing_steps == (("Next test", "ledger/gap.md"), ("Recovery", "ledger/gap.md"))
    assert t.checkpoint == "A summary alone cannot establish the reading."
    assert "Recheck" not in history_note(t, ("ledger-old/gap.md",))
    script = tmp_path / "scripts"
    script.mkdir()
    tool = shutil.copy(ROOT / "scripts/research_brief.py", script)
    run = [sys.executable, "-IS", tool, "--partial"]
    report = subprocess.check_output(run, text=True)
    assert t.checkpoint in report and "Other missing local paths by section: 2" in report
    report = subprocess.check_output([*run, "--topic", "case"], text=True)
    assert "Recovery / ledger/gap.md" in report
    (tmp_path / "ledger/gap.md").write_text("No analysis")
    assert not agenda(tmp_path, partial=True)[0].missing_steps
    path.write_text(src.replace("## Evidence", "> another one\n\n## Evidence"))
    with pytest.raises(ValueError, match="checkpoint"):
        agenda(tmp_path, partial=True)
    path.write_text(src.replace("Read the table.", "[bad](../../../../outside.csv)"))
    with pytest.raises(ValueError, match="external evidence"):
        agenda(tmp_path, partial=True)


def test_explicit_amendment_is_visible_only_at_the_registered_edition(tmp_path):
    first = make_example(tmp_path)
    second = first.with_name("east.md")
    second.write_text(first.read_text())
    (first.parent.parent / "README.md").write_text("[Case](work/case.md) [East](work/east.md)\n")
    example_plan(tmp_path)
    plans = registered(agenda(tmp_path), tmp_path)
    (plan,) = plans
    url = plan.location()
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    tool = shutil.copy(ROOT / "scripts/research_brief.py", scripts)
    base = first.read_text()
    for ref in (
        url.replace("d" * 40, "c" * 40),
        url + ".txt",
        url.replace("github.com", "example.org"),
        url + "?download=1",
    ):
        second.write_text(base + "\n[Earlier edition](" + ref + ")\n")
        _, t = agenda(tmp_path)
        assert not cited_plans(t, plans)
    second.write_text(base + "\n[Correction](" + url + "#tests) and [its protocol](" + url + ")\n")
    home, t = agenda(tmp_path)
    assert not cited_plans(home, plans) and cited_plans(t, plans) == [plan]
    cmd = [sys.executable, "-IS", tool, "--partial", "--plans"]
    report = subprocess.check_output([*cmd, "--topic", "east"], text=True)
    assert "filed under case" in report and "design absent here" in report
    assert report.count(plan.next_check) == 1
    all_topics = subprocess.check_output(cmd, text=True)
    assert all_topics.count(plan.next_check) == 1
    # The handover and directly cited protocols are metadata, never implicit commands.
    assert not (tmp_path / "results").exists()


def test_inline_title_does_not_remove_an_evidence_check(tmp_path):
    path = make_example(tmp_path)
    s = path.read_text().replace("[Ledger](../../../ledger/)", '[Ledger](<../../../ledger/> "Version 1")')
    path.write_text(s.replace("[source](https://example.org/)", "[source]( https://example.org/ 'Paper' )"))
    (topic,) = agenda(tmp_path)
    assert topic.evidence == ("ledger",) and topic.external == 1
    path.write_text(path.read_text().replace("ledger/", "lost/"))
    with pytest.raises(ValueError, match="missing evidence"):
        agenda(tmp_path)
    assert agenda(tmp_path, partial=True)[0].missing == ("lost",)


@pytest.mark.parametrize("topic_name", ["helens", "exposure"])
def test_both_davis_handovers_route_changes_beyond_the_readme(topic_name):
    topic = next(t for t in agenda() if t.name == topic_name)
    for name in ("MSH-JD1", "MSH-JD21"):
        assert matcher(name)(topic.text)
    for path in (
        "data/audits/mount-st-helens-1980/reinspection/davis/sample-links.csv",
        "data/audits/mount-st-helens-1980/reinspection/davis/plate-links.csv",
        "data/sources/mount-st-helens-1980/MSH80_location-thickness.txt",
        "comparisons/wrapped-angular-covariance/partial-exposure/exchange/effects.csv",
        "benchmarks/helens_davis.py",
    ):
        assert "Recheck" in history_note(topic, (path,))
    assert "Recheck" not in history_note(topic, ("benchmarks/helens_davis_old.py",))


def test_reclus_screening_tracks_the_underlying_contacts_and_analyses():
    topic = next(t for t in agenda() if t.name == "reclus")
    for key in ("Beta-470869", "Beta-470870", "PS0302", "PS0403", "BENITEZ-CHECK.md"):
        assert matcher(key)(topic.text)
    for name in (
        "data/audits/andes-boom/witnesses.csv",
        "data/audits/reclus-r1/benitez/ordering.csv",
        "data/audits/reclus-r1/area/PLAN.md",
        "data/sources/reclus-r1/age-contacts.csv",
        "data/sources/reclus-r1/benitez/M21-T1.csv",
        "data/sources/reclus-r1/S11-BASINS.md",
        "benchmarks/andes_reclus_benitez_core.py",
        "benchmarks/andes_reclus_ages.py",
        "benchmarks/andes_reclus_drawing.py",
    ):
        assert (ROOT / name).is_file()
        assert "Recheck" in history_note(topic, (name,))
    for name in ("data/audits/reclus-r1-copy/README.md", "benchmarks/andes_reclus_ages_old.py"):
        assert "Recheck" not in history_note(topic, (name,))


def test_station_windows_belong_to_the_survey_evidence():
    topic = next(t for t in agenda() if t.name == "andes")
    source = "comparisons/wrapped-angular-covariance/calibration/calbuco-2015/"
    for item in ("ledger/stations.csv", "qualifiers/pair/PLAN.md", "qualifiers/README.md"):
        assert "Recheck" in history_note(topic, (source + item,))


def test_ash_contact_evidence_is_separate_from_the_bearing_calculation():
    topic = next(t for t in agenda() if t.name == "alaska")
    assert "Recheck" in history_note(topic, ("data/audits/aniakchak-1931/ash/evidence/contacts.csv",))
    assert "aniakchak_1931_ash_sources.py" in topic.text.partition("## Recovery")[2]


def test_survey_aliases_and_the_records_that_establish_station_identity():
    topics = {t.name: t for t in agenda()}
    for key in ("Puyehue", "PC-053", "PC-055R"):
        assert matcher(key)(topics["prediction"].text)
    for name in ("layer-table.csv", "localities.csv"):
        path = "data/audits/cordon-caulle-2011/" + name
        assert "Recheck" in history_note(topics["prediction"], (path,))
    for path in (
        "benchmarks/target_robustness.py",
        "comparisons/wrapped-angular-covariance/idw-control/helens-fixed/receipt.json",
    ):
        assert "Recheck" in history_note(topics["helens"], (path,))


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("target", ["redirect", "folder/table.csv", "folder/../ledger/table.csv"])
def test_evidence_redirect_cannot_hide_a_changed_path(tmp_path, partial, target):
    path = make_example(tmp_path)
    (tmp_path / "folder").symlink_to(tmp_path / "ledger", target_is_directory=True)
    (tmp_path / "redirect").symlink_to(tmp_path / "ledger/table.csv")
    path.write_text(path.read_text().replace("../../../ledger/", "../../../" + target))
    with pytest.raises(ValueError, match="symbolic link"):
        agenda(tmp_path, partial=partial)


@pytest.mark.parametrize("reference", [
    "[A][ref]\n\n[ref]: ../../../ledger/table.csv",
    "[B][another]",
    "[C](../../../ledger/unquoted name.csv)",
])
def test_extra_indirect_link_is_not_silently_ignored(tmp_path, reference):
    path = make_example(tmp_path)
    path.write_text(path.read_text().replace("## Evidence", "## Evidence\n\n" + reference))
    with pytest.raises(ValueError, match="inline"):
        agenda(tmp_path)


def _version(root, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Test", "-c", "user.email=review@example.org", *args],
        cwd=root, text=True,
    ).strip()


@pytest.mark.parametrize("uncommitted", [False, True])
def test_retargeting_a_handover_does_not_hide_a_change_to_the_old_evidence(tmp_path, uncommitted):
    path = make_example(tmp_path)
    (tmp_path / "ledger/other.csv").write_text("record,depth\n")
    path.write_text(path.read_text().replace("../../../ledger/", "../../../ledger/table.csv"))
    _version(tmp_path, "init", "-q")
    _version(tmp_path, "add", "docs", "ledger")
    _version(tmp_path, "commit", "-qm", "Both tables exist at review")
    start = _version(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "ledger/table.csv").write_text("record,depth\nsite,12\n")
    path.write_text(path.read_text().replace("b" * 40, start))
    retargeted = path.read_text().replace("table.csv", "other.csv")
    if not uncommitted:
        path.write_text(retargeted)
    _version(tmp_path, "commit", "-qam", "Change the original table")
    path.write_text(retargeted)
    (topic,) = agenda(tmp_path)
    note = history_note(topic, changes(tmp_path, start), root=tmp_path)
    assert "Recheck links omitted since review: ledger/table.csv" in note
    assert ("omitted since HEAD" in note) == uncommitted
    assert "Recheck changed evidence at HEAD: ledger/table.csv" in note
    assert "unchanged" not in note
    # Local replacements must not conceal this difference on the next read.
    _version(tmp_path, "replace", start, "HEAD")
    assert history_note(topic, changes(tmp_path, start), root=tmp_path) == note


def test_missing_historical_handover_limits_the_conclusion(tmp_path):
    path = make_example(tmp_path)
    _version(tmp_path, "init", "-q")
    _version(tmp_path, "add", "ledger")
    _version(tmp_path, "commit", "-qm", "Initial evidence")
    start = _version(tmp_path, "rev-parse", "HEAD")
    path.write_text(path.read_text().replace("b" * 40, start))
    _version(tmp_path, "add", "docs")
    _version(tmp_path, "commit", "-qm", "First handover")
    (topic,) = agenda(tmp_path)
    note = history_note(topic, changes(tmp_path, start), root=tmp_path)
    assert "Cannot recover review evidence list" in note and "unchanged" not in note
    assert changes(tmp_path, _version(tmp_path, "rev-parse", "HEAD^{tree}")) is None


def sample_intake(root):
    """Two revisions share a path. A handover cites an earlier design under another topic."""
    import csv
    from scripts.research_brief import register_line

    case = make_example(root)
    folder = case.parent.parent
    catalog = example_plan(root)
    with catalog.open(newline="", encoding="utf-8") as source:
        (original,) = csv.DictReader(source)
    followup = dict(original, revision="e" * 40, sha256="0" * 64, study="An amended design")
    other = dict(original, topic="east", design="comparisons/probe/PLAN.md", study="East experiment")
    with catalog.open("a", newline="", encoding="utf-8") as out:
        csv.DictWriter(out, fieldnames=REGISTER).writerows([followup, other])
    receipt = register_line(catalog.read_bytes(), 3)
    (folder / "README.md").write_text(
        f"[Case](work/case.md) [East](work/east.md) [North](work/north.md)\n{receipt}\n"
    )
    case.with_name("east.md").write_text(case.read_text())
    case.with_name("north.md").write_text(case.read_text())
    amended = registered(agenda(root), root)[1]
    case.with_name("east.md").write_text(
        case.read_text().replace("## Evidence", "> Preserve the holdout.\n\n## Evidence")
        + f"\n[See also]({amended.location()}#test)\n"
        + "[Other](../../../gone.md)\n"
    )
    design = root / original["design"]
    design.parent.mkdir(parents=True)
    design.write_bytes(b"design\n")
    shutil.rmtree(root / "ledger")
    (root / "scripts").mkdir()
    script = shutil.copy(ROOT / "scripts/research_brief.py", root / "scripts")
    return [sys.executable, "-ISB", script, "--triage"], design


def test_other_editions_are_leads_outside_the_selection(tmp_path):
    command, design = sample_intake(tmp_path)
    path = design.relative_to(tmp_path).as_posix()

    def read(*args):
        return subprocess.run([*command[:-1], *args], text=True, capture_output=True, check=True)

    east = ("--topic", "east")
    for args in (("--triage", *east), ("--partial", "--plans", *east), ("--partial", "--find", "amended design")):
        result = read(*args)
        assert "An amended design" in result.stdout and "A geographic contrast" not in result.stdout
        assert "study-register.csv line 2" in result.stderr and "--find " + path in result.stderr
    both = read("--partial", "--find", path)
    assert "An amended design" in both.stdout and "A geographic contrast" in both.stdout
    assert not both.stderr and not read("--triage").stderr and not read("--triage", "--topic", "north").stderr


def test_triage_is_compact_offline_and_explicit_about_pinned_designs(tmp_path):
    cmd, design = sample_intake(tmp_path / "edition")

    def summary(*args):
        return subprocess.check_output([*cmd, *args], text=True, cwd=tmp_path)

    all_text = summary()
    assert "Study register · 3 designs" in all_text
    assert "matches here 1" in all_text and "differs here 1" in all_text
    assert "East experiment" not in all_text and "A geographic contrast" not in all_text
    assert "Preserve the holdout." in all_text and "Check the original site log." in all_text
    assert "No designs filed here" in summary("--topic", "north")
    east = summary("--topic", "east")
    assert "Missing Evidence links 1/1" in east and "other missing paths 1" in east
    assert "external Evidence links unverified 1" in east
    assert "Preserve the holdout." in east and "Check the original site log." in east
    assert "Filed here" in east and "absent here 1" in east
    assert "Cited here and filed elsewhere" in east and "differs here 1" in east
    assert "4 [east] East experiment" in east and "3 [case] An amended design" in east
    assert all(s not in east for s in ("A geographic contrast", "https://", "gone.md", "Compare two dated"))
    assert "open reviews" in east and "private handovers" in east and "study status" in east
    assert not (tmp_path / "edition/results").exists()
    assert east == summary("--partial", "--topic", "east")
    design.rename(tmp_path / "outside")
    design.symlink_to(tmp_path / "outside")
    assert "symbolic link skipped 2" in summary("--topic", "case")
    design.unlink()
    design.mkdir()
    assert "non-file skipped 2" in summary("--topic", "case")


@pytest.mark.parametrize(
    "flag", ["--plans", "--available", "--changes", "--check-register", "--find", "--topic"]
)
def test_triage_rejects_ambiguous_modes_and_unknown_topic(tmp_path, flag):
    cmd, _ = sample_intake(tmp_path)
    result = subprocess.run(
        [*cmd, flag, *(["unknown"] if flag in ("--find", "--topic") else [])],
        text=True, capture_output=True,
    )
    assert result.returncode == 2 and not result.stdout
    assert ("Choose one of" if flag == "--topic" else "Use --triage alone") in result.stderr


@pytest.mark.parametrize("missing", [True, False])
def test_triage_requires_receipted_register_even_for_empty_topic(tmp_path, missing):
    cmd, _ = sample_intake(tmp_path)
    f = tmp_path / "docs/research/README.md"
    first, receipt = f.read_text().splitlines()
    f.write_text(first + "\n" + ("" if missing else receipt.replace("3 designs", "2 designs")) + "\n")
    result = subprocess.run([*cmd, "--topic", "north"], text=True, capture_output=True)
    assert result.returncode == 2 and not result.stdout
    assert "receipt" in result.stderr and "--partial" in result.stderr


def test_triage_reports_unreadable_designs(tmp_path, monkeypatch, capsys):
    from scripts.research_brief import show_triage

    _, design = sample_intake(tmp_path)
    topics = agenda(tmp_path, partial=True)
    plans = registered(topics, tmp_path)
    get_info = Path.lstat

    def blocked(path):
        if path == design.parent:
            raise PermissionError(path)
        return get_info(path)

    monkeypatch.setattr(Path, "lstat", blocked)
    show_triage(topics[0], plans, tmp_path, detail=True)
    assert "unreadable 2" in capsys.readouterr().out
