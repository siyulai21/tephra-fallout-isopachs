"""Assemble a small, reproducible research handover from a trusted local Git revision.

Read literal committed paths only. Offline verification compares bytes against a
separate trusted digest. Neither path extracts an archive or runs selected code.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LIST = "docs/research/short-session.paths"
DESIGNS = "scripts/research_designs.py"
HANDOVER = "scripts/research_handover.py"
REVIEW = "docs/research/REVIEW.md"
CHECKPOINTS = "docs/research/CHECKPOINTS.md"
CHARTER = "docs/research/CHARTER.md"
RESEARCH_PLAN = "docs/research/PLAN.md"
# Preserve the instructions selected at each edition, including older handovers.
COMPANIONS = {
    DESIGNS: "design reader",
    REVIEW: "review instructions",
    CHECKPOINTS: "checkpoint guide",
    HANDOVER: "handover checker",
    CHARTER: "owner charter",
    RESEARCH_PLAN: "research plan",
}
REQUIRED = frozenset(
    {
        LIST,
        "AGENTS.md",
        "THIRD_PARTY_NOTICES.md",
        "docs/research/SESSION.md",
        "docs/research/SHORT.md",
        "docs/research/README.md",
        "docs/research/study-register.csv",
        "scripts/research_brief.py",
        "scripts/research_packet.py",
    }
)
# Exact public files for the membership and bearing examples.
CASE_EXAMPLE = frozenset(
    {
        "data/inputs/aniakchak-1931-t1-nicholson-2003-reported.csv",
        "data/inputs/tambora-supplied-observations.csv",
        "eruptions/tambora/results/wrapped-angular-covariance/partitions.json",
    }
)
# Use exact paths for mathematical notes in this handover.
METHOD_NOTES = frozenset(
    {
        "docs/methods/footprint-error.md",
        "docs/methods/footprint-limits.md",
        "docs/methods/joint-reports.md",
        "docs/methods/nested-isopachs.md",
        "docs/methods/paired-isopachs.md",
        "docs/methods/polar-area.md",
        "docs/methods/report-extension.md",
        "docs/methods/report-refitting.md",
        "docs/methods/report-selection.md",
        "docs/methods/target-robustness.md",
        "docs/methods/target-tradeoffs.md",
    }
)
# Portable checks use no field inputs or fitted survey files. Review each path at the chosen revision.
BASE_METHODS = METHOD_NOTES | {
    "benchmarks/contour_check.py",
    "benchmarks/contour_error.py",
    "benchmarks/nested_isopachs.py",
    "benchmarks/paired_check.py",
    "benchmarks/paired_isopachs.py",
    "benchmarks/polar_area.py",
    "benchmarks/report_extension.py",
    "benchmarks/report_moments.py",
    "benchmarks/report_refitting.py",
    "benchmarks/report_selection.py",
    "benchmarks/target_robustness.py",
    "benchmarks/target_tradeoffs.py",
    "benchmarks/wrapped_angular/instrument_audit.py",
    "benchmarks/wrapped_angular/lattice_loss.py",
    "benchmarks/wrapped_angular/ordinal_audit.py",
    "comparisons/wrapped-angular-covariance/calibration/instrument/PLAN.md",
    "comparisons/wrapped-angular-covariance/calibration/instrument/README.md",
    "comparisons/wrapped-angular-covariance/calibration/instrument/UNCERTAINTY.md",
    "comparisons/wrapped-angular-covariance/calibration/instrument/lattice/LOSS.md",
    "comparisons/wrapped-angular-covariance/calibration/instrument/lattice/areas.csv",
    "comparisons/wrapped-angular-covariance/calibration/instrument/resolution.csv",
    "comparisons/wrapped-angular-covariance/calibration/instrument/units.csv",
}
# A portable survey replay uses only the two exposed synthetic profiles.
# The input list already included the older known-effort experiment.
SURVEY = frozenset(
    {
        "benchmarks/wrapped_angular/volume_detection.py",
        "benchmarks/wrapped_angular/volume_effort.py",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/PLAN.md",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/README.md",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/caps.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/gains.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/gaps.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/surveys.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/fields.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/PLAN.md",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/README.md",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/common.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/coverage.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/profiled.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/rings.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/shifts.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/stations.csv",
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/receipt.json",
    }
)
PAIRS = frozenset(
    {
        "benchmarks/paired_certificate.py",
        "benchmarks/paired_visits.py",
        "benchmarks/visit_order.py",
        "docs/methods/paired-visits.md",
        "docs/methods/visit-order.md",
    }
)
METHODS = BASE_METHODS | SURVEY | PAIRS
BRIEF = "scripts/research_brief.py"
# A small text handover must not grow into a source or results archive.
MAX_PATHS = 160
MAX_MEMBER = 512 * 1024
MAX_PACKET = 2 * 1024**2
AGENDA = "docs/research/README.md"
GUIDANCE = REQUIRED | {
    "docs/research/CONTINUITY.md",
    "docs/research/DECISIONS.md",
    "docs/research/FIELDS.md",
    "docs/research/STUDIES.md",
    "docs/research/WORKFLOW.md",
}


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "", "GIT_OPTIONAL_LOCKS": "0"}
    return subprocess.check_output(
        ["git", "--no-lazy-fetch", "--no-replace-objects", "--literal-pathspecs", *args], cwd=root, env=env
    )


def selection(raw):
    names = raw.decode("ascii").splitlines()
    checked(1 <= len(names) <= MAX_PATHS, "Unexpected selection length")
    checked(len(set(n.lower() for n in names)) == len(names), "Duplicate selection")
    for name in names:
        checked(
            re.fullmatch(
                r"(?:[A-Za-z0-9][A-Za-z0-9_-]*/)*[A-Za-z0-9][A-Za-z0-9_-]*\.(?:md|py|paths|csv|json)", name
            )
            and (
                name in REQUIRED
                or name in (DESIGNS, HANDOVER)
                or name in CASE_EXAMPLE
                or name in METHOD_NOTES
                or name in PAIRS
                or name.startswith(
                    ("docs/research/", "benchmarks/", "comparisons/", "data/audits/", "data/sources/")
                )
            ),
            f"Unexpected handover path {name!r}",
        )
    checked(REQUIRED.issubset(names), "Missing required session instructions")
    return names


def entries(root, revision, names):
    raw = git(root, "ls-tree", "-rzl", revision, "--", *names)
    files = {}
    total = 0
    for line in raw.split(b"\x00"):
        if not line:
            continue
        stats, raw_name = line.split(b"\t", 1)
        name = raw_name.decode("ascii")
        mode, kind, oid, size = stats.decode("ascii").split()
        checked(
            name in names and name not in files and mode in ("100644", "100755") and kind == "blob",
            "Need a regular file at " + name,
        )
        total += int(size)
        checked(int(size) <= MAX_MEMBER and total <= MAX_PACKET, "Oversize handover at " + name)
        files[name] = (mode, oid, int(size))
    checked(set(files) == set(names), f"Files missing from {revision}: {sorted(set(names) - files.keys())}")
    return files


def content(root, name, info):
    mode, oid, size = info
    body = git(root, "cat-file", "blob", oid)
    checked(
        len(body) == size and b"\x00" not in body and not body.startswith(b"version https://git-lfs."),
        "Expected complete text at " + name,
    )
    body.decode("utf-8")
    checked(
        hashlib.sha1(b"blob " + str(size).encode() + b"\x00" + body, usedforsecurity=False).hexdigest()
        == oid,
        "Git object mismatch at " + name,
    )
    return body


def agenda_files(root, revision, names):
    """Use only explicit guidance and linked topic briefs. Never walk study trees."""
    text = content(root, AGENDA, entries(root, revision, [AGENDA])[AGENDA]).decode("utf-8")
    return agenda_paths(text, names)


def agenda_paths(text, names):
    """Derive a reduced agenda from its own edition's links and selection."""
    topics = re.findall(r"\]\(work/([a-z][a-z0-9-]*)\.md\)", text)
    checked(bool(topics) and len(set(topics)) == len(topics), "Need one agenda link per topic")
    selected = GUIDANCE | {f"docs/research/work/{name}.md" for name in topics}
    # Older editions may lack some of the separate guides or the design reader.
    selected = selected | (COMPANIONS.keys() & set(names))
    listed = {path for path in names if path.startswith("docs/research/work/")}
    checked(selected <= set(names) and listed <= selected, "Reconcile guidance, agenda and handover list")
    return sorted(selected)


def check_revision(root, revision):
    checked(re.fullmatch("[0-9a-f]{40}", revision), "Specify a full lowercase commit ID")
    checked(git(root, "cat-file", "-t", revision) == b"commit\n", "Need a commit")


def offers_survey(names, brief):
    # Earlier lists included volume_detection only in the expanded
    # selection. Detect the new pair even if every new list entry is lost.
    return b"volume_effort.py" in brief or any(
        p == "benchmarks/wrapped_angular/volume_effort.py" or "/diffuse/reporting/effort/" in p for p in names
    )


def offers_pairs(names, brief):
    # A new guide can still advertise a study after losing all of its files.
    return bool(PAIRS.intersection(names)) or b"paired_visits.py" in brief


def required_methods(names, brief):
    if offers_pairs(names, brief):
        return METHODS
    return BASE_METHODS | SURVEY if offers_survey(names, brief) else BASE_METHODS


def check_studies(names, included, brief):
    selected = set(names)
    paired = offers_pairs(names, brief)
    if offers_survey(names, brief) or paired:
        checked(SURVEY <= included & selected, "Incomplete portable survey selection for this scope")
    if paired:
        checked(PAIRS <= included & selected, "Incomplete portable paired visits selection for this scope")


def build(root, revision, *, agenda_only=False, methods=False):
    checked(not (agenda_only and methods), "Choose one packet scope")
    check_revision(root, revision)
    names = selection(content(root, LIST, entries(root, revision, [LIST])[LIST]))
    if agenda_only or methods:
        agenda = agenda_files(root, revision, names)
        if methods:
            brief = content(root, BRIEF, entries(root, revision, [BRIEF])[BRIEF])
            required = required_methods(names, brief)
            checked(required <= set(names), "Reconcile short list and portable methods")
            names = sorted(set(agenda) | required)
        else:
            names = agenda
    listing = entries(root, revision, names)
    bodies = {k: content(root, k, listing[k]) for k in sorted(names)}
    if not agenda_only:
        check_studies(names, set(names), bodies[BRIEF])
    receipt = {
        "schema": "tephra-session-v1",
        "commit": revision,
        "files": [
            dict(path=k, mode=listing[k][0], blob=listing[k][1], bytes=len(v), sha256=digest(v))
            for k, v in bodies.items()
        ],
    }
    scope = (
        "Expanded text selection with historical examples. Review source permissions.\n"
        "The roster alone cannot verify proposed field inputs. Get the full checkout for that check.\n"
    )
    if agenda_only:
        receipt["scope"] = "agenda"
        scope = (
            "Agenda only. The file list describes the larger optional selection.\n"
            "No case inputs, forecast archives or benchmark programs are included.\n"
            "Use the agenda to choose a question. Obtain missing evidence separately.\n"
        )
    if methods:
        receipt["scope"] = "methods"
        scope = (
            "Agenda with synthetic methods. The full list includes other optional files.\n"
            "No field inputs or raw forecasts are included. Read the research questions first.\n"
            "To check an artificial example with standard Python, choose one command below.\n"
            "  python -IS benchmarks/contour_error.py\n"
            "  python -IS benchmarks/contour_check.py\n"
            "  python -IS benchmarks/paired_isopachs.py\n"
            "  python -IS benchmarks/polar_area.py\n"
            "  python -IS benchmarks/nested_isopachs.py\n"
            "  python -IS benchmarks/paired_check.py --quick\n"
            "  python -IS benchmarks/report_moments.py\n"
            "  python -IS benchmarks/report_selection.py\n"
            "  python -IS benchmarks/report_refitting.py\n"
            "  python -IS benchmarks/report_extension.py\n"
            "  python -IS benchmarks/target_robustness.py\n"
            "  python -IS benchmarks/target_tradeoffs.py\n"
            "  python -IS benchmarks/wrapped_angular/instrument_audit.py\n"
            "  python -IS benchmarks/wrapped_angular/lattice_loss.py\n"
        )
        if "benchmarks/wrapped_angular/volume_effort.py" in listing:
            scope += (
                "  python -IS benchmarks/wrapped_angular/volume_detection.py\n"
                "  python -IS benchmarks/wrapped_angular/volume_effort.py --controls\n"
                "  python -IS benchmarks/wrapped_angular/volume_effort.py\n"
            )
        if "benchmarks/paired_visits.py" in listing:
            scope += (
                "  python -IS benchmarks/paired_visits.py\n"
                "  python -IS benchmarks/paired_certificate.py\n"
                "  python -IS benchmarks/visit_order.py 2/3 7/18 1/2\n"
            )
    recovery = "Check a separate authorized copy with python -IS scripts/research_designs.py --topic NAME --verify FOLDER\n"
    role = (
        "Assigned independent reading? Start with docs/research/REVIEW.md and the permitted inputs.\n"
        "This general packet can disclose results. The following steps are for the director.\n\n"
        if REVIEW in listing
        else ""
    )
    # Preserve the startup order of older archives rebuilt from the same commit.
    start = "Read AGENTS.md and docs/research/SESSION.md, then docs/research/SHORT.md.\n"
    if b"Open first readings" in bodies["scripts/research_packet.py"]:
        start = (
            "Read AGENTS.md and check Open first readings in docs/research/SESSION.md\n"
            "before any summaries or examples. Then use docs/research/SHORT.md.\n" + scope
        )
    else:
        start = scope + start
    register = (
        "Check study coverage with python -IS scripts/research_brief.py --check-register\n"
        if b"--check-register" in bodies["scripts/research_brief.py"] else ""
    )
    local = (
        "Check any separately authorized local handover as described in docs/research/CONTINUITY.md.\n"
        "This packet cannot establish whether private work survives.\n"
        if HANDOVER in listing
        else ""
    )
    extra = {
        "REVISION": (revision + "\n").encode("ascii"),
        "MANIFEST.json": (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode(),
        "START-HERE.txt": (
            "Tephra fallout research handover\n\n"
            "Partial snapshot at "
            + revision
            + ".\n"
            + role
            + start
            + "Read the agenda with python -IS scripts/research_brief.py --partial\n"
            "For selected examples use python -IS scripts/research_brief.py --available\n"
            + register
            + local
            + (recovery if DESIGNS in listing else "")
            + "If the chosen design is missing, check the named revision or use the three-site example in SHORT.md.\n"
            "None of these selections supports the full field-candidate check.\n"
            "Check current upstream and reviews before relying on the priorities.\n"
            "Missing files and unresolved links are expected. Preserve upstream files.\n"
            "See MANIFEST.json for identities and THIRD_PARTY_NOTICES.md for credits.\n"
        ).encode("ascii"),
    }
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        for path, body in {**extra, **bodies}.items():
            info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = int(listing[path][0] if path in listing else "100644", 8) << 16
            archive.writestr(info, body)
    checked(stream.tell() <= MAX_PACKET, "Oversize handover")
    return stream.getvalue()


def publish(path, data):
    # Only a fully written file can acquire the requested name.
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def verify(path, expected):
    checked(re.fullmatch("[0-9a-f]{64}", expected), "Need a trusted SHA-256 digest")
    checked(path.is_file() and path.stat().st_size <= MAX_PACKET, "Need a small file")
    with path.open("rb") as f:
        body = f.read(MAX_PACKET + 1)
    checked(len(body) <= MAX_PACKET and digest(body) == expected, "Handover SHA-256 mismatch")
    return body


RECEIPTS = frozenset({"MANIFEST.json", "START-HERE.txt", "REVISION"})


def members(saved):
    """Only compare named regular files in a trusted text handover."""
    items = saved.infolist()
    names = {i.filename for i in items}
    required = REQUIRED | RECEIPTS
    checked(len(names) == len(items) and required <= names, "Incomplete or repeated packet members")
    checked(
        all(i.compress_type == zipfile.ZIP_STORED and i.filename == i.orig_filename for i in items),
        "Expected uncompressed handover members",
    )
    allowed = set(selection(saved.read(LIST))) | required
    checked(names <= allowed, "Unexpected member outside the selection")
    for path, label in COMPANIONS.items():
        checked(path not in allowed or path in names, f"Missing listed {label}")
    return items


def packet_index(body):
    """Reconstruct the source inventory of one trusted handover, without Git."""
    checked(len(body) <= MAX_PACKET, "Oversize handover")
    with zipfile.ZipFile(io.BytesIO(body)) as saved:
        items = members(saved)
        record = json.loads(saved.read("MANIFEST.json"))
        revision = saved.read("REVISION").decode("ascii").strip()
        checked(
            isinstance(record, dict)
            and record.get("schema") == "tephra-session-v1"
            and re.fullmatch("[0-9a-f]{40}", revision)
            and revision == record.get("commit"),
            "Check the manifest and recorded revision",
        )
        scope = record.get("scope", "expanded")
        checked(scope in ("expanded", "agenda", "methods"), "Unexpected handover scope")
        rows = record.get("files")
        checked(isinstance(rows, list), "Missing file inventory")
        actual = {}
        for info in items:
            path = info.filename
            mode = format(info.external_attr >> 16, "o")
            checked(mode in {"100644", "100755"}, "Expected a regular member")
            if path in RECEIPTS:
                continue
            checked(info.file_size <= MAX_MEMBER, "Oversize selected source")
            raw = saved.read(info)
            oid = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw, usedforsecurity=False)
            actual[path] = dict(
                path=path, mode=mode, blob=oid.hexdigest(), bytes=len(raw), sha256=digest(raw)
            )
        checked(
            len(rows) == len(actual)
            and all(isinstance(r, dict) and isinstance(r.get("path"), str) for r in rows)
            and {r["path"]: r for r in rows} == actual,
            "Check manifest membership and source identities",
        )
        names = set(selection(saved.read(LIST)))
        included = set(actual)
        if scope != "agenda":
            check_studies(names, included, saved.read(BRIEF))
        if scope == "expanded":
            checked(included == names, "Expanded scope must contain the complete list")
        else:
            agenda = set(agenda_paths(saved.read(AGENDA).decode("utf-8"), names))
            if scope == "agenda":
                checked(included == agenda, "Agenda scope disagrees with selected paths")
            else:
                # Before the survey exercise some editions had fewer methods.
                # Check the complete methods selection for later editions.
                brief = saved.read(BRIEF)
                expected = required_methods(names, brief)
                valid = agenda < included and included - agenda <= expected and included <= names
                if offers_survey(names, brief) or offers_pairs(names, brief):
                    valid = valid and included == agenda | expected
                checked(valid, "Methods scope disagrees with selected paths")
    return revision, scope, {k: (r["mode"], r["sha256"]) for k, r in actual.items()}


def compare_packets(first, second):
    """Compare the union of actual selections. Neither input implies ancestry."""
    a, b = packet_index(first), packet_index(second)
    left, right = a[2], b[2]
    changes = {}
    for name in sorted(left.keys() | right.keys()):
        if name not in left:
            changes[name] = "second only"
        elif name not in right:
            changes[name] = "first only"
        elif left[name] != right[name]:
            mode, content = left[name]
            if mode == right[name][0]:
                changes[name] = "content differs"
            elif content == right[name][1]:
                changes[name] = "mode differs"
            else:
                changes[name] = "content and mode differ"
    return a[:2], b[:2], len(left.keys() | right.keys()), changes


def compare(root, body, revision):
    """Compare only the original selection with a second trusted Git tree.

    The original revision can be absent. Compute object IDs from the
    verified packet. Inspect names, types, modes and IDs in the other
    tree without opening later versions, accepting links or reading drafts.
    """
    with zipfile.ZipFile(io.BytesIO(body)) as saved:
        listing = {}
        for info in members(saved):
            if info.filename in RECEIPTS:
                continue
            mode = format(info.external_attr >> 16, "o")
            checked(mode in {"100644", "100755"}, "Expected regular original at " + info.filename)
            raw = saved.read(info)
            oid = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw, usedforsecurity=False)
            listing[info.filename] = mode, oid.hexdigest()
        base = saved.read("REVISION").decode("ascii").strip()
    checked(re.fullmatch("[0-9a-f]{40}", base), "Check the recorded revision")
    check_revision(root, revision)
    current = {}
    for line in git(root, "ls-tree", "-z", revision, "--", *listing).split(b"\x00"):
        if not line:
            continue
        stats, name = line.decode("ascii").split("\t", 1)
        mode, kind, oid = stats.split()
        checked(name in listing and name not in current, "Unexpected comparison path")
        current[name] = mode, kind, oid
    changes = {}
    for name, (mode, oid) in sorted(listing.items()):
        if name not in current:
            changes[name] = "absent"
            continue
        new, kind, blob = current[name]
        if kind != "blob" or new not in {"100644", "100755"}:
            changes[name] = "not a regular file"
        elif blob != oid:
            changes[name] = "content changed" if new == mode else "content and mode changed"
        elif mode != new:
            changes[name] = "mode changed"
    return base, len(listing), changes


def check_directory(folder, body):
    """Compare an existing, quiescent extraction against a verified packet.

    Only compare the named members. Do not scan extra files, write copies
    or infer a trusted source from a manifest in the working directory.
    """
    checked(folder.is_dir() and not folder.is_symlink(), "Need an existing extraction directory")
    with zipfile.ZipFile(io.BytesIO(body)) as saved:
        items = members(saved)
        for info in items:
            path = folder
            for part in info.filename.split("/"):
                path /= part
                checked(not path.is_symlink(), "Symbolic link at " + info.filename)
            valid = path.is_file() and path.stat().st_size == info.file_size
            checked(
                valid and path.read_bytes() == saved.read(info), "Missing or changed copy of " + info.filename
            )
        return len(items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", type=Path, metavar="NEW_ZIP", help="Create from an explicit --revision")
    group.add_argument(
        "--verify", type=Path, metavar="ZIP", help="Check against --revision or trusted --sha256"
    )
    p.add_argument(
        "--directory", type=Path, help="With --verify, compare the selected files in a prior extraction"
    )
    targets = p.add_mutually_exclusive_group()
    targets.add_argument(
        "--compare-packet",
        nargs=2,
        metavar=("OTHER_ZIP", "OTHER_SHA256"),
        help="With --verify ZIP --sha256 HASH, compare two trusted selections offline",
    )
    targets.add_argument(
        "--compare-to",
        metavar="COMMIT",
        help="With --verify, check the original selection for changes in another local revision",
    )
    p.add_argument("--revision", help="Full local commit ID")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument(
        "--methods",
        action="store_true",
        help="With --revision, select the agenda and portable synthetic checks only",
    )
    scope.add_argument(
        "--agenda-only",
        action="store_true",
        help="With --revision, use only instructions, agenda, register, readers and credits",
    )
    p.add_argument("--sha256", help="Trusted digest obtained separately. No repository needed")
    args = p.parse_args()
    if args.compare_to is not None and args.verify is None:
        p.error("Use --compare-to with --verify.")
    if args.directory is not None and args.verify is None:
        p.error("Use --directory with --verify.")
    if (args.revision is None) == (args.sha256 is None) or (args.build and not args.revision):
        p.error("Build with --revision. Verify with exactly one of --revision and --sha256.")
    if (args.agenda_only or args.methods) and not args.revision:
        p.error("Scope selects files at a revision. Use --sha256 alone for a known archive.")
    if args.compare_packet is not None:
        if args.verify is None or args.sha256 is None or args.directory is not None:
            p.error("Use --compare-packet with --verify and --sha256 only.")
        path, expected = args.compare_packet
        try:
            first = verify(args.verify, args.sha256)
            second = verify(Path(path), expected)
            a, b, count, changed = compare_packets(first, second)
        except (ValueError, OSError, zipfile.BadZipFile, KeyError, RecursionError) as exc:
            p.error(f"Cannot compare packets. {exc}")
        for label, (revision, scope), blob in (("First", a, first), ("Second", b, second)):
            print(f"{label} packet {revision} (declared scope {scope}) SHA-256 {digest(blob)}")
        for name, reason in changed.items():
            print(f"  {name}  {reason}")
        print(f"{len(changed)} of {count} selected paths differ across the two packets.")
        print(
            "One-sided paths may reflect scope. Check both revisions before inferring additions or deletions."
        )
        print("Receipts, unselected work, ancestry and study status are outside the comparison.")
        if changed:
            raise SystemExit(1)
        return
    # Reserve exit 1 for a completed comparison that found changes. A missing
    # input or a failed integrity check leaves no usable comparison.
    try:
        if args.revision is not None:
            body = build(ROOT, args.revision, agenda_only=args.agenda_only, methods=args.methods)
            if args.build:
                publish(args.build, body)
            else:
                try:
                    verify(args.verify, digest(body))
                except (ValueError, OSError) as error:
                    scope = "agenda" if args.agenda_only else "methods" if args.methods else "expanded"
                    p.error(
                        f"Cannot verify the {scope} handover. {error}. Check the revision and original scope. "
                        "Repeat --methods or --agenda-only if used to build it. "
                        "Do not rely on a mismatched packet."
                    )
        else:
            body = verify(args.verify, args.sha256)
        if args.directory is not None:
            count = check_directory(args.directory, body)
    except (ValueError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile, KeyError) as exc:
        p.error(f"Cannot {'build' if args.build else 'verify'} handover. {exc}")
    if args.revision is not None:
        print("Commit", args.revision)
    if args.directory is not None:
        print(count, "selected files and receipts match. Extra files are outside this check.")
    print(digest(body), args.build or args.verify)
    if args.compare_to is not None:
        try:
            base, count, changed = compare(ROOT, body, args.compare_to)
        except (ValueError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile, KeyError) as exc:
            p.error(f"Cannot compare editions. {exc}")
        print(f"Packet {base} compared with {args.compare_to}.")
        for path, reason in changed.items():
            print(f"  {path}  {reason}")
        print(f"{len(changed)} of {count} selected paths differ.")
        print("New paths, uncommitted edits and evidence outside the packet are excluded.")
        print("Check other work and keep the existing review date for a partial contribution.")
        if changed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
