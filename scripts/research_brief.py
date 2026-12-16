"""Read the research agenda offline, including from a source export. No scientific imports."""

import argparse
import csv
import hashlib
from dataclasses import dataclass
from datetime import date
from io import StringIO
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import unicodedata
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ("Evidence", "Next test", "Decision", "Recovery")
TOPIC = re.compile(r"\]\(work/([a-z][a-z0-9-]*)\.md\)")
REVIEW = re.compile(r"^Reviewed (\d{4}-\d{2}-\d{2}) UTC at `([a-f0-9]{40})`\.$", re.M)


# Direct evidence links in handovers can be given a Markdown title.
INLINE_TARGET = re.compile(
    r"""\]\(\s*(?:<([^<>\n]+)>|([^\s)<>]+))"""
    r"""(?:\s+(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\((?:\\.|[^()\\])*\)))?\s*\)"""
)


def targets(text: str):
    for match in INLINE_TARGET.finditer(text):
        yield match[1] or match[2]


@dataclass(frozen=True)
class Topic:
    name: str
    title: str
    reviewed: str
    revision: str
    action: str
    evidence: tuple[str, ...]
    external: int
    text: str
    missing: tuple[str, ...] = ()
    checkpoint: str = ""
    missing_steps: tuple[tuple[str, str], ...] = ()


def link_path(path: Path, root: Path, target: str, *, committed: bool) -> Path:
    """Keep the named path when matching a Git diff, even for files since removed."""
    decoded = Path(unquote(target))
    if decoded.is_absolute() or decoded.drive or "\0" in str(decoded) or "\\" in unquote(target):
        raise ValueError(f"{path.name}: expected a relative evidence path {target}")
    location = path.parent
    for part in decoded.parts:
        if part == "..":
            if location == root:
                raise ValueError(f"{path.name}: external evidence path {target}")
            location = location.parent
        else:
            location /= part
            if not committed and location.is_symlink():
                raise ValueError(f"{path.name}: symbolic link in evidence path {target}")
    if location == root:
        raise ValueError(f"{path.name}: specify an evidence path below the project root")
    return location


def local_evidence(
    section: str, path: Path, root: Path, *, partial: bool, required: bool = True, committed: bool = False
) -> tuple[tuple[str, ...], int, tuple[str, ...]]:
    """Resolve plain Markdown evidence links without opening data, receipts or websites."""
    if required and (re.search(r"\]\s*\[|^ {0,3}\[[^\]\n]+\]:", section, re.M)
            or section.count("](") != sum(1 for _ in targets(section))):
        raise ValueError(f"{path.name}: use direct inline links for evidence paths")
    links = []
    missing = []
    external = 0
    for target in targets(section):
        url = urlsplit(target)
        if url.scheme or url.netloc:
            external += 1
            continue
        if not url.path:
            continue
        location = link_path(path, root, url.path, committed=committed)
        item = location.relative_to(root).as_posix()
        if not committed and not location.exists():
            if not partial:
                raise ValueError(f"{path.name}: missing evidence path {target}")
            missing.append(item)
        links.append(item)
    if required and not links:
        raise ValueError(f"{path.name}: link to local evidence in the Evidence section")
    return tuple(links), external, tuple(missing)


def read_topic(path: Path, root: Path, *, partial: bool = False) -> Topic:
    body = path.read_text(encoding="utf-8")
    title = re.match(r"# (.+)\n", body)
    reviews = REVIEW.findall(body)
    if not title or len(reviews) != 1:
        raise ValueError(f"{path.name}: include one title and one dated review revision")
    day, revision = reviews[0]
    date.fromisoformat(day)
    parts = re.split(r"^## ([^\n]+)\n", body, flags=re.M)
    if tuple(parts[1::2]) != SECTIONS or not all(s.strip() for s in parts[2::2]):
        raise ValueError(f"{path.name}: fill in {', '.join(SECTIONS)} in order")
    evidence, external, missing = local_evidence(parts[2], path, root, partial=partial)
    # Keep the fallback visible in a short export. Older handovers may
    # lack the lead paragraph and remain readable.
    quotes = re.findall(r"^> (.*)$", parts[0], flags=re.M)
    if len(quotes) > 1 or (quotes and not quotes[0].strip()):
        raise ValueError(f"{path.name}: expected one nonempty checkpoint line")
    missing_steps = []
    if partial:
        for name, section in zip(SECTIONS[1:], parts[4::2], strict=True):
            _, _, absent = local_evidence(section, path, root, partial=True, required=False)
            missing_steps.extend((name, target) for target in dict.fromkeys(absent))
    return Topic(
        path.stem,
        title[1],
        day,
        revision,
        parts[4].strip().splitlines()[0],
        evidence,
        external,
        body,
        missing,
        quotes[0].strip() if quotes else "",
        tuple(missing_steps),
    )


def agenda(root: Path = ROOT, *, partial: bool = False) -> list[Topic]:
    directory = root.resolve() / "docs/research"
    if any(p.is_symlink() for p in (directory.parent, directory, directory / "README.md", directory / "work")):
        raise ValueError("Symbolic link in the research agenda path")
    names = TOPIC.findall((directory / "README.md").read_text(encoding="utf-8"))
    paths = {p.stem: p for p in (directory / "work").glob("*.md")}
    if any(p.is_symlink() for p in paths.values()):
        raise ValueError("Symbolic link in the handovers")
    if not names or len(set(names)) != len(names):
        raise ValueError("List each work handover once in agenda order")
    if set(names) != set(paths):
        raise ValueError(f"Agenda and handovers differ: {sorted(set(paths) ^ set(names))}")
    return [read_topic(paths[name], root.resolve(), partial=partial) for name in names]


def git(root: Path, *args: str, data: bytes = b"") -> bytes:
    """Use the supplied checkout and real local objects, including in a partial clone."""
    env = {**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1",
           "GIT_TERMINAL_PROMPT": "0", "GIT_GRAFT_FILE": os.devnull, "GIT_OPTIONAL_LOCKS": "0"}
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY",
                 "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_SHALLOW_FILE"):
        env.pop(name, None)
    return subprocess.run(
        ["git", "--no-lazy-fetch", "--no-replace-objects", "--literal-pathspecs",
         "-c", "advice.graftFileDeprecated=false", *args],
        input=data, capture_output=True, check=True, cwd=root, env=env,
    ).stdout


def changes(root: Path, revision: str) -> tuple[str, ...] | None:
    """Compare two committed trees only. An export nested in another checkout is still an export."""
    if not (root / ".git").exists() or not re.fullmatch("[a-f0-9]{40}", revision):
        return None
    try:
        if git(root, "cat-file", "-t", revision).strip() != b"commit":
            return None
        raw = git(root, "diff", "--name-only", "--no-renames", "--no-ext-diff",
                  "--no-textconv", "-z", revision, "HEAD", "--")
    except (OSError, subprocess.CalledProcessError):
        return None
    return tuple(os.fsdecode(name) for name in raw.split(b"\0") if name)


def committed_links(root: Path, topic: Topic, revision: str) -> set[str] | None:
    """Read one committed handover at its original path, never historical evidence files."""
    name = f"docs/research/work/{topic.name}.md"
    try:
        entry = git(root, "ls-tree", "-lz", revision, "--", name)
        info, _, path = entry.partition(b"\t")
        mode, kind, oid, size = info.split()
        if (mode not in (b"100644", b"100755") or kind != b"blob" or path != os.fsencode(name) + b"\0"
                or int(size) > 1_048_576):
            return None
        body = git(root, "cat-file", "blob", oid.decode("ascii")).decode("utf-8")
        parts = re.split(r"^## ([^\n]+)\n", body, flags=re.M)
        if tuple(parts[1::2]) != SECTIONS:
            return None
        links, _, _ = local_evidence(parts[2], root / name, root, partial=True, committed=True)
        return set(links)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def history_note(topic: Topic, paths: tuple[str, ...] | None, *, root: Path | None = None) -> str:
    scope = f"Local evidence links: {len(topic.evidence)}. External links unverified: {topic.external}."
    if paths is None:
        return f"{scope} History comparison unavailable at {topic.revision[:12]}. Check the recorded edition."
    linked = set(topic.evidence)
    notes = []
    if root is not None:
        for label, revision in (("review", topic.revision), ("HEAD", "HEAD")):
            prior = committed_links(root, topic, revision)
            if prior is None:
                notes.append(f"Cannot recover {label} evidence list. Check the handover history.")
                continue
            dropped = sorted(prior - set(topic.evidence))
            added = sorted(set(topic.evidence) - prior)
            if dropped:
                notes.append(f"Recheck links omitted since {label}: " + ", ".join(dropped))
            if added:
                notes.append(f"Added local links since {label}: {len(added)}.")
            linked.update(prior)
    touched = sorted(item for item in linked if any(p == item or p.startswith(item + "/") for p in paths))
    if touched:
        notes.append("Recheck changed evidence at HEAD: " + ", ".join(touched))
    if notes:
        return " ".join((scope, *notes))
    return f"{scope} Committed local evidence paths unchanged since {topic.revision[:12]}."


REGISTER = ("topic", "study", "revision", "design", "sha256", "next_check")


@dataclass(frozen=True)
class Study:
    topic: str
    study: str
    revision: str
    design: str
    sha256: str
    next_check: str

    def location(self) -> str:
        return f"https://github.com/siyulai21/tephra-fallout-isopachs/blob/{self.revision}/{self.design}"

    def state(self, root: Path) -> str:
        """Read only a public design in this checkout. Do not follow symbolic links."""
        path = root
        try:
            for part in self.design.split("/"):
                path = path / part
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode):
                    return "symbolic link skipped"
            if not stat.S_ISREG(info.st_mode):
                return "non-file skipped"
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(65536), b""):
                    digest.update(chunk)
        except FileNotFoundError:
            return "absent here"
        except NotADirectoryError:
            return "non-file skipped"
        except OSError:
            return "unreadable"
        return "matches here" if digest.hexdigest() == self.sha256 else "differs here"


def register_line(data: bytes, count: int) -> str:
    return f"Study register · {count} designs · SHA-256 `{hashlib.sha256(data).hexdigest()}`"


def registered(
    topics: list[Topic], root: Path = ROOT, *, require_receipt: bool = False
) -> list[Study]:
    """Check one complete byte stream before filtering, even for a single topic."""
    directory = root.resolve() / "docs/research"
    path = directory / "study-register.csv"
    index = directory / "README.md"
    if any(p.is_symlink() for p in (directory.parent, directory, path, index)):
        raise ValueError("Symbolic link in study register or agenda path")
    if not path.is_file() or not index.is_file():
        raise ValueError("Expected a regular study register and agenda")
    data = path.read_bytes()
    names = {t.name for t in topics}
    plans = []
    keys = set()
    with StringIO(data.decode("utf-8"), newline="") as src:
        reader = csv.reader(src, strict=True)
        if tuple(next(reader, [])) != REGISTER:
            raise ValueError(f"Invalid columns in {path}")
        for row in reader:
            if len(row) != len(REGISTER) or not all(x and x.strip() == x and x.isprintable() for x in row):
                raise ValueError(f"Invalid study at line {reader.line_num}")
            plan = Study(*row)
            key = (plan.design, plan.revision)
            if (
                plan.topic not in names
                or not re.fullmatch("[0-9a-f]{40}", plan.revision)
                or not re.fullmatch("[0-9a-f]{64}", plan.sha256)
                or not re.fullmatch(
                    r"(?:comparisons|data/(?:sources|audits))/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.md",
                    plan.design,
                )
                or key in keys
            ):
                raise ValueError(
                    f"Check topic, hashes and public design path at {path} line {reader.line_num}"
                )
            keys.add(key)
            plans.append(plan)
    lines = [s for s in index.read_text(encoding="utf-8").splitlines() if s.startswith("Study register ·")]
    receipt = register_line(data, len(plans))
    if lines and lines != [receipt]:
        raise ValueError(
            f"Study register differs from the agenda receipt. Read {receipt}. "
            "Check for missing designs or amendments against a trusted edition before using a subset"
        )
    if not lines:
        # Editions produced before receipts can still be inspected offline.
        message = "No study register receipt in the agenda. Coverage unverified. Check a trusted edition"
        if require_receipt:
            raise ValueError(message)
        print(f"{message}. Read {receipt}.", file=sys.stderr)
    if require_receipt:
        print(receipt)
    return plans


def warn_editions(plans: list[Study], selected: set[Study]):
    """Flag other registrations without adding an uncited edition to the selection."""
    paths = {p.design for p in selected}
    for line, plan in enumerate(plans, 2):
        if plan.design in paths and plan not in selected:
            print(
                f"Outside this selection, study-register.csv line {line} has another revision. "
                f"Check its scope with --find {plan.design}",
                file=sys.stderr,
            )


def cited_plans(topic: Topic, plans: list[Study], *, warn=True) -> list[Study]:
    """Recover exact pinned citations even when their Markdown formatting changes.

    Count a literal citation conservatively, including reference definitions
    and explanatory text. A path alone or a different revision cannot supply
    the same amendment. The register has only simple ASCII Markdown paths.
    """
    urls = {
        u.rstrip(".,;:!*") for u in re.findall(r"""(?<![\w/.?=+&-])(https://[^\s<>)\]"'`#]+)""", topic.text)
    }
    cited = [p for p in plans if p.topic != topic.name and p.location() in urls]
    if warn:
        warn_editions(plans, {p for p in plans if p.topic == topic.name}.union(cited))
    return cited


def show_plan(plan: Study, root: Path):
    print(f"   {plan.study}  [design {plan.state(root)}]")
    print(f"   {plan.next_check}")
    print(f"   {plan.location()}")


def show_studies(topic: Topic, plans: list[Study], root: Path = ROOT):
    for plan in plans:
        if plan.topic == topic.name:
            show_plan(plan, root)


def show_triage(topic: Topic, plans: list[Study], root: Path, *, detail: bool):
    """Report design bytes in a reduced checkout. Links to other topics do not change filing."""
    print(
        f"   Missing Evidence links {len(topic.missing)}/{len(topic.evidence)}, "
        f"other missing paths {len(topic.missing_steps)}, external Evidence links unverified {topic.external}."
    )
    for heading, selected in (
        ("Filed here", {p for p in plans if p.topic == topic.name}),
        ("Cited here and filed elsewhere", set(cited_plans(topic, plans, warn=detail))),
    ):
        if not selected:
            if heading == "Filed here":
                print("   No designs filed here.")
            continue
        groups: dict[str, list[str]] = {}
        # Strict register validation excludes embedded newlines and blank records.
        for line, plan in enumerate(plans, 2):
            if plan in selected:
                key = plan.state(root)
                groups.setdefault(key, []).append(f"{line} [{plan.topic}] {plan.study}")
        print("   " + heading + " · " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
        if detail:
            for state, designs in groups.items():
                for name in designs:
                    print(f"      {state} · {name}")


def searchable(text: str) -> str:
    """Ignore capitalization, combining accents and punctuation in aliases."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in letters).split())


# Selected short checks with explicit prerequisites. Keep paths fixed so
# that availability never probes a result path from a free-form query.
_CALBUCO = "comparisons/wrapped-angular-covariance/calibration/calbuco-2015/"
_QUALIFIERS = _CALBUCO + "qualifiers/"
_ENCO = "comparisons/wrapped-angular-covariance/enco-convex-volume/"
_INSTRUMENT = "comparisons/wrapped-angular-covariance/calibration/instrument/"
_ASH = "data/audits/aniakchak-1931/ash/"
_FOLDS = "comparisons/wrapped-angular-covariance/fold-independence/"
_REPORTS = "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/"
_MEANS = (_REPORTS + "fields.csv", _REPORTS + "receipt.json", _REPORTS + "information/PLAN.md")
EXAMPLES = (
    (
        "Synthetic",
        "volume",
        "How much information comes from measured depths versus detecting ash?",
        "wrapped_angular/volume_detection.py",
        _MEANS
        + tuple(
            _REPORTS + "information/" + k + ".csv"
            for k in ("stations", "rings", "coverage", "shifts", "profiled", "common")
        ),
    ),
    (
        "Synthetic",
        "volume",
        "Can a missing report be treated as a non-detection?",
        "wrapped_angular/volume_effort.py",
        _MEANS
        + ("benchmarks/wrapped_angular/volume_detection.py", _REPORTS + "effort/PLAN.md")
        + tuple(_REPORTS + "effort/" + k + ".csv" for k in ("surveys", "gains", "gaps", "caps")),
    ),
    (
        "Synthetic",
        "volume",
        "Can visiting stations together change which survey is best?",
        "paired_visits.py",
        (),
    ),
    (
        "Synthetic",
        "volume",
        "Where does the preferred pair of sites change?",
        "paired_certificate.py",
        ("benchmarks/paired_visits.py",),
    ),
    (
        "Synthetic",
        "volume",
        "When do joint visits always improve separation within a pair?",
        "visit_order.py 2/3 7/18 1/2",
        (),
    ),
    ("Synthetic", "helens", "Can the same depth changes turn two rankings?", "target_robustness.py", ()),
    (
        "Synthetic",
        "prediction",
        "Can one station satisfy two opposing corrections?",
        "target_tradeoffs.py",
        ("benchmarks/target_robustness.py",),
    ),
    ("Synthetic", "prediction", "Can pooling refitted predictions reverse a count?", "report_refitting.py", ()),
    ("Synthetic", "prediction", "Which assumptions fix the optimal prediction?", "report_extension.py", ()),
    ("Synthetic", "andes", "What do pairs imply about simultaneous reports?", "report_moments.py", ()),
    ("Synthetic", "andes", "Does a named subset answer a survey-wide question?", "report_selection.py", ()),
    (
        "Synthetic",
        "trials",
        "Can correcting a ceiling improve volume but worsen a footprint?",
        "wrapped_angular/instrument_audit.py",
        (_INSTRUMENT + "units.csv", _INSTRUMENT + "resolution.csv"),
    ),
    (
        "Synthetic",
        "trials",
        "Does pooling areas change the answer when all thresholds count?",
        "wrapped_angular/lattice_loss.py",
        ("benchmarks/wrapped_angular/ordinal_audit.py", _INSTRUMENT + "lattice/areas.csv"),
    ),
    (
        "Synthetic",
        "trials",
        "Which footprint changes persist across pairs of grids?",
        "wrapped_angular/ordinal_audit.py",
        (
            _INSTRUMENT + "lattice/ordinal.zip",
            _INSTRUMENT + "lattice/tables/shift_changes.csv.gz",
            _INSTRUMENT + "lattice/tables/pair_changes.csv",
            _INSTRUMENT + "lattice/tables/sensitivity.csv",
            _INSTRUMENT + "lattice/tables/persistence.csv",
        ),
    ),
    (
        "Synthetic",
        "extent",
        "Does perfect contour overlap identify the better map?",
        "contour_error.py",
        (),
    ),
    (
        "Synthetic",
        "extent",
        "Can an independent calculation certify the contour counterexample?",
        "contour_check.py",
        (),
    ),
    (
        "Synthetic",
        "extent",
        "Which error limits depend on variation within a pixel?",
        "paired_isopachs.py",
        (),
    ),
    (
        "Synthetic",
        "extent",
        "Do enumerated pixel cases agree with the spatial error bounds?",
        "paired_check.py --quick",
        ("benchmarks/paired_isopachs.py",),
    ),
    (
        "Synthetic",
        "extent",
        "Can grid refinement move a footprint without changing any areas?",
        "nested_isopachs.py",
        (),
    ),
    ("Synthetic", "numerics", "Can two grids both miss a positive patch?", "polar_area.py", ()),
    (
        "Synthetic",
        "volume",
        "Can a Gaussian log-amplitude rule out a proposed mean and quantile?",
        "wrapped_angular/enco_quantile_share.py",
        (),
    ),
    (
        "Historical",
        "volume",
        "What probability of a volume contrast is forced by the Enco tail bounds?",
        "wrapped_angular/enco_coupling.py",
        (_ENCO + "decisions.csv",),
    ),
    (
        "Historical",
        "andes",
        "Which Calbuco comparison uses the signed limits?",
        "calbuco_signed_results.py --tables-only",
        (
            "data/audits/calbuco-2015/wrapped-sensitivity.csv",
            _CALBUCO + "sources/README.md",
            _CALBUCO + "ledger/decisions.csv",
            _QUALIFIERS + "PLAN.md",
        )
        + tuple(
            _QUALIFIERS + key + ".csv"
            for key in ("cases", "rings", "probes", "historical", "contrasts", "interaction")
        )
        + tuple(
            _QUALIFIERS + "fits/" + key + "-p12.json"
            for key in ("inherited", "upper", "lower", "signed", "extra", "extra-public")
        ),
    ),
    (
        "Historical",
        "tambora",
        "Can changing two report types change the training set?",
        "wrapped_angular/holdout_receipts.py --tambora",
        (
            _FOLDS + "evidence.json",
            _FOLDS + "cases/tambora.json",
            "data/inputs/tambora-supplied-observations.csv",
            "eruptions/tambora/results/wrapped-angular-covariance/partitions.json",
        ),
    ),
    (
        "Historical",
        "alaska",
        "Which omitted bed controls a large angular gap?",
        "aniakchak_1931_arcs.py",
        (
            "data/inputs/aniakchak-1931-t1-nicholson-2003-reported.csv",
            _ASH + "sites.csv",
            _ASH + "deletions.csv",
        ),
    ),
    (
        "Historical",
        "reclus",
        "Do two readings of the same illustration imply the same volume floor?",
        "andes_reclus_drawing.py --exact",
        (
            "data/sources/reclus-r1/S11-F7.csv",
            "data/sources/reclus-r1/S11-F7-b.csv",
            "data/audits/reclus-r1/volume-check/exact.csv",
        ),
    ),
)


# Keep each experiment beside the proposed test in the short guide. The
# identifier is the executable filename without flags. Search even if a
# reduced handover omits the script, but only list the example commands
# in --available after checking their individual prerequisites.
_SHORT = "docs/research/SHORT.md"
_THREE = "A three-site calculation with no case files"
GUIDES = {
    "paired_visits": "Test what a second visit reveals",
    "paired_certificate": "Test what a second visit reveals",
    "visit_order": "Test what a second visit reveals",
    "volume_detection": "Test how the source of information changes with a free parameter",
    "volume_effort": "Distinguish an unvisited site from a missing result",
    "report_moments": "Check a named pattern against the survey count",
    "report_selection": "Check a named pattern against the survey count",
    "report_refitting": "Check predictions trained on other stations",
    "report_extension": "Check predictions trained on other stations",
    "target_robustness": "Check the same change in two test sets",
    "target_tradeoffs": "Check the same change in two test sets",
    "instrument_audit": "Check what a correct volume can hide",
    "ordinal_audit": "Check what a correct volume can hide",
    "lattice_loss": "Choose the cost before combining levels",
    "calbuco_signed_results": "Check a claim about the Calbuco deposit",
    "enco_coupling": "Audit an implication of two historical models",
    "enco_quantile_share": "Check whether two reported volume summaries can coexist",
    "contour_check": "Check what a perfect isopach can hide",
    "paired_check": "Check what a perfect isopach can hide",
    "contour_error": "Check what a perfect isopach can hide",
    "paired_isopachs": "Check what a perfect isopach can hide",
    "nested_isopachs": "Move the footprint while retaining every coarse knot",
    "polar_area": "Measure a patch missed by angular sampling",
    "holdout_receipts": "Trace a change in the training data",
    "aniakchak_1931_arcs": "Identify the section that controls an angular gap",
    "andes_reclus_drawing": "Check an illustration without fitting a surface",
}


# Index concepts explicitly. Never scrape method text, private files, named source
# tables, code or protected outputs to answer a search in the public handover.
CONCEPTS = {
    "paired_visits": ("shared routes", "paired searches", "missing visits", "itinerary", "hidden visits"),
    "paired_certificate": ("design reversal", "two global minima", "joint visit probability"),
    "visit_order": ("visit order", "simultaneous visits", "coordinated searches", "independent visits"),
    "report_moments": (
        "conditional independence",
        "continuous check",
        "continuous log thickness",
        "common reporting error",
        "shared observation error",
        "shared normal",
        "different thresholds",
        "common errors",
        "joint reports",
        "pairwise independence",
        "sharp bounds",
    ),
    "volume_detection": ("detection information", "rival amplitude", "reported information"),
    "volume_effort": (
        "survey effort",
        "missing limits",
        "unvisited sites",
        "visit probability",
        "missing reports",
        "missing non-detections",
        "retention probability",
        "omitted results",
        "sampling frame",
        "reporting thresholds",
    ),
    "report_selection": (
        "preselection",
        "proper marginals",
        "seven-site distributions",
        "post hoc pattern",
        "named pattern",
        "count tail",
        "conditional count",
        "four negative reports",
        "four negatives",
        "raw negative signs",
    ),
    "report_refitting": (
        "same counts",
        "proper marginals",
        "seven-site distributions",
        "count distribution",
        "regional costs",
        "regional weighting",
        "error moments",
        "overlapping training sets",
        "cross-fitting",
    ),
    "report_extension": (
        "asymmetric loss",
        "conditional tie",
        "exchangeability",
        "finite extension",
        "unequal costs",
    ),
    "target_robustness": ("common multiplier", "shared site list", "paired forecasts", "shared correction"),
    "target_tradeoffs": ("opposing corrections", "two masks", "independent replacements"),
    "instrument_audit": ("instrument saturation", "clipping", "regional error"),
    "ordinal_audit": ("grid shifts", "alignment sensitivity", "grid stability"),
    "lattice_loss": ("spatial price", "false alarm", "pooled overlap", "area costs"),
    "calbuco_signed_results": (
        "Van Eaton",
        "opposed limits",
        "Calbuco 2015",
        "Table S3",
        "V-Cz.9",
        "V-Cz.17",
        "V-Cz.18",
        "V-Cz.19",
        "V-Cz.n.a.1",
        "V-Cz.n.a.2",
        "V-CAL002",
        "V-CAL022",
        "V-CAL039",
        "V-CAL044",
    ),
    "enco_coupling": ("couplings", "volume ratio", "survival bounds", "normalized volume"),
    "enco_quantile_share": ("Enco", "mean volume", "volume quantile", "log amplitude"),
    "contour_check": ("perfect overlap", "radial maps", "independent contour check"),
    "paired_check": ("pixel variation", "contour maps", "enumeration"),
    "contour_error": ("perfect overlap", "footprint error", "unsampled levels"),
    "nested_isopachs": (
        "equal areas",
        "identical areas",
        "moving peak",
        "nested grids",
        "overlap bound",
        "intersection over union",
        "IoU",
        "angular refinement",
        "grid refinement",
        "fixed footprint area",
        "displaced fallout",
    ),
    "polar_area": (
        "polar quadrature",
        "bilinear interpolation",
        "grid sensitivity",
        "absolute tolerance",
        "area bounds",
        "threshold plateau",
        "superlevel area",
    ),
    "paired_isopachs": ("pixel variation", "spatial error bounds", "contour maps"),
    "holdout_receipts": ("buffer membership", "geographic block", "report type"),
    "aniakchak_1931_arcs": ("station bearings", "omission sets", "retained endpoints"),
    "andes_reclus_drawing": ("volume floor", "drawing uncertainty", "illustration"),
}


def example_terms(name: str, question: str, entry: str) -> tuple[str, ...]:
    key = method(entry)
    return name, question, "python -IS benchmarks/" + entry, guide_link(GUIDES[key]), *CONCEPTS.get(key, ())


def guide_link(title: str) -> str:
    # These headings contain only plain words and hyphens.
    return f"{_SHORT}#{title.lower().replace(' ', '-')}"


def method(entry: str) -> str:
    return Path(entry.split()[0]).stem


def topic_command(name: str) -> str:
    return f"python -IS scripts/research_brief.py --partial --topic {name}"


def available(root: Path, name: str) -> bool:
    """Only test named regular files. Do not traverse symbolic links."""
    path = root
    try:
        for part in name.split("/"):
            path = path / part
            if path.is_symlink():
                return False
        return path.is_file()
    except OSError:
        return False


_MISSING_GUIDE = "Guide links point to docs/research/SHORT.md, which is absent from this copy."


def choices(root: Path, topics: list[Topic]) -> list[str]:
    """Suggest entry points using local presence, without reading or running examples."""
    notes = [
        "Examples in agenda order. File presence only. No checks have run.",
        "Review the agenda, trust, permissions and study status before using any example.",
        "These are reproduction checks. Look up proposed extensions before treating them as open.",
    ]
    count = 0
    for topic in topics:
        shown = False
        for kind, name, question, entry, sources in EXAMPLES:
            if topic.name != name:
                continue
            script = "benchmarks/" + entry.split()[0]
            if not all(available(root, f) for f in (script, *sources)):
                continue
            if not shown:
                notes.append(f"Review {name} with {topic_command(name)}")
                shown = True
            key = method(entry)
            notes.append(f"{kind} / {name} / {key}   {question}")
            notes.append(f"    python -IS benchmarks/{entry}")
            notes.append(f"    {guide_link(GUIDES[key])}")
            count += 1
    if not count:
        notes.append("No complete example in this short list. The agenda can still support original work.")
        notes.append(
            "Read Next test and Decision for a feasible topic. Identify one assumption you can test "
            "with a derivation or a synthetic counterexample. Record what still needs observations."
        )
    if available(root, _SHORT):
        notes.append(f"With the agenda alone, try the three-site calculation in {guide_link(_THREE)}.")
    else:
        notes.append(_MISSING_GUIDE)
    if available(root, "docs/research/field-candidates.json"):
        notes.append(
            "The field roster lists intended inputs. Verifying them needs the field reader and case files."
        )
    if available(root, "docs/research/study-register.csv"):
        notes.append("Search related work with python -IS scripts/research_brief.py --partial --find PHRASE")
    notes.append("A missing design may be on another revision. Check its registered path before replicating.")
    return notes


def matcher(query: str):
    """For a numeric query, allow separators at transitions between letters and digits.

    Preserve digit blocks (including leading zeroes) and require whole
    outside tokens. S-22 then matches S22 but not 'sites 229'. A name
    without digits still supports an ordinary substring search.
    """
    phrase = searchable(query)
    if not phrase:
        raise ValueError("Supply a name, location, method or study term")
    if not any(c.isdecimal() for c in phrase):
        return lambda text: phrase in searchable(text)
    runs = re.findall(r"[^\d ]+|\d+", phrase)
    pattern = [r"(?<!\S)", re.escape(runs[0])]
    for last, item in zip(runs, runs[1:]):
        pattern.extend((" ?" if last.isdecimal() != item.isdecimal() else " ", re.escape(item)))
    needle = re.compile("".join(pattern) + r"(?!\S)")
    return lambda text: needle.search(searchable(text)) is not None


def find_related(topics: list[Topic], plans: list[Study], query: str, root: Path = ROOT):
    """Search the briefs, register and example index without reading outcomes."""
    contains = matcher(query)
    matches = [p for p in plans if any(contains(t) for t in (p.topic, p.study, p.next_check, p.design))]
    warn_editions(plans, set(matches))
    hits = examples = 0
    for topic in topics:
        linked = [p for p in matches if p.topic == topic.name]
        direct = contains(topic.text) or contains(topic.name)
        questions = [
            (kind, question, method(entry))
            for kind, name, question, entry, _ in EXAMPLES
            if name == topic.name and any(contains(term) for term in example_terms(name, question, entry))
        ]
        if direct or linked or questions:
            hits += int(direct)
            print(f"{topic.name}  {topic.title}")
            if direct:
                print(f"   Handover match in docs/research/work/{topic.name}.md")
            show_studies(topic, linked, root)
            if questions:
                print(f"   {topic_command(topic.name)}")
                for kind, question, key in questions:
                    print(f"   {kind} example / {key}   {question}")
                    print(f"       {guide_link(GUIDES[key])}")
                    examples += 1
    if any(contains(term) for term in (guide_link(_THREE), "continuous check", "pairwise independence")):
        print(f"Agenda example   {guide_link(_THREE)}")
        examples += 1
    print(f"Matched {hits}/{len(topics)} handovers and {len(matches)}/{len(plans)} registered designs.")
    if examples:
        print(f"Found {examples} in the example index. Use --available to check for local files.")
        print("The examples are reproduction checks. Verify the status of any proposed extension separately.")
        if not available(root, _SHORT):
            print(_MISSING_GUIDE)
    print("The public search excludes private handovers. Check them separately where authorized.")
    print("Search aliases and open reviews too. Matches and missing entries do not establish status.")
    print("This search leaves observation tables unopened.")
    if available(root, "scripts/research_sites.py") and available(root, "data/datasets.json"):
        print("Preview paths for an authorized case with python -IS scripts/research_sites.py --case SLUG --files")
    else:
        print("See docs/research/WORKFLOW.md for station lookup in an authorized checkout.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    focus = parser.add_mutually_exclusive_group()
    focus.add_argument(
        "--available",
        action="store_true",
        help="List selected questions with local example files. Allows partial copies.",
    )
    focus.add_argument("--topic", help="Read one handover by its short name")
    focus.add_argument(
        "--check-register", action="store_true",
        help="Require the complete study register to match its agenda receipt. Allows partial copies.",
    )
    focus.add_argument(
        "--find",
        metavar="PHRASE",
        help="Search handovers, registered designs, example questions and selected concepts across topics",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Read a partial checkout with a complete agenda. Report absent evidence links.",
    )
    parser.add_argument("--changes", action="store_true", help="Compare linked evidence with committed HEAD")
    parser.add_argument(
        "--plans", action="store_true", help="Show registered designs, including work on separate branches"
    )
    parser.add_argument(
        "--triage",
        action="store_true",
        help="Summarize coverage of registered designs offline. Add --topic NAME for CSV lines and titles.",
    )
    args = parser.parse_args()
    if args.triage and (
        args.available or args.check_register or args.find is not None or args.plans or args.changes
    ):
        parser.error("Use --triage alone or with --topic NAME. Inspect other modes separately.")
    if args.find is not None and args.changes:
        parser.error("Select a matching topic first, then use --changes with that topic.")
    if (args.available or args.check_register) and (args.plans or args.changes):
        parser.error("Use --available or --check-register separately from --plans and --changes.")
    try:
        topics = agenda(partial=args.partial or args.available or args.check_register or args.triage)
    except (OSError, ValueError) as exc:
        hint = (
            " For a deliberately reduced copy use --partial or --available."
            if "missing evidence path" in str(exc)
            else ""
        )
        parser.error(f"{exc}.{hint} Use docs/research/README.md to find intact topics.")
    if args.available:
        print("\n".join(choices(ROOT, topics)))
        return
    if args.topic is not None and args.topic not in {t.name for t in topics}:
        parser.error("Choose one of " + ", ".join(t.name for t in topics))
    plans = []
    if args.plans or args.find is not None or args.check_register or args.triage:
        try:
            plans = registered(topics, require_receipt=args.check_register or args.triage)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(
                f"{exc}. Inspect docs/research/study-register.csv or use --partial alone to read the agenda."
            )
    if args.check_register:
        print("Register matches this agenda. Check revision, authority and study status separately.")
        return
    if args.triage:
        print(
            "Local coverage only. Directories can be incomplete. "
            "A matching design hash leaves study status unverified."
        )
    elif args.partial:
        print(
            "Partial checkout. Only direct local links are checked for presence. "
            "Directories can be incomplete. Verify the full tree before release. "
            "Keep the existing review date for a partial contribution. Use --available separately for examples."
        )
    if args.find is not None:
        try:
            find_related(topics, plans, args.find)
        except ValueError as exc:
            parser.error(str(exc))
        return
    comparisons = {}
    for rank, topic in enumerate(topics, 1):
        if args.topic and topic.name != args.topic:
            continue
        if args.topic and not args.triage:
            print(topic.text.rstrip())
        else:
            print(f"{rank}. {topic.name}  [{topic.reviewed}]  {topic.title}")
            if topic.checkpoint:
                print(f"   {topic.checkpoint}")
            print(f"   {topic.action}")
        if args.triage:
            show_triage(topic, plans, ROOT, detail=bool(args.topic))
            continue
        if args.partial:
            print(f"   Absent local evidence links: {len(topic.missing)} of {len(topic.evidence)}.")
            if args.topic:
                for item in dict.fromkeys(topic.missing):
                    print(f"   Missing from checkout: {item}")
            if topic.missing_steps:
                print(f"   Other missing local paths by section: {len(topic.missing_steps)}.")
                if args.topic:
                    for name, item in topic.missing_steps:
                        print(f"   {name} / {item}")
        if args.changes:
            if topic.revision not in comparisons:
                comparisons[topic.revision] = changes(ROOT, topic.revision)
            print("   " + history_note(topic, comparisons[topic.revision], root=ROOT))
        if args.plans:
            show_studies(topic, plans)
            if args.topic and not any(p.topic == topic.name for p in plans):
                print("   No designs filed under this topic. Use --find to search across topics.")
            if args.topic:
                for plan in cited_plans(topic, plans):
                    print(f"   Linked from this handover, filed under {plan.topic}")
                    show_plan(plan, ROOT)
    if args.triage:
        print(
            "\nRead docs/research/SESSION.md. Check open reviews and authorized private handovers. "
            "Use --partial --topic NAME --plans separately for warnings, versions and evidence paths."
        )
        return
    print(
        "\nRead docs/research/SESSION.md. Check local changes, open reviews and scientific warnings separately."
    )
    if args.plans:
        print(
            "These are selected design files. Presence, absence or a matching hash cannot establish study status."
        )
    else:
        print("Add --plans for registered designs. Use --find PHRASE across all topics before a new study.")
    if args.changes:
        print(
            "Only direct local Evidence links are compared. Uncommitted data edits, remote and indirect "
            "changes are outside this check."
        )


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        # The caller has enough text, e.g. when inspecting an agenda with head.
        import sys

        sys.stdout = None
