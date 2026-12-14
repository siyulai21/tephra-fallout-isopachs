"""Read the research agenda offline, including from a source export. No scientific imports."""

import argparse
import csv
import hashlib
from dataclasses import dataclass
from datetime import date
import os
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ("Evidence", "Next test", "Decision", "Recovery")
TOPIC = re.compile(r"\]\(work/([a-z][a-z0-9-]*)\.md\)")
REVIEW = re.compile(r"^Reviewed (\d{4}-\d{2}-\d{2}) UTC at `([a-f0-9]{40})`\.$", re.M)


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


def local_evidence(
    section: str, path: Path, root: Path, *, partial: bool
) -> tuple[tuple[str, ...], int, tuple[str, ...]]:
    """Resolve plain Markdown evidence links without opening data, receipts or websites."""
    links = []
    missing = []
    external = 0
    for target in re.findall(r"\]\(([^ )\n]+)\)", section):
        url = urlsplit(target)
        if url.scheme or url.netloc:
            external += 1
            continue
        if not url.path:
            continue
        decoded = Path(unquote(url.path))
        if decoded.is_absolute():
            raise ValueError(f"{path.name}: expected a relative evidence path {target}")
        location = (path.parent / decoded).resolve()
        if not location.is_relative_to(root):
            raise ValueError(f"{path.name}: external evidence path {target}")
        item = location.relative_to(root).as_posix()
        if not location.exists():
            if not partial:
                raise ValueError(f"{path.name}: missing evidence path {target}")
            missing.append(item)
        links.append(item)
    if not links:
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
    return Topic(
        path.stem, title[1], day, revision, parts[4].strip().splitlines()[0], evidence, external, body, missing
    )


def agenda(root: Path = ROOT, *, partial: bool = False) -> list[Topic]:
    directory = root.resolve() / "docs/research"
    names = TOPIC.findall((directory / "README.md").read_text(encoding="utf-8"))
    paths = {p.stem: p for p in (directory / "work").glob("*.md")}
    if not names or len(set(names)) != len(names):
        raise ValueError("List each work handover once in agenda order")
    if set(names) != set(paths):
        raise ValueError(f"Agenda and handovers differ: {sorted(set(paths) ^ set(names))}")
    return [read_topic(paths[name], root.resolve(), partial=partial) for name in names]


def changes(root: Path, revision: str) -> tuple[str, ...] | None:
    """Compare two committed trees only. An export nested inside another checkout is still an export."""
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            [
                "git",
                "diff",
                "--name-only",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                "-z",
                revision,
                "HEAD",
                "--",
            ],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return tuple(os.fsdecode(name) for name in result.stdout.split(b"\0") if name)


def history_note(topic: Topic, paths: tuple[str, ...] | None) -> str:
    scope = f"Local evidence links: {len(topic.evidence)}. External links unverified: {topic.external}."
    if paths is None:
        return f"{scope} History comparison unavailable at {topic.revision[:12]}. Check the recorded edition."
    touched = [item for item in topic.evidence if any(p == item or p.startswith(item + "/") for p in paths)]
    if touched:
        return f"{scope} Recheck changed evidence at HEAD: " + ", ".join(touched)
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
        for part in self.design.split("/"):
            path = path / part
            if path.is_symlink():
                return "symbolic link skipped"
        try:
            if not path.is_file():
                return "absent here"
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return "unreadable"
        return "matches here" if checksum == self.sha256 else "differs here"


def registered(topics: list[Topic], root: Path = ROOT) -> list[Study]:
    """Read an explicitly selected set of study anchors, including unmerged designs."""
    path = root / "docs" / "research" / "study-register.csv"
    names = {t.name for t in topics}
    plans = []
    keys = set()
    with path.open(encoding="utf-8", newline="") as src:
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
    return plans


def show_studies(topic: Topic, plans: list[Study], root: Path = ROOT):
    for plan in plans:
        if plan.topic == topic.name:
            print(f"   {plan.study}  [design {plan.state(root)}]")
            print(f"   {plan.next_check}")
            print(f"   {plan.location()}")


def searchable(text: str) -> str:
    """Ignore capitalization, combining accents and punctuation in aliases."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in letters).split())


def find_related(topics: list[Topic], plans: list[Study], query: str, root: Path = ROOT):
    """Search the text of the briefs and the register, never the linked outcomes."""
    phrase = searchable(query)
    if not phrase:
        raise ValueError("Supply a name, location, method or study term")
    matches = [
        p for p in plans if any(phrase in searchable(t) for t in (p.topic, p.study, p.next_check, p.design))
    ]
    hits = 0
    for topic in topics:
        linked = [p for p in matches if p.topic == topic.name]
        direct = phrase in searchable(topic.text) or phrase in searchable(topic.name)
        if direct or linked:
            hits += int(direct)
            print(f"{topic.name}  {topic.title}")
            if direct:
                print(f"   Handover match in docs/research/work/{topic.name}.md")
            show_studies(topic, linked, root)
    print(f"Matched {hits}/{len(topics)} handovers and {len(matches)}/{len(plans)} registered designs.")
    print("Search aliases and open reviews too. Matches and missing entries do not establish status.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    focus = parser.add_mutually_exclusive_group()
    focus.add_argument("--topic", help="Read one handover by its short name")
    focus.add_argument(
        "--find", metavar="PHRASE", help="Search handovers and registered designs across topics"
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
    args = parser.parse_args()
    if args.find is not None and args.changes:
        parser.error("Select a matching topic first, then use --changes with that topic.")
    try:
        topics = agenda(partial=args.partial)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc}. Use docs/research/README.md to find intact topics.")
    if args.topic and args.topic not in {t.name for t in topics}:
        parser.error("Choose one of " + ", ".join(t.name for t in topics))
    plans = []
    if args.plans or args.find is not None:
        try:
            plans = registered(topics)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(
                f"{exc}. Inspect docs/research/study-register.csv or omit --plans and --find to read the agenda."
            )
    if args.partial:
        print(
            "Partial checkout. Only the presence of direct Evidence paths is checked. "
            "Directories can be incomplete. Verify the full tree before release."
        )
    if args.find is not None:
        try:
            find_related(topics, plans, args.find)
        except ValueError as exc:
            parser.error(str(exc))
        return
    comparisons = {}
    for rank, topic in enumerate(topics, 1):
        if args.topic:
            if topic.name != args.topic:
                continue
            print(topic.text.rstrip())
        else:
            print(f"{rank}. {topic.name}  [{topic.reviewed}]  {topic.title}\n   {topic.action}")
        if args.partial:
            print(f"   Absent local evidence links: {len(topic.missing)} of {len(topic.evidence)}.")
            if args.topic:
                for item in dict.fromkeys(topic.missing):
                    print(f"   Missing from checkout: {item}")
        if args.changes:
            if topic.revision not in comparisons:
                comparisons[topic.revision] = changes(ROOT, topic.revision)
            print("   " + history_note(topic, comparisons[topic.revision]))
        if args.plans:
            show_studies(topic, plans)
            if args.topic and not any(p.topic == topic.name for p in plans):
                print("   No designs filed under this topic. Use --find to search across topics.")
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
            "Only direct local Evidence links are compared. Uncommitted, remote and indirect changes are outside this check."
        )


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        # The caller has enough text, e.g. when inspecting an agenda with head.
        import sys

        sys.stdout = None
