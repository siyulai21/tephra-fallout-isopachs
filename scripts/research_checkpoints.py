"""Compare research inputs and locate explicitly named checkpoints without opening their contents.

An extension of research_history. All Git operations use the same offline
helper. The private checkpoint list is separate from the study register.
"""

import csv
from hashlib import sha256
from io import StringIO
import re
import subprocess

if __package__:
    from .research_brief import git
else:
    from research_brief import git

OID = re.compile(r"[0-9a-f]{40}")
REGULAR = {b"100644", b"100755"}
DIRECTORY = "docs/research/"
REQUIRED = {"AGENTS.md", DIRECTORY + "README.md", DIRECTORY + "SESSION.md", DIRECTORY + "study-register.csv"}
OPTIONAL = {
    DIRECTORY + name
    for name in (
        "CHARTER.md",
        "CHECKPOINTS.md",
        "CONTINUITY.md",
        "DECISIONS.md",
        "FIELDS.md",
        "PLAN.md",
        "REVIEW.md",
        "SHORT.md",
        "STUDIES.md",
        "WORKFLOW.md",
        "field-candidates.json",
        "short-session.paths",
    )
}


def parse(raw):
    """Exact commit, literal regular file and optional expected Git blob ID."""
    if not raw.endswith(b"\n"):
        raise ValueError("Expected a complete checkpoint list ending in a newline")
    rows = csv.reader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if next(rows, []) != ["revision", "path", "blob"]:
        raise ValueError("Expected checkpoint CSV with revision,path,blob")
    result = {}
    for row in rows:
        if len(row) != 3:
            raise ValueError(f"Unexpected checkpoint columns at line {rows.line_num}")
        rev, path, expected = row
        if (
            not OID.fullmatch(rev)
            or (expected and not OID.fullmatch(expected))
            or not path.isprintable()
            or "\\" in path
            or ":" in path
            or any(
                part.strip() != part or part.casefold() in {"", ".", "..", ".git"} for part in path.split("/")
            )
            or (rev, path) in result
        ):
            raise ValueError(f"Check revision, path, blob or duplicate at line {rows.line_num}")
        result[rev, path] = expected
    if not result:
        raise ValueError("Empty checkpoint selection")
    return result


def tree(raw):
    for line in raw.split(b"\0"):
        if not line:
            continue
        info, path = line.split(b"\t", 1)
        mode, kind, oid = info.split()
        yield path.decode("utf-8", "surrogateescape"), (mode, kind, oid.decode("ascii"))


def regular(entry):
    mode, kind, _ = entry
    return mode in REGULAR and kind == b"blob"


def guidance(root, branch, heads, known, topics):
    """Only the named standing instructions, full agenda, register and topic files."""
    if branch not in heads:
        raise ValueError("Selected branch is absent from the supplied listing")
    rev = heads[branch]
    result = dict(branch=branch, revision=rev, verified=False, files=[])
    if rev not in known:
        return dict(result, state="missing commit")
    try:
        raw = git(root, "ls-tree", "-r", "-t", "-z", rev, "--", "AGENTS.md", DIRECTORY.rstrip("/"))
    except subprocess.CalledProcessError:
        return dict(result, state="tree unavailable")

    files = dict(tree(raw))
    work = {DIRECTORY + "work/" + t.name + ".md" for t in topics}
    wanted = REQUIRED | work | {p for p in files if re.fullmatch(r"docs/research/work/[^/]+\.md", p)}
    wanted.update(p for p in OPTIONAL if p in files or (root / p).exists() or (root / p).is_symlink())
    for path in sorted(wanted):
        p = root / path
        if path not in files:
            state = "absent at selected tip"
        elif not regular(files[path]):
            state = "not a regular file at selected tip"
        elif path not in REQUIRED | OPTIONAL | work:
            state = "outside working agenda"
        elif p.is_symlink() or not p.is_file():
            state = "no regular working file"
        else:
            # Agenda resolution has already rejected symlinks in parent directories.
            # Compare raw working bytes, without filters, index assumptions or writes.
            oid = (
                git(root, "hash-object", "--no-filters", "--stdin", data=p.read_bytes())
                .decode("ascii")
                .strip()
            )
            state = "matches" if oid == files[path][2] else "different bytes"
        result["files"].append(dict(path=path, state=state))
    ok = all(x["state"] == "matches" for x in result["files"])
    return dict(result, verified=ok, state="matches" if ok else "check edition")


def locate(root, revision, path):
    try:
        raw = git(root, "ls-tree", "-z", revision, "--", path)
    except subprocess.CalledProcessError:
        return "tree unavailable", None
    if not raw:
        return "absent path", None
    entries = list(tree(raw))
    if len(entries) != 1 or entries[0][0] != path or not regular(entries[0][1]):
        return "not a regular file", None
    return "regular file", entries[0][1][2]


def checkpoint(root, heads, known, seen, revision, path, expected):
    refs = seen.get(revision, [])
    if revision in known:
        state, oid = locate(root, revision, path)
    else:
        state, oid = "missing commit", None
    tips = {}
    if oid:
        # Query only type and ID. Do not ask for the contents of a result,
        # follow links, resolve LFS pointers or run working-tree filters.
        info = git(
            root, "cat-file", "--batch-check=%(objectname) %(objecttype)", data=(oid + "\n").encode("ascii")
        )
        if info != (oid + " blob\n").encode("ascii"):
            state = "blob unavailable"
        elif expected and expected != oid:
            state = "unexpected blob"
        else:
            state = "blob located"
        # A historical path and the latest path on a branch answer different
        # questions. Different tips may still share one commit.
        locations = {}
        for ref in refs:
            h = heads[ref]
            if h not in locations:
                kind, current = locate(root, h, path)
                locations[h] = (
                    kind if current is None else ("same blob" if current == oid else "different blob")
                )
            tips[ref] = locations[h]
    return dict(
        revision=revision,
        path=path,
        expected_blob=expected or None,
        blob=oid,
        state=state,
        tips=refs,
        tip_paths=tips,
        verified=bool(refs) and state == "blob located",
    )


def add_checks(root, report, heads, known, seen, topics, against, raw, requests):
    if against is not None:
        report["guidance"] = guidance(root, against, heads, known, topics)
    if raw is not None:
        report["checkpoints_sha256"] = sha256(raw).hexdigest()
        report["checkpoints"] = [
            checkpoint(root, heads, known, seen, rev, path, oid) for (rev, path), oid in requests.items()
        ]


def summarize_extra(report):
    if "guidance" in report:
        item = report["guidance"]
        print("Standing inputs", item["revision"], "·", item["state"], "·", len(item["files"]), "paths")
        for f in item["files"]:
            if f["state"] != "matches":
                print("  Check", ascii(f["path"]), f["state"])
    if "checkpoints" in report:
        print("Checkpoint selection SHA-256", report["checkpoints_sha256"])
        for n, row in enumerate(report["checkpoints"], 1):
            later = list(row["tip_paths"].values())
            print(
                "  Checkpoint",
                n,
                "·",
                "located and supported" if row["verified"] else "unresolved",
                "·",
                row["state"],
                "·",
                "supporting branches",
                len(row["tips"]),
                "·",
                "matching tip entries",
                later.count("same blob"),
            )
        print("Checkpoints use regular-file metadata and local object headers only.")
        print("Review later editions, missing tips, restrictions and content receipts before resuming.")
