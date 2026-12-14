"""Check whether the reviewed editions and registered designs can be recovered.

Use a saved branch listing and local Git objects only. The private report
includes branch names. Review the listing's origin, scope and date separately.
"""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

if __package__:
    from .research_brief import ROOT, agenda, cited_plans, registered
else:
    # The standalone form also works with -IS outside the repository.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from research_brief import ROOT, agenda, cited_plans, registered


def parse_heads(raw):
    """Keep untrusted ref names out of Git arguments and revision expressions."""
    heads = {}
    for line in raw.splitlines():
        match = re.fullmatch(rb"([a-f0-9]{40})\trefs/heads/([^\x00-\x20\x7f]+)", line)
        if not match:
            raise ValueError("Expected the literal output of git ls-remote --heads")
        name = match[2].decode("utf-8", "surrogateescape")
        if name in heads:
            raise ValueError("Duplicate branch in snapshot")
        heads[name] = match[1].decode("ascii")
    if not heads:
        raise ValueError("Empty head listing")
    return heads


def git(root, *args, data=b""):
    env = {
        **os.environ,
        "GIT_GRAFT_FILE": os.devnull,
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
        "GIT_SHALLOW_FILE",
    ):
        env.pop(name, None)
    return subprocess.run(
        [
            "git",
            "--no-lazy-fetch",
            "--no-replace-objects",
            "--literal-pathspecs",
            "-c",
            "advice.graftFileDeprecated=false",
            *args,
        ],
        input=data,
        capture_output=True,
        env=env,
        cwd=root,
        check=True,
    ).stdout


def commits(root, revisions):
    ids = sorted(set(revisions))
    data = b"".join((s + "\n").encode("ascii") for s in ids)
    raw = git(root, "cat-file", "--batch-check=%(objectname) %(objecttype)", data=data)
    known = set()
    for h, v in zip(ids, raw.decode("ascii").splitlines(), strict=True):
        if v == f"{h} commit":
            known.add(h)
        elif v != f"{h} missing":
            raise ValueError(f"Expected a commit at {h}")
    return known


def trace(root, heads, revisions, known):
    """A reverse topological pass accumulates supporting tips once per commit."""
    tips = sorted((n, h) for n, h in heads.items() if h in known)
    if not tips:
        return {}
    pending = {}
    for i, (_, h) in enumerate(tips):
        pending[h] = pending.get(h, 0) | (1 << i)
    data = "".join(c + "\n" for c in sorted(pending)).encode("ascii")
    rows = git(root, "rev-list", "--parents", "--topo-order", "--stdin", data=data)
    seen = {}
    for row in rows.decode("ascii").splitlines():
        h, *parents = row.split()
        bits = pending.pop(h, 0)
        if not bits:
            raise ValueError("Inconsistent commit walk")
        if h in revisions:
            seen[h] = [n for i, (n, _) in enumerate(tips) if bits & (1 << i)]
        for p in parents:
            pending[p] = pending.get(p, 0) | bits
    if pending:
        raise ValueError("Incomplete commit walk")
    return seen


def design_bytes(root, study):
    # Only read a regular file at the registered public path. No checkout,
    # file filters, text conversion, LFS download or traversal of results.
    try:
        raw = git(root, "ls-tree", "-z", study.revision, "--", study.design)
        if not raw:
            return "absent path", None
        info, path = raw.rstrip(b"\0").split(b"\t", 1)
        mode, kind, oid = info.decode("ascii").split()
        if path != study.design.encode("ascii") or mode not in {"100644", "100755"} or kind != "blob":
            return "not a regular design", None
        blob = git(root, "cat-file", "blob", oid)
    except subprocess.CalledProcessError:
        return "tree or blob unavailable", None
    if sha256(blob).hexdigest() != study.sha256:
        return "digest mismatch", None
    return "matches", blob


def design(root, study):
    return design_bytes(root, study)[0]


def checkout(root):
    if (
        not (root / ".git").exists()
        or Path(os.fsdecode(git(root, "rev-parse", "--show-toplevel").rstrip(b"\n"))).resolve()
        != root.resolve()
    ):
        raise ValueError("Use the root of a trusted checkout with Git history")


def recover(root, raw, topic=None):
    heads = parse_heads(raw)
    checkout(root)
    topics = agenda(root, partial=True)
    plans = registered(topics, root)
    if topic is not None:
        topics = [t for t in topics if t.name == topic]
        if not topics:
            raise ValueError("Unknown research topic")
        plans = [s for s in plans if s.topic == topic] + cited_plans(topics[0], plans)
    wanted = {r.revision for r in topics + plans}
    known = commits(root, wanted | set(heads.values()))
    seen = trace(root, heads, wanted, known)

    def entry(rev, name, kind, study=None):
        refs = seen.get(rev, [])
        state = "missing commit" if rev not in known else (design(root, study) if study else "commit found")
        return {
            "topic": name,
            "kind": kind,
            "revision": rev,
            "design": study.design if study else None,
            "state": state,
            "tips": refs,
            "verified": bool(refs) and state in ("matches", "commit found"),
        }

    rows = [entry(t.revision, t.name, "review") for t in topics]
    rows.extend(entry(s.revision, s.topic, "study", s) for s in plans)
    return {
        "heads_sha256": sha256(raw).hexdigest(),
        "listed": len(heads),
        "unexamined": sorted(n for n, h in heads.items() if h not in known),
        "shallow": git(root, "rev-parse", "--is-shallow-repository").strip() == b"true",
        "entries": rows,
    }


def summarize(report):
    n = report["listed"]
    print(
        "Branches examined",
        n - len(report["unexamined"]),
        "of",
        n,
        "· shallow" if report["shallow"] else "· checkout is not shallow",
    )
    print("Head snapshot SHA-256", report["heads_sha256"])
    for kind in ("review", "study"):
        rows = [r for r in report["entries"] if r["kind"] == kind]
        print(
            kind,
            sum(r["verified"] for r in rows),
            "of",
            len(rows),
            "verified ·",
            sum(len(r["tips"]) == 1 for r in rows),
            "with one known branch",
        )
        for r in rows:
            if not r["verified"]:
                print(
                    "  Unresolved",
                    r["topic"],
                    r["revision"],
                    r["design"] or "",
                    r["state"],
                    "·",
                    len(r["tips"]),
                    "known branches",
                )
    print("Only reviewed commit ancestry and registered design bytes were checked.")
    print(
        "Branch counts are lower bounds for the supplied listing. Check later studies and outcomes separately."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heads", type=Path, required=True, help="File saved with git ls-remote --heads")
    p.add_argument(
        "--topic",
        help="Limit the check to a handover, its registered designs and exact citations from other topics",
    )
    p.add_argument("--json", action="store_true", help="Include the names of the supporting branches")
    args = p.parse_args()
    try:
        report = recover(ROOT, args.heads.read_bytes(), args.topic)
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
        p.error(f"{exc}. Check the branch listing, local Git version, objects and register.")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        summarize(report)
    if not all(row["verified"] for row in report["entries"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
