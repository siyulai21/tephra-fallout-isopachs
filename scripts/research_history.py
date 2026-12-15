"""Check whether the reviewed editions and registered designs can be recovered.

Use a saved branch listing and local Git objects only. The private report
includes branch names. Review the listing's origin, scope and date separately.
See docs/research/CHECKPOINTS.md to test the working handover edition
or the availability of specific files on independent revisions.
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
    from .research_brief import ROOT, agenda, cited_plans, git, registered
else:
    # The standalone form also works with -IS outside the repository.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from research_brief import ROOT, agenda, cited_plans, git, registered


def parse_heads(raw):
    """Keep untrusted ref names out of Git arguments and revision expressions."""
    heads = {}
    if not raw.endswith(b"\n"):
        raise ValueError("Expected a complete branch listing ending in a newline")
    for line in raw[:-1].split(b"\n"):
        match = re.fullmatch(rb"([a-f0-9]{40})\trefs/heads/([^\x00-\x20\x7f]+)", line.removesuffix(b"\r"))
        if not match:
            raise ValueError("Expected the literal output of git ls-remote --heads")
        suffix = match[2]
        if (
            any(x in suffix for x in b"~^:?*[\\")
            or b".." in suffix
            or b"@{" in suffix
            or suffix.endswith(b".")
            or any(not p or p.startswith(b".") or p.endswith(b".lock") for p in suffix.split(b"/"))
        ):
            raise ValueError("Invalid branch name in snapshot")
        name = suffix.decode("utf-8", "surrogateescape")
        if name in heads:
            raise ValueError("Duplicate branch in snapshot")
        heads[name] = match[1].decode("ascii")
    if not heads:
        raise ValueError("Empty head listing")
    return heads


def commits(root, revisions, *, options=()):
    ids = sorted(set(revisions))
    data = b"".join((s + "\n").encode("ascii") for s in ids)
    raw = git(root, *options, "cat-file", "--batch-check=%(objectname) %(objecttype)", data=data)
    known = set()
    for h, v in zip(ids, raw.decode("ascii").splitlines(), strict=True):
        if v == f"{h} commit":
            known.add(h)
        elif v != f"{h} missing":
            raise ValueError(f"Expected a commit at {h}")
    return known


def trace(root, heads, revisions, known, *, options=()):
    """A reverse topological pass accumulates supporting tips once per commit."""
    tips = sorted((n, h) for n, h in heads.items() if h in known)
    if not tips:
        return {}
    pending = {}
    for i, (_, h) in enumerate(tips):
        pending[h] = pending.get(h, 0) | (1 << i)
    data = "".join(c + "\n" for c in sorted(pending)).encode("ascii")
    rows = git(root, *options, "rev-list", "--parents", "--topo-order", "--stdin", data=data)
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


def complete_trace(graph, heads, wanted):
    """Trace the supplied tips using commit objects alone, never local ref names."""
    path = Path(graph).resolve(strict=True)
    # An explicit Git directory also prevents discovery of a surrounding checkout.
    # Walk parents from the objects, without relying on a cached commit graph.
    opts = (f"--git-dir={path}", "-c", "core.commitGraph=false")
    try:
        info = git(
            path,
            *opts,
            "rev-parse",
            "--is-bare-repository",
            "--is-shallow-repository",
            "--show-object-format",
        )
        if info.splitlines() != [b"true", b"false", b"sha1"]:
            raise ValueError("Use an unshallowed bare SHA-1 repository for --graph")
        tips = set(heads.values())
        known = commits(path, tips, options=opts)
        if known != tips:
            raise ValueError(f"Separate history lacks {len(tips - known)} distinct listed tip commits")
        return trace(path, heads, wanted, known, options=opts)
    except subprocess.CalledProcessError as exc:
        raise ValueError("Cannot read the separate bare repository and complete parent history") from exc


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


def checkpoint_tools():
    # Older offline copies can still check just the plans and review dates.
    try:
        if __package__:
            from . import research_checkpoints
        else:
            import research_checkpoints
    except ImportError as exc:
        raise ValueError("For these checks include scripts/research_checkpoints.py") from exc
    return research_checkpoints


def recover(root, raw, topic=None, *, against=None, checkpoints=None, graph=None):
    heads = parse_heads(raw)
    checkout(root)
    topics = all_topics = agenda(root, partial=True)
    register = root / "docs/research/study-register.csv"
    if register.is_symlink() or not register.is_file():
        raise ValueError("Expected a regular study register")
    plans = registered(topics, root)
    if topic is not None:
        topics = [t for t in topics if t.name == topic]
        if not topics:
            raise ValueError("Unknown research topic")
        plans = [s for s in plans if s.topic == topic] + cited_plans(topics[0], plans)
    wanted = {r.revision for r in topics + plans}
    requests = checkpoint_tools().parse(checkpoints) if checkpoints is not None else {}
    wanted.update(rev for rev, _ in requests)
    known = commits(root, wanted | set(heads.values()))
    missing = sorted(n for n, h in heads.items() if h not in known)
    # Only parent traversal can come from the second repository. Keep all
    # local availability, path and content checks in the working checkout.
    seen = trace(root, heads, wanted, known) if graph is None else complete_trace(graph, heads, wanted)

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
    report = {
        "heads_sha256": sha256(raw).hexdigest(),
        "listed": len(heads),
        "unexamined": missing if graph is None else [],
        "shallow": git(root, "rev-parse", "--is-shallow-repository").strip() == b"true",
        "entries": rows,
    }
    if graph is not None:
        report["graph"] = {"source": "separate bare repository", "missing_in_checkout": missing}
    if against is not None or checkpoints is not None:
        checkpoint_tools().add_checks(
            root, report, heads, known, seen, all_topics, against, checkpoints, requests
        )
    return report


def verified(report):
    return (
        all(row["verified"] for row in report["entries"])
        and all(row["verified"] for row in report.get("checkpoints", []))
        and report.get("guidance", {}).get("verified", True)
    )


def summarize(report):
    n = report["listed"]
    print(
        "Branches examined",
        n - len(report["unexamined"]),
        "of",
        n,
        "· shallow" if report["shallow"] else "· checkout is not shallow",
    )
    if "graph" in report:
        print(
            "Ancestry from a separate bare repository ·",
            len(report["graph"]["missing_in_checkout"]),
            "listed tips missing from the checkout · local checks still required",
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
    if "guidance" in report or "checkpoints" in report:
        checkpoint_tools().summarize_extra(report)
    else:
        print("Only reviewed commit ancestry and registered design bytes were checked.")
    if "guidance" not in report:
        print("Use --against BRANCH to check the working handovers against a selected tip.")
    if "checkpoints" not in report:
        print("Use --checkpoints FILE for separate evidence. See docs/research/CHECKPOINTS.md.")
    print(
        "Branch counts are lower bounds for the supplied listing. Check later studies and outcomes separately."
    )


def read_input(path, expected, label):
    if path is None:
        if expected is not None:
            raise ValueError(f"Missing {label} file for requested digest check")
        return None
    raw = path.read_bytes()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError(f"Check {label} SHA-256 against the original complete input")
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heads", type=Path, required=True, help="File saved with git ls-remote --heads")
    p.add_argument(
        "--graph",
        type=Path,
        metavar="BARE_REPO",
        help="Use a separate complete local parent history for ancestry only",
    )
    p.add_argument("--heads-sha256", help="Expected digest of the complete branch listing")
    p.add_argument("--checkpoints-sha256", help="Expected digest of the complete checkpoint list")
    p.add_argument("--against", metavar="BRANCH", help="Compare standing inputs to this listed branch")
    p.add_argument(
        "--checkpoints",
        type=Path,
        metavar="FILE",
        help="Private CSV of revision,path,blob for explicitly named regular files (blob may be blank)",
    )
    p.add_argument(
        "--topic",
        help="Limit the check to a handover, its registered designs and exact citations from other topics",
    )
    p.add_argument("--json", action="store_true", help="Include the names of the supporting branches")
    args = p.parse_args()
    try:
        raw = read_input(args.heads, args.heads_sha256, "branch listing")
        selected = read_input(args.checkpoints, args.checkpoints_sha256, "checkpoint selection")
        report = recover(ROOT, raw, args.topic, against=args.against, checkpoints=selected, graph=args.graph)
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
        p.error(f"{exc}. Check the branch listing, local Git version, objects and register.")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        summarize(report)
    if not verified(report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
