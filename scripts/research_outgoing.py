"""Inventory the complete outgoing history before publishing research.

Read local committed objects only. No fetch, push or remote mutation. The
inventory does not establish authorship, licence, privacy or permission.
Keep it private. Names may themselves be sensitive.
"""

import argparse
import codecs
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".csv", ".json", ".md", ".paths", ".py", ".sha256", ".toml", ".tsv", ".txt", ".yaml", ".yml"}
BULK = 2 * 1024**2
GIT = ["git", "--no-lazy-fetch", "--no-replace-objects", "--literal-pathspecs"]
# A response can be only a few lines of UTF-8. Review the source area on
# *every path*, including reused objects and documentation. Also look for
# common spatial payloads and embedded objects outside that area. These
# signatures are prompts for inspection, not a classifier for rights.
SOURCE_DIRS = {"sources", "raw", "external", "downloads", "vendor", "third-party", "third_party"}
SIGNALS = {
    "spatial-records": (
        b'"featurecollection"',
        b'"features":',
        b'"geometry":',
        b'"spatialreference":',
        b"<gml:featuremember",
    ),
    "embedded-object": (b";base64,", b"data:image/", b"data:application/pdf"),
}
# Bound extra memory and catch signatures crossing a read boundary, even
# when separated by JSON whitespace.
OVERLAP = max(len(token) for group in SIGNALS.values() for token in group) - 1


def environment():
    return {**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"}


def git(root, *args):
    return subprocess.check_output([*GIT, *args], cwd=root, env=environment())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inspect_blob(root, oid):
    """Read once with bounded working memory, including for a large source file."""
    digest = sha256()
    decoder = codecs.getincrementaldecoder("utf-8")()
    first = b""
    size = 0
    flags = set()
    tail = b""
    with subprocess.Popen(
        [*GIT, "cat-file", "blob", oid], cwd=root, env=environment(), stdout=subprocess.PIPE
    ) as proc:
        while True:
            part = proc.stdout.read(65536)
            digest.update(part)
            if not first:
                first = part[:1024]
            size += len(part)
            if b"\x00" in part:
                flags.add("nul-byte")
            sample = tail + part.translate(None, b" \r\n\t").lower()
            for signal, tokens in SIGNALS.items():
                if signal not in flags and any(token in sample for token in tokens):
                    flags.add(signal)
            tail = sample[-OVERLAP:]
            if decoder is not None:
                try:
                    decoder.decode(part, final=not part)
                except UnicodeDecodeError:
                    flags.add("non-utf8")
                    decoder = None
            if not part:
                break
        require(proc.wait() == 0, "Cannot inspect " + oid)
    if size > BULK:
        flags.add("large")
    if first.startswith(b"version https://git-lfs.github.com/spec/"):
        flags.add("lfs-pointer")
    if first.startswith((b"PK\x03\x04", b"\x1f\x8b", b"%PDF-")):
        flags.add("document-or-archive")
    return {"sha256": digest.hexdigest(), "bytes": size, "flags": sorted(flags)}


def path_flags(path, mode):
    flags = []
    name = PurePosixPath(path)
    if any(part.casefold() in SOURCE_DIRS for part in name.parts[:-1]):
        flags.append("source-location")
    if mode == "160000":
        flags.append("submodule")
    elif mode == "120000":
        flags.append("symlink")
    elif mode not in ("100644", "100755"):
        flags.append("unusual-mode")
    if name.suffix.lower() not in TEXT:
        flags.append("review-format")
    if not path.isprintable() or "\\" in path:
        flags.append("review-name")
    return flags


def changes(root, commit, parents):
    # Comparing each commit to its first parent includes manual resolutions.
    # All newly reachable side histories are walked separately, even when a
    # merge discards every file from the other side.
    refs = [parents[0], commit] if parents else ["--root", commit]
    data = git(
        root,
        "diff-tree",
        "--no-commit-id",
        "-r",
        "-z",
        "--raw",
        "--no-renames",
        "--no-abbrev",
        "--ignore-submodules=none",
        "--no-ext-diff",
        "--no-textconv",
        *refs,
        "--",
    )
    items = data.split(b"\0")
    require(items.pop() == b"" and len(items) % 2 == 0, "Unexpected diff format")
    for raw, name in zip(items[::2], items[1::2]):
        old, new, old_id, oid, op = raw.decode("ascii").split()
        require(old.startswith(":") and op in {"A", "D", "M", "T"}, "Unexpected tree status")
        path = os.fsdecode(name)
        if op == "D":
            yield dict(path=path, action=op)
        else:
            yield dict(path=path, action=op, mode=new, oid=oid, flags=path_flags(path, new))


def history(root, base, head):
    """Require the exact base to be part of the proposed unmodified history."""
    work = git(root, "rev-parse", "--show-toplevel").removesuffix(b"\n")
    require(Path(os.fsdecode(work)).resolve() == root.resolve(), "Check the repository root")
    format_name = git(root, "rev-parse", "--show-object-format").strip()
    require(format_name in (b"sha1", b"sha256"), "Unknown object format")
    length = 40 if format_name == b"sha1" else 64
    for rev in (base, head):
        require(len(rev) == length and re.fullmatch("[0-9a-f]+", rev), "Use full lowercase commit IDs")
        require(git(root, "cat-file", "-t", rev) == b"commit\n", "Expected a commit at " + rev)
        require(git(root, "rev-parse", "--verify", rev).decode().strip() == rev, "Ambiguous commit")
    require(
        git(root, "rev-parse", "--is-shallow-repository").strip() == b"false",
        "Shallow history. Check the full repository before publishing.",
    )
    graft = Path(os.fsdecode(git(root, "rev-parse", "--git-path", "info/grafts").rstrip(b"\n")))
    require(
        not (root / graft).exists() and not os.environ.get("GIT_GRAFT_FILE"),
        "Check grafted history separately",
    )
    ancestor = subprocess.run([*GIT, "merge-base", "--is-ancestor", base, head], cwd=root, env=environment())
    require(
        ancestor.returncode == 0, "Base must be a verified ancestor. Reconcile other histories separately."
    )
    lines = git(root, "rev-list", "--reverse", "--topo-order", "--parents", base + ".." + head)
    commits = []
    for line in lines.decode("ascii").splitlines():
        commit, *parents = line.split()
        raw = git(root, "cat-file", "commit", commit)
        actual = [
            x[7:].decode("ascii") for x in raw.partition(b"\n\n")[0].splitlines() if x.startswith(b"parent ")
        ]
        require(parents == actual, "Incomplete parent list at " + commit)
        commits.append(
            {
                "commit": commit,
                "parents": parents,
                "commit_bytes": len(raw),
                "changes": list(changes(root, commit, parents)),
            }
        )
    require(bool(commits) == (base != head), "Unexpected revision range")
    return commits


def confirm_objects(root, base, head, commits, blobs):
    """A second walk checks coverage without relying on one path per object."""
    ids = git(root, "rev-list", "--objects", "--no-object-names", base + ".." + head)
    kinds = (
        subprocess.check_output(
            [*GIT, "cat-file", "--batch-check=%(objecttype)"], cwd=root, env=environment(), input=ids
        )
        .decode("ascii")
        .splitlines()
    )
    by_kind = {"blob": set(), "tree": set(), "commit": set()}
    for oid, kind in zip(ids.decode("ascii").splitlines(), kinds, strict=True):
        require(kind in by_kind, "Missing or unknown object " + oid)
        by_kind[kind].add(oid)
    require(by_kind["commit"] == {c["commit"] for c in commits}, "Commit inventory incomplete")
    require(by_kind["blob"] <= blobs.keys(), "New blob missing from path inventory")
    return len(by_kind["blob"])


def inventory(root, base, head):
    commits = history(root, base, head)
    blobs = {}
    review = set()
    for revision in commits:
        for row in revision["changes"]:
            if row["action"] == "D":
                continue
            oid = row["oid"]
            if row["mode"] != "160000":
                if oid not in blobs:
                    blobs[oid] = inspect_blob(root, oid)
                row["flags"] += blobs[oid]["flags"]
            if row["flags"]:
                review.add((row["path"], row["mode"], oid))
    new = confirm_objects(root, base, head, commits, blobs)
    return dict(
        base=base, head=head, commits=commits, blobs=blobs, flagged_versions=len(review), new_blobs=new
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Full commit ID of the intended upstream base")
    parser.add_argument("--head", required=True, help="Full commit ID proposed for publication")
    parser.add_argument(
        "--json", action="store_true", help="Print a local JSON manifest instead of readable text"
    )
    parser.add_argument(
        "--expect-text", action="store_true", help="Exit 1 for any format, source or payload flag"
    )
    args = parser.parse_args()
    try:
        data = inventory(ROOT, args.base, args.head)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(data, sort_keys=True, ensure_ascii=True, indent=2))
    else:
        for commit in data["commits"]:
            print("Commit", commit["commit"])
            for row in commit["changes"]:
                name = json.dumps(row["path"], ensure_ascii=True)
                if row["action"] == "D":
                    print("D", name)
                    continue
                blob = data["blobs"].get(row["oid"], {})
                print(
                    row["action"],
                    name,
                    row["mode"],
                    blob.get("bytes", "-"),
                    blob.get("sha256", row["oid"]),
                    ",".join(row["flags"]) or "-",
                )
    print(
        len(data["commits"]),
        "outgoing commits,",
        len(data["blobs"]),
        "distinct blobs,",
        data["flagged_versions"],
        "flagged path versions.",
        file=sys.stderr,
    )
    print(
        "Review the actual content, commit metadata, rights and destination before sharing.", file=sys.stderr
    )
    if args.expect_text and data["flagged_versions"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
