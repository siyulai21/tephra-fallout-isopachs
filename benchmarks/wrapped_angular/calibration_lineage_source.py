"""Reconstruct historical digest rosters without executing any archived source."""

import ast
from hashlib import sha256
from itertools import product
from pathlib import PurePosixPath
from subprocess import check_output

from .calibration_snapshots import BASE

FIRST = "4fcad0315a1d591d52abdaba7d6ad77aa357c3fe"
EXPANSION = "0b01123b6012d84069d6b41f193b294de0761e90"
INFERRED = "inferred-105"
STAGES = (FIRST,
          "423b8dac74509fae4e3c12b572f75545bb0e220f",
          "c3ab26e3f32ebc99e1e69afbc7bc097bd37443b2",
          "fce3d34f8b41bc1d48ac0fcd7ed1f74971797b8c",
          "3329648905ca6d0dc7bf33c81dcc69c3ebb6531c",
          EXPANSION,
          "036e75974815b9e976ca98b0f07a38bf47bad9b9")
PREFIX = "src/empirical_isopach/"
REPORT = PREFIX+"models/wrapped_angular/report.py"
RELIEF = PREFIX+"visualization/relief.py"
ASSETS = PREFIX+"assets/relief/"
ORIGINAL_SHA = "dba703bdea4aabb8a3a3db4e02d98370121c90bec88212e98c60d5aa36b00ebb"
INFERRED_SHA = "c46275486d86a2e1b703f768a5996dd617d0f4a4bf7299165b1a4e0444496b48"
HASHER_SHA = "ed125f9a7d6560a3301c2fbc17fe6a0297932e0e0e8a82cda8da6892d5d462ff"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def git(root, *args, payload=None):
    """Use only the explicit pinned history, independent of checked-out files or replacement refs."""
    return check_output(["git", "--no-replace-objects", "-C", str(root), *args], input=payload)


def tree(root, ref, folder):
    output = git(root, "ls-tree", "-r", "-z", "--full-tree", ref, "--", folder)
    files = {}
    for row in output.rstrip(b"\0").split(b"\0"):
        info, name = row.decode().split("\t")
        mode, kind, oid = info.split()
        require(kind == "blob" and mode in {"100644", "100755"} and name not in files, f"Bad member {name}")
        files[name] = oid
    return files


def read_files(root, objects):
    """Read a batch of named objects. No extraction into the work tree."""
    payload = "".join(oid+"\n" for oid in objects.values()).encode()
    raw = git(root, "cat-file", "--batch", payload=payload)
    cursor, files = 0, {}
    for name, expected in objects.items():
        end = raw.index(b"\n", cursor)
        oid, kind, size = raw[cursor:end].decode().split()
        require(oid == expected and kind == "blob", f"Wrong object {name}")
        cursor = end+1+int(size)
        files[name] = raw[end+1:cursor]
        require(raw[cursor:cursor+1] == b"\n", f"Truncated object {name}")
        cursor += 1
    require(cursor == len(raw), "Unexpected extra object")
    return files


def included(path):
    """Match report.engine_sha256's direct children, extensions and static exceptions."""
    if not path.startswith(PREFIX):
        return False
    relative = PurePosixPath(path.removeprefix(PREFIX))
    parent = relative.parent.as_posix()
    return (relative.as_posix() in {"contour_support.py", "assets/wrapped-source-areas.json"}
            or (parent == "assets/relief" and relative.suffix == ".json")
            or (relative.suffix == ".py" and parent in {
                "models/wrapped_angular", "core", "visualization", "thickness_area"}))


def source(root, ref):
    files = tree(root, ref, "src/")
    return read_files(root, {p: oid for p, oid in files.items() if included(p) or p.endswith(".py")})


def inferred(files):
    """One byte-level witness for the five unexplained digests. Neither imported nor fitted."""
    reduced = files.copy()
    for country in ("iceland", "mexico"):
        del reduced[ASSETS+country+"-sources.json"]
    require(digest(files[RELIEF]) == ORIGINAL_SHA, "Wrong source for the inferred roster")
    suffix = b' + mexico_inventory()["tiles"] + iceland_inventory()["tiles"]'
    keep = []
    for number, line in enumerate(files[RELIEF].splitlines(keepends=True), 1):
        if 37 <= number <= 38 or 71 <= number <= 80 or 114 <= number <= 117 or 156 <= number <= 159:
            continue
        if number in (127, 214):
            require(line.count(suffix) == 1, "Unexpected inventory concatenation")
            line = line.replace(suffix, b"")
        keep.append(line)
    reduced[RELIEF] = b"".join(keep)
    require(digest(reduced[RELIEF]) == INFERRED_SHA, "Wrong reconstructed relief.py")
    return reduced


def hasher(source_text):
    text = source_text.decode()
    functions = [node for node in ast.parse(text).body
                 if isinstance(node, ast.FunctionDef) and node.name == "engine_sha256"]
    require(len(functions) == 1 and digest(ast.get_source_segment(text, functions[0]).encode()) == HASHER_SHA,
            "Historical digest recipe changed")


def identities(files):
    """Original path+bytes and independent SHA-256 sum manifests for both rosters."""
    engine, members, python = sha256(), [], []
    for path, data in sorted(files.items()):
        line = f"{digest(data)}  {path}\n".encode()
        if included(path):
            engine.update(path.removeprefix("src/").encode())
            engine.update(data)
            members.append(line)
        if path.endswith(".py"):
            python.append(line)
    return dict(engine_sha256=engine.hexdigest(), engine_files=len(members),
                engine_manifest=digest(b"".join(members)), python_files=len(python),
                python_manifest=digest(b"".join(python)))


def historical(root):
    changes = git(root, "log", "--format=%H", "--reverse", FIRST+".."+BASE, "--", "src/").decode().splitlines()
    require(tuple(changes) == STAGES[1:], "Missing or inconsistent source history")
    rosters = {}
    for ref in STAGES:
        files = source(root, ref)
        if ref == EXPANSION:
            rosters[INFERRED] = inferred(files)
        rosters[ref] = files
    require(source(root, BASE) == rosters[STAGES[-1]], "Unexpected archive source difference")
    for files in rosters.values():
        hasher(files[REPORT])
    require(len({identities(f)["engine_sha256"] for f in rosters.values()}) == len(rosters),
            "Ambiguous roster match")
    return rosters


def alternatives(files, witness):
    """Replay the retrospective map-only search. The 48 switches produce 42 distinct byte sets."""
    require(digest(files[RELIEF]) == ORIGINAL_SHA, "Wrong inventory-search input")
    desired = identities(witness)["engine_sha256"]
    seen = {}
    for iceland, mexico, mocho, hudson, andes, assets in product((0, 1), repeat=6):
        if andes and not mocho:
            continue
        candidate = files.copy()
        omitted = set()
        suffix = []
        for flag, country, rows in (
            (iceland, "iceland", (37, *range(71, 76), 114, 115, 156, 157)),
            (mexico, "mexico", (38, *range(76, 81), 116, 117, 158, 159)),
        ):
            if not flag:
                omitted.update(rows)
                suffix.append(f' + {country}_inventory()["tiles"]'.encode())
                if not assets:
                    del candidate[ASSETS+country+"-sources.json"]
        if not mocho:
            omitted.update((47, 48, 49, 50))
        if not hudson:
            omitted.add(46)
        if not andes:
            omitted.update((120, 121, 163, 164))
        text = b"".join(line for n, line in enumerate(files[RELIEF].splitlines(keepends=True), 1)
                        if n not in omitted)
        for fragment in suffix:
            require(text.count(fragment) == 2, "Unexpected inventory references")
            text = text.replace(fragment, b"")
        candidate[RELIEF] = text
        signatures = identities(candidate)
        sha = signatures["engine_sha256"]
        if sha in seen:
            require(iceland and mexico and assets, "Unexpected duplicate candidate")
            continue
        if sha == desired:
            require(candidate == witness, "Different candidate for matching digest")
        seen[sha] = dict(iceland=iceland, mexico=mexico, mocho=mocho, hudson=hudson,
                         extra_andes_tiles=andes, retain_unused_receipts=assets if suffix else "",
                         engine_files=signatures["engine_files"], relief_sha256=digest(text),
                         engine_sha256=sha, matches_inferred=int(sha == desired))
    require(len(seen) == 42 and desired in seen, "Incomplete search")
    return list(seen.values())
