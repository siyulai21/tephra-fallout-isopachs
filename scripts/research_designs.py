"""Save or verify private copies of publicly registered research designs.

A trusted register is required. The command operates only on local files.
Saving additionally needs the exact objects in a trusted Git checkout.
For a separate authorized copy, verification needs only the small agenda.
"""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

if __package__:
    from .research_brief import ROOT, agenda, cited_plans, registered
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from research_brief import ROOT, agenda, cited_plans, registered


def selected(root, topic=None):
    topics = agenda(root, partial=True)
    plans = registered(topics, root)
    if topic is not None:
        focus = next((t for t in topics if t.name == topic), None)
        if focus is None:
            raise ValueError("Unknown topic")
        plans = [p for p in plans if p.topic == topic] + cited_plans(focus, plans)
    if not plans:
        raise ValueError("No registered designs in this selection")
    names = [location(p).as_posix().casefold() for p in plans]
    if len(names) != len(set(names)):
        raise ValueError("Ambiguous paths on case-insensitive storage")
    return sorted(plans, key=location)


def location(plan):
    return Path(plan.revision, plan.design)


def verify(directory, plans):
    """Verify just the requested path identities against the trusted register.

    Ignore unrelated files, including any archive-supplied manifests or
    instructions. Never use the supplied copy as its own trust anchor.
    """
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Expected a regular folder")
    size = 0
    for p in plans:
        file = directory
        for part in location(p).parts:
            file = file / part
            if file.is_symlink():
                raise ValueError(f"Symbolic link at {file}")
        if not file.is_file():
            raise ValueError(f"Missing regular file at {file}")
        check = sha256()
        with file.open("rb") as stream:
            while block := stream.read(65536):
                check.update(block)
                size += len(block)
        if check.hexdigest() != p.sha256:
            raise ValueError(f"Wrong digest at {file}")
    return size


def save(root, directory, plans):
    """Resolve every historical file before creating the destination."""
    if __package__:
        from .research_history import checkout, commits, design_bytes
    else:
        from research_history import checkout, commits, design_bytes

    checkout(root)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"Choose an unused private destination instead of {directory}")
    ids = {p.revision for p in plans}
    absent = ids - commits(root, ids)
    if absent:
        raise ValueError("Missing historical commit " + min(absent))
    payload = {}
    for plan in plans:
        status, body = design_bytes(root, plan)
        if body is None:
            raise ValueError(f"{location(plan)} — {status}")
        if b"\x00" in body or body.startswith(b"version https://git-lfs."):
            raise ValueError(f"Expected the actual Markdown at {location(plan)}")
        body.decode("utf-8")
        payload[location(plan)] = body
    directory.mkdir(mode=0o700)
    for name, data in payload.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    return verify(directory, plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument(
        "--save",
        type=Path,
        metavar="NEW_FOLDER",
        help="Copy only named committed Markdown from local Git. Use fresh private storage.",
    )
    command.add_argument(
        "--verify", type=Path, metavar="FOLDER", help="Read exact copies with no Git or network"
    )
    parser.add_argument("--topic", help="One handover, including cited editions from other topics")
    args = parser.parse_args()
    try:
        plans = selected(ROOT, args.topic)
        if args.save is not None:
            size = save(ROOT, args.save, plans)
        else:
            size = verify(args.verify, plans)
    except (OSError, csv.Error, ValueError, subprocess.CalledProcessError, ImportError) as exc:
        parser.error(
            f"{exc}. Check the trusted register, file edition and available history. Keep an interrupted save separate."
        )
    for p in plans:
        print(location(p).as_posix())
    print(f"{len(plans)} registered designs verified, {size} bytes.")
    print(
        "Only the listed files were checked. Extra files, ancestry and study status are outside this check."
    )


if __name__ == "__main__":
    main()
