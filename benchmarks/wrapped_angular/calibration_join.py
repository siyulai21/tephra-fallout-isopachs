"""Combine verified prospective receipts into a separate, resumable folder without scoring them."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .calibration_checkpoint import check_engine, inspect, progress, regular, require_restored, show
from .calibration_design import MODES
from .calibration_inputs import read
from .calibration_receipts import require
from .calibration_runs import STUDY, digest


def install(source, destination, fingerprint):
    """Publish an independent copy atomically, accepting only a byte-identical existing file."""
    if not regular(destination):
        with NamedTemporaryFile(dir=destination.parent) as temp:
            temp.write(source.read_bytes())
            temp.flush()
            require(digest(Path(temp.name)) == fingerprint, f"Input changed during merge at {source}")
            try:
                os.link(temp.name, destination)
            except FileExistsError:
                pass
    require(regular(destination) and digest(destination) == fingerprint, f"Conflicting checkpoint at {destination}")


def inventory(sources):
    """Check every completed receipt, stopping before copying if any duplicates disagree."""
    sources = tuple(sources)
    for root in sources:
        require_restored(root)
    trials, xy, _ = read(STUDY / "synthetic/inputs.npz")
    expected = {name: data for name, _, _, _, data in trials}
    runtime = None
    entries = {}
    for root in sources:
        require(root.is_dir() and not root.is_symlink(), f"Missing or linked input folder {root}")
        for mode in MODES:
            folder = root / mode
            require(not folder.is_symlink(), "Linked worker directory")
            if not folder.exists():
                continue
            engine = folder / "engine.json"
            if not regular(engine):
                # A stop can fall between creating the mode directory and
                # installing its engine. No task may outlive its registration.
                require(not any(p.suffix in (".npz", ".json") for p in folder.iterdir()),
                        "Missing engine registration")
                continue
            raw = engine.read_bytes()
            current = check_engine(raw, mode)
            require(runtime is None or current == runtime, "Mixed prospective runtimes")
            runtime = current
            signature = sha256(raw).hexdigest()
            filenames = [engine]
            for marker in sorted(folder.glob("*.json")):
                if marker == engine:
                    continue
                name = marker.stem
                require(name in expected, f"Unexpected completed survey at {marker}")
                state = inspect(folder, mode, name, expected[name], xy, signature)
                require(state in ("passed", "warning"), f"Incomplete marker at {marker}")
                # Receipts are completion markers. Always place the arrays first.
                filenames.extend((marker.with_suffix(".npz"), marker))
            for path in filenames:
                key = Path(mode) / path.name
                fingerprint = digest(path)
                _, previous = entries.setdefault(key, (path, fingerprint))
                require(fingerprint == previous, f"Different results for {key}")
    require(runtime is not None, "No model receipts found")
    return entries


def join(sources, output):
    """Ignore arrays without a completed receipt. Never alter a worker's inputs."""
    require(not output.is_symlink(), "Linked output directory")
    root = output.resolve()
    for source in sources:
        path = source.resolve()
        require(not path.is_relative_to(root) and not root.is_relative_to(path),
                "Use a separate destination outside every input tree")
    if root.exists():
        progress(root)
    entries = inventory([*sources, root] if root.exists() else sources)
    for key, (path, fingerprint) in entries.items():
        target = root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        install(path, target, fingerprint)
    return progress(root)


def main():
    from .calibration_private_cli import private_call

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    complete = show(private_call(parser, join, args.inputs, args.output))
    if args.complete and not complete:
        parser.error("Missing completed prospective receipts")


if __name__ == "__main__":
    main()
