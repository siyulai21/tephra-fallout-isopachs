"""Preserve both fixed sampling routes, continuous ranges and all pair decisions."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copyfile

from . import calibration_component_archive as archive
from . import calibration_component_decisions as decisions
from . import calibration_component_precision as precision
from .calibration_kostenki_report import encode
from .calibration_receipts import require
from .calibration_runs import digest, write_json

COUNTS = dict(controls=66, evidence=68, nodes=1365, direct=63, envelopes=42,
              cells=2688, sites=21, populations=544, witnesses=8)


def tables(out, record, metadata, adjusted, verify):
    """Preserve overlapping *and* incompatible controls before checking acceptance."""
    history = record["history"]
    targets = history["targets"]
    control = decisions.controls(adjusted, targets)
    evidence, nodes, direct = decisions.measurements(history, adjusted, metadata)
    files = {}

    def keep(key, rows):
        path = out/(key+".csv")
        require(len(rows) == COUNTS[key], f"Missing {key} values")
        body = encode(rows)
        if not verify:
            with path.open("xb") as stream:
                stream.write(body)
        require(body == path.read_bytes(), f"Changed {key} replay")
        files[path.name] = digest(path)

    keep("controls", control)
    keep("evidence", evidence)
    keep("nodes", nodes)
    keep("direct", direct)
    require(all(a["passed"] for a in control), "A direct calculation disagrees, withholding interpretation")
    ranges, cells = decisions.envelopes(adjusted, targets)
    sites, counts, changes = decisions.summaries(targets, nodes, ranges)
    for k, rows in (("envelopes", ranges), ("cells", cells), ("sites", sites),
                    ("populations", counts), ("witnesses", changes)):
        keep(k, rows)
    return files, dict(largest_inversion_error=max(a["inversion_error"] for a in evidence),
                       smallest_control_overlap=min(a["overlap"] for a in control))


def report(out, bundle=None):
    verify = bundle is None
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
    require(not (out/"failure.json").exists(), "Rejected report")
    try:
        record, _, metadata, adjusted = archive.load(out if verify else bundle)
        if not verify:
            for name in archive.INPUTS:
                copyfile(bundle/name, out/name)
                require(digest(out/name) == digest(bundle/name), "Changed input while copying")
        files, checks = tables(out, record, metadata, adjusted, verify)
        files.update({name: digest(out/name) for name in archive.INPUTS})
        scripts = [Path(__file__), Path(decisions.__file__)]
        result = dict(files=files, counts=COUNTS, implementation={p.name: digest(p) for p in scripts},
                      family=precision.FAMILY, penalty=precision.LOG_COST, slopes=list(precision.SLOPES),
                      numerical_checks=checks)
        path = out/"receipt.json"
        if not verify:
            write_json(path, result)
        require(json.loads(path.read_text()) == result, "Changed report receipt")
        return result
    except Exception as exc:
        if not verify:
            write_json(out/"failure.json", dict(status="unresolved", interpretations="withheld",
                                                failure=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bundle", type=Path)
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(report(args.output, args.bundle)["counts"])
