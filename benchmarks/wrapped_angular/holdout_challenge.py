"""Evaluate the preregistered perturbations using the unchanged production partitions.

Run only in the study checkout. When interrupted, restart at a complete
survey. An independent count and geometry check is required before inference.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

from . import holdout_response as h

require = h.require
VERSIONS = {
    h.rules.__file__: "5334c2c07b3d3fe45ffc0655ffe252f39a27a915f990f171ea0c71f900e12235",
    h.ROOT
    / "src/empirical_isopach/core/validation.py": "bb89811bbbdea3b8530f18fcc2180483df874100d02a555c75691e5e2a8f6798",
}


def code_hashes():
    for path, expected in VERSIONS.items():
        require(h.digest(Path(path)) == expected, "Use the registered selection rules")
    return {Path(f).name: h.digest(Path(f)) for f in (h.__file__, __file__, *VERSIONS)}


def mask_delta(key, old, new, target):
    return dict(
        block=key,
        original=old.available,
        available=new.available,
        held_before=target in old.test,
        held_after=target in new.test,
        removed=sorted(old.train - new.train),
        added=sorted(new.train - old.train),
        lost_test=sorted(old.test - new.test),
        new_test=sorted(new.test - old.test),
    )


def difference(before, after, target):
    if after.fraction is None:
        return dict(unavailable=True)
    require(before.blocks.keys() == after.blocks.keys(), "Unexpected fold list")
    changes = [
        mask_delta(k, a, after.blocks[k], target) for k, a in before.blocks.items() if a != after.blocks[k]
    ]
    if before.fraction != after.fraction or before.buffer != after.buffer or changes:
        return dict(fraction=after.fraction, buffer_km=after.buffer, changes=changes)
    return None


def experiment(data, meta, path, before):
    # Run the production rules for every change, not just suspected failures.
    events = []
    held = {d: Counter() for d in h.DESIGNS}
    changed_order = Counter()
    for i, j in enumerate(data.row_ids):
        target = int(j)
        kind = h.kind(data, i)
        for k, b in before.blocks.items():
            if target in b.test:
                held[k.split("-")[0]][kind] += 1
        for change in h.CHANGES:
            altered = h.intervention(data, i, change)
            if not (data.row_ids == altered.row_ids).all():
                changed_order[change] += 1
            after = h.actual(altered, meta, path)
            diff = difference(before, after, target)
            if diff is not None:
                events.append(dict(change=change, row=target, kind=kind, **diff))
    return dict(
        events=events,
        reordered=changed_order,
        opportunities=held,
        comparisons=len(data.row_ids) * len(h.CHANGES),
    )


def encode(result):
    return (json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def read(path, expected):
    wrapper = json.loads(path.read_bytes())
    result = wrapper["result"]
    require(wrapper["sha256"] == h.sha256(encode(result)).hexdigest(), "Altered record " + path.name)
    require(result["identity"] == expected, "Changed inputs " + path.name)
    return result


def survey(folder, slug, path, verify):
    data, meta, baseline, summary = h.check_original(slug, path)
    identity = dict(design=h.PLAN, code=code_hashes(), **summary)
    target = folder / (slug + ".json")
    if not target.exists():
        require(not verify, "Missing survey " + slug)
        print("Started", slug, len(data.xy), flush=True)
        details = experiment(data, meta, path, baseline)
        require(
            identity["code"] == code_hashes() and h.digest(path) == summary["input_sha256"], "Changed inputs"
        )
        result = dict(identity=identity, **details)
        body = encode(dict(result=result, sha256=h.sha256(encode(result)).hexdigest()))
        with NamedTemporaryFile(dir=folder) as tmp:
            tmp.write(body)
            tmp.flush()
            os.link(tmp.name, target)
    return read(target, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--survey", action="append", help="Use one or more fixed catalogue names")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cases = h.population()
    # Short cases first. Do not stage an aggregate until the full set is checked.
    subset = args.survey or sorted(cases, key=lambda k: (cases[k].stat().st_size, k))
    require(len(set(subset)) == len(subset) and set(subset) <= cases.keys(), "Unknown or repeated survey")
    if args.run:
        args.output.mkdir(parents=True, exist_ok=True)
    for slug in subset:
        result = survey(args.output, slug, cases[slug], args.verify)
        print("Checked", slug, result["comparisons"], flush=True)


if __name__ == "__main__":
    main()
