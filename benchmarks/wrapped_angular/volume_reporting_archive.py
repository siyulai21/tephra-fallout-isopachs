"""Verify the archived survey at its exact fields, across numerical libraries.

A re-created log field can differ in its last bits. Keep that discrepancy
separate from the original byte identities and never use it to resume a job.
"""

import csv
from io import StringIO
from itertools import product
import json
import warnings

import numpy as np

from . import volume_reporting_study as study

RECEIPT = "764ccac8b8fa551b531d5a6ab9b5c531e5f8deacf274174f3b8e8762e48685e5"
TABLE = "ddbc21321bb978c81c9a51d1de426a5f504f521b5d5d1be3e2bb61827b04b1ae"


def saved_fields(path, expected):
    data = (path / "fields.csv").read_bytes()
    study.check(study.digest(data) == TABLE, "Different field table")
    rows = csv.DictReader(StringIO(data.decode("ascii")))
    out = {s: np.empty((2, 96)) for s in study.SEEDS}
    for (s, t, j), row in zip(product(out, range(2), range(96)), rows, strict=True):
        study.check([int(row[k]) for k in ("layout", "truth", "site_index")] == [s, t, j], "Field order")
        out[s][t, j] = float.fromhex(row["log_cm"])
    study.check({str(k): study.array_digest(v) for k, v in out.items()} == expected, "Original fields differ")
    return out


def compare(new, original):
    study.check(new.shape == original.shape, "Different field shape")
    delta = np.abs(new - original)
    peak = float(delta.max())
    study.check(peak <= 1e-12, f"Regenerated fields differ by {peak} log cm")
    return int(np.count_nonzero(delta)), peak


def verify(path=study.HERE):
    data = (path / "receipt.json").read_bytes()
    study.check(study.digest(data) == RECEIPT, "Different study receipt")
    receipt = json.loads(data)
    original = receipt["design"]
    local = study.design()

    # Check every design detail apart from regenerated floats separately.
    def fixed(design):
        return {k: v for k, v in design.items() if k != "fields"}

    study.check(fixed(local) == fixed(original), "Analysis design or scripts changed")
    fields = saved_fields(path, original["fields"])
    for s, v in fields.items():
        regenerated = study.geometry(s)
        study.check(study.array_digest(regenerated) == local["fields"][str(s)], "Unstable local geometry")
        count, peak = compare(regenerated, v)
        if local["fields"][str(s)] != original["fields"][str(s)]:
            warnings.warn(
                f"Layout {s} regenerated with {count} different values, maximum difference {peak:.6g} log cm. Checking the original bytes.",
                RuntimeWarning,
                stacklevel=2,
            )

    context = {k: receipt[k] for k in ("design", "software")}
    archive = [study.unpack(line) for line in (path / "blocks.jsonl").read_bytes().splitlines(keepends=True)]
    for unit in archive:
        study.validate(unit, unit["layout"], unit["batch"], study.unit_id(context), True)
    for name, raw in study.products(archive, context).items():
        study.check(raw == (path / name).read_bytes(), f"Different {name}")
    print(f"Verified {len(archive)} blocks and all original fields, directional counts and limits")


if __name__ == "__main__":
    verify()
