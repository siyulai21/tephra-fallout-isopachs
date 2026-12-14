"""Keep exact prospective inputs portable across small rounding differences in math libraries."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from src.empirical_isopach.core.observations import Observations
from .calibration_design import MODES, cases, probes, verify_design
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, survey_hash

DESIGN_SHA256 = "c1b2c328491fc881f697e2ed6ba858e9266189af86fcdde03042a9c9803dd970"
COLUMNS = tuple(Observations.__dataclass_fields__)


def freeze(path):
    """Only write data reproducing the prespecified hashes byte for byte."""
    verify_design()
    rows = list(cases())
    xy, weights = probes()
    columns = {key: np.concatenate([getattr(row[-1], key) for row in rows]) for key in COLUMNS}
    np.savez_compressed(path, probes=xy, weights=weights, **columns)


def read(path):
    """Check exact input hashes plus an independent regeneration to numerical tolerance."""
    design = STUDY / "design.json"
    require(digest(design) == DESIGN_SHA256, "Changed experimental design")
    record = json.loads(design.read_text())
    require(list(MODES) == record["modes"], "Different model list")
    for name, expected in record["protocol"].items():
        root = STUDY if name.endswith(".md") else Path(__file__).parent
        require(digest(root / name) == expected, f"Changed {name}")
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    for column, expected in zip(("probes", "weights"), probes(), strict=True):
        actual = arrays[column]
        fingerprint = sha256(np.asarray(actual, dtype="<f8").tobytes()).hexdigest()
        require(fingerprint == record[f"{column}_sha256"], f"Different frozen {column}")
        np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-14)
    trials = []
    start = 0
    for name, shape, seed, arm, generated in cases():
        stop = start + len(generated.xy)
        data = Observations(**{key: arrays[key][start:stop] for key in COLUMNS})
        require(survey_hash(data) == record["surveys"][name], f"Different frozen {name}")
        for key in COLUMNS:
            got, expected = getattr(data, key), getattr(generated, key)
            if key in ("xy", "log_value"):
                np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0.)
            else:
                np.testing.assert_array_equal(got, expected)
        trials.append((name, shape, seed, arm, data))
        start = stop
    require(all(len(arrays[key]) == start for key in COLUMNS), "Unexpected rows in frozen input")
    require(set(r[0] for r in trials) == set(record["surveys"]), "Missing frozen surveys")
    return trials, arrays["probes"], arrays["weights"]
