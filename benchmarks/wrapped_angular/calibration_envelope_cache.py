"""Optional local reuse of deterministic component envelopes, without any simulated values."""

from hashlib import sha256
import json

import numpy as np

from .calibration_occupancy import protocol
from .calibration_occupancy_match import TOTAL
from .calibration_receipts import require
from .calibration_runs import digest, write_json


def identity(name, reference, engine):
    return dict(protocol=protocol(), survey=name, reference=reference, engine=engine)


def checksum(logs):
    require(logs.shape == (TOTAL,) and np.isfinite(logs).any()
            and np.all(np.isfinite(logs) | np.isneginf(logs)), "Invalid joint envelopes")
    return sha256(np.asarray(logs, dtype="<f8").tobytes()).hexdigest()


def retain(root, name, reference, engine, logs):
    """An exchange of the fixed tilt upper bounds only, before any importance draws."""
    root.mkdir(parents=True, exist_ok=True)
    marker, raw = root/(name+".json"), root/(name+".npy")
    if marker.exists():
        saved = restore(root, name, reference, engine)
        require(checksum(saved) == checksum(logs), "Non-repeatable joint envelopes")
        return
    key = identity(name, reference, engine)
    np.save(raw, logs, allow_pickle=False)
    write_json(marker, dict(identity=key, archive=digest(raw), sha256=checksum(logs)))


def restore(root, name, reference, engine):
    marker, raw = root/(name+".json"), root/(name+".npy")
    receipt = json.loads(marker.read_text())
    require(receipt["identity"] == identity(name, reference, engine) and receipt["archive"] == digest(raw),
            "Incompatible deterministic envelopes")
    logs = np.load(raw, allow_pickle=False)
    require(checksum(logs) == receipt["sha256"], "Changed deterministic envelopes")
    return logs
