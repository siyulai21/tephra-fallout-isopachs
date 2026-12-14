"""Apply the registered deterministic tail envelope to all six label sets."""

import argparse
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

from .volume_bounds import TailBound, envelope
from .volume_labels import MODES, attributes, inversion
from .volume_proposal import prior_law, SHIFTS, THRESHOLDS
from .volume_summary import ROOT, T_NAMES, read, encode
from .volume_trial import CASES, ROSTER, geometry, task


def build(i, j, draws):
    d, info = read(draws, i, j)
    log_mass, limits, err1, err2 = envelope(geometry(i, j))
    cdf, plateaus = inversion(log_mass)
    if abs(info["exact"]["flat"]["log_evidence"] - logsumexp(log_mass)) > 1.0e-8:
        raise ValueError("Contrast likelihood changed")
    extreme = attributes(np.arange(len(cdf)))["extreme"]
    absent = np.ones(len(cdf), bool)
    absent[d["id"]] = False
    # Use the inversion arithmetic of the replay system for this diagnostic.
    plateau = np.diff(cdf, prepend=np.longdouble(0)) == 0.0
    for name, shift in SHIFTS.items():
        law = prior_law(shift)
        bound = TailBound(log_mass, limits, law)
        row = dict(
            case=CASES[i][0],
            shape=MODES[j],
            prior=name,
            mean_identity=err1,
            variance_identity=err2,
            log_lower=bound.log_lower,
            log_upper=bound.log_upper,
            log_mean_upper=bound.log_tail_upper(1.0),
            plateau_count=plateaus["lost_count"],
            mantissa_bits=plateaus["mantissa_bits"],
        )
        for key, selected in (("extreme", extreme), ("unvisited", absent), ("plateau", plateau)):
            low, high = bound.group(selected)
            row["log_" + key + "_lower"] = low
            row["log_" + key + "_upper"] = high
        for label, t in zip(T_NAMES, THRESHOLDS, strict=True):
            row["log_" + label + "_upper"] = bound.log_tail_upper(0.0, t)
            row[label + "_upper"] = np.exp(row["log_" + label + "_upper"])
            row["log_mean_" + label + "_upper"] = bound.log_tail_upper(1.0, t)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=Path, default=ROOT / "draws")
    parser.add_argument("--output", type=Path, default=ROOT / "bounds.csv")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = []
    for i, j in ROSTER:
        rows.extend(build(i, j, args.draws))
        print(task(i, j), [round(r["log_lower"], 5) for r in rows[-3:]], flush=True)
    body = encode(rows)
    if args.verify:
        if args.output.read_bytes() != body:
            raise ValueError("Different numerical bounds, inspect differences before interpretation")
    else:
        args.output.write_bytes(body)


if __name__ == "__main__":
    main()
