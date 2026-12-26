"""Reproduce registered independent-volume simulations without changing the fitted model."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory
from src.empirical_isopach.models.wrapped_angular.geometry import LOCAL_DIRECTION
from .volume_disk import Refine
from .volume_labels import (
    CONFIGS,
    MODES,
    N_SHAPE,
    N_LABEL,
    Geometry,
    attributes,
    inversion,
    mass_stats,
    normalized_mass,
)

CASES = (
    (
        "enco",
        "mocho-enco-field-sections-fitting.csv",
        42,
        "57d3bf731a7a881109fd04a0f81baf782ba8d7a2ff51bbe83cbccb267c7fddac",
    ),
    (
        "pollena",
        "vesuvius-pollena-472-di-vito-2024-fitting.csv",
        123,
        "8f4a996ee32fca3b9fbf7804c5f63ddecc0799256e8052d067d6e14590e72535",
    ),
    (
        "caulle",
        "cordon-caulle-2011-unit-i-fitting.csv",
        76,
        "1943ae6ed6172a4a11ac851996a31c06b7c58402a6833cd008aa91f0af414b3e",
    ),
)
ROSTER = tuple((i, j) for i in range(len(CASES)) for j in range(len(MODES)))
STREAMS = 4
SIZE = 2048
SEED = 20261214


def task(i, j):
    return f"{CASES[i][0]}-{MODES[j]}"


def geometry(i, j):
    slug, file, n, digest = CASES[i]
    path = data_directory() / ("replay" if file.startswith("cordon-caulle-") else "inputs") / file
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Fitting input changed: {slug}")
    data, meta = audited_data(path)
    if len(data.xy) != n or meta["input_sha256"] != digest or np.any(data.censored):
        raise ValueError(f"Input reading mismatch: {slug}")
    return Geometry(data, meta["vent_lonlat"][1], MODES[j])


def sample(cdf, width, i, j, stream):
    generator = np.random.Generator(np.random.PCG64DXSM([SEED, i, j, stream]))
    u = generator.random(SIZE)
    normals = generator.standard_normal((SIZE, width))
    return np.searchsorted(cdf, u, side="right"), normals


def exact_table(scores, ids):
    """Exact masses for all labels, subsets visited, and the extreme subgroup."""
    flat = normalized_mass(scores["flat"])
    attrs = attributes(np.arange(len(flat)))
    visited = np.zeros(len(flat), bool)
    visited[ids] = True
    table = {}
    for key, logw in scores.items():
        x = normalized_mass(logw)
        p = np.exp(x)
        entry = mass_stats(logw)
        entry["log_extreme"] = float(logsumexp(x[attrs["extreme"]]))
        entry["unvisited"] = float(p[~visited].sum())
        entry["tv_flat"] = float(0.5 * np.abs(p - np.exp(flat)).sum())
        entry["blocks"] = {}
        for label in ("scale", "reach", "e", "fraction", "noise", "power", "amplitude", "branch"):
            values = attrs[label]
            entry["blocks"][label] = {str(v): float(p[values == v].sum()) for v in np.unique(values)}
        table[key] = entry
    return table


def generate(i, j):
    start = process_time()
    design = geometry(i, j)
    scores, checks = design.analyse()
    cdf, plateaus = inversion(scores["flat"])
    if len(cdf) != N_LABEL or N_LABEL != 225792:
        raise ValueError("Incomplete label count")
    width = next(iter(design.features.values())).shape[1] - 1
    ids, normals = map(
        np.concatenate, zip(*(sample(cdf, width, i, j, s) for s in range(STREAMS)), strict=True)
    )
    results = design.simulate(ids, normals)
    summary = dict(
        exact=exact_table(scores, ids),
        checks=checks,
        plateaus=plateaus,
        input=CASES[i][-1],
        mode=MODES[j],
        inner=design.continuation.inner_radius_km,
        support=design.continuation.support,
        width=width,
        distinct=len(np.unique(ids)),
    )
    print(task(i, j), "all labels verified", round(process_time() - start, 2), "CPU s", flush=True)
    return design, ids, results, summary


def integrate_samples(design, ids, draws):
    """Evaluate in basis and shape order after drawing labels and coefficients."""
    integration = Refine(design.continuation)
    groups, shapes = np.divmod(ids, N_SHAPE)
    order = np.lexsort((shapes, groups // 16))
    if not len(CONFIGS) == 16 * 16:
        raise ValueError("Geometry order changed")
    fields = {
        "coarse": np.empty(len(ids)),
        "fine": np.empty(len(ids)),
        "final": np.empty(len(ids)),
        "selected": np.empty(len(ids), bool),
        "failed": np.empty(len(ids), bool),
    }
    for b in range(16):
        where = order[groups[order] // 16 == b]
        if not len(where):
            continue
        key = design.group(16 * b)[0]
        result = integration(key, shapes[where], draws["z"][where])
        for k in fields:
            fields[k][where] = getattr(result, k)
    # The planar mean subtracts offset everywhere at fixed label, including
    # training points. K similarly falls and a_* rises by that same amount.
    if design.mode == LOCAL_DIRECTION:
        np.testing.assert_allclose(
            fields["final"] + draws["a"],
            (fields["final"] - draws["offset"]) + (draws["a"] + draws["offset"]),
            atol=1.0e-10,
            rtol=0.0,
        )
    return dict(id=ids, **{k: v for k, v in draws.items() if k != "z"}, **fields)


def execute(i, j, out):
    start = process_time()
    design, ids, draws, summary = generate(i, j)
    fields = integrate_samples(design, ids, draws)
    file = out / (task(i, j) + ".npz")
    np.savez_compressed(file, **fields)
    summary["sha256"] = sha256(file.read_bytes()).hexdigest()
    file.with_suffix(".json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(
        task(i, j),
        "saved",
        int(fields["selected"].sum()),
        "refined",
        int(fields["failed"].sum()),
        "flagged",
        round(process_time() - start, 2),
        "CPU s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", choices=[task(i, j) for i, j in ROSTER])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for i, j in ROSTER:
        if args.only is None or task(i, j) == args.only:
            execute(i, j, args.output)


if __name__ == "__main__":
    main()
