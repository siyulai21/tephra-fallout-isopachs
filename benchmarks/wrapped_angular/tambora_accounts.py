"""Execute the 16 registered historical account comparisons. Two fits are shared."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np
from . import tambora_legacy as experiment
from .helens_profile_fits import checked_cache
from src.empirical_isopach.models.wrapped_angular.report import publication_lock

PLAN = experiment.audit.AUDIT / "accounts/PLAN.md"
PLAN_SHA = "e067ac8fd124040a12460a078f94286bde92d47087ba27e1f60a6b10054d3c7a"
ENGINE = "e9f5ad1d914be1dc683fa8efef5ccbf967502390b643287c78c7e0b941d2423e"
BIMA = {"compiled": 10.0, "letter": 9.525, "later": 45.0, "omit": None}


def variants():
    arms = {
        name: (obs, points)
        for name, obs, points in experiment.surveys()
        if name in ("factorial-07", "factorial-15")
    }
    base, places = arms["factorial-07"]
    sources = {p["location"]: p["line"] for p in places if p["included"]}
    if len(base.xy) != 22 or {k: sources[k] for k in ("Foot of Tambora", "Jakarta", "Bima")} != {
        "Foot of Tambora": 2,
        "Jakarta": 19,
        "Bima": 4,
    }:
        raise ValueError("Different legacy row order or names")
    for label, foot, jakarta in product(BIMA, (1, 0), (1, 0)):
        name = f"{label}-F{foot}-J{jakarta}"
        removed = [
            site for site, include in [(2, foot), (19, jakarta), (4, BIMA[label] is not None)] if not include
        ]
        selected = base.subset(~np.isin(base.row_ids, removed))
        if label in ("later", "letter"):
            y = selected.log_value.copy()
            y[selected.row_ids == 4] = np.log(BIMA[label])
            selected = replace(selected, log_value=y)
        selected = selected.canonical()
        fp = experiment.evidence_fingerprint(selected)
        old = ""
        if label == "compiled" and foot == jakarta:
            old = "factorial-07" if foot else "factorial-15"
            if fp != experiment.evidence_fingerprint(arms[old][0]):
                raise ValueError("Different reference data")
        yield (
            dict(
                survey=name,
                foot=foot,
                jakarta=jakarta,
                bima=label,
                bima_cm=BIMA[label],
                legacy_arm=old,
                lines=sorted(selected.row_ids.tolist()),
                evidence=fp,
            ),
            selected,
        )


def signature():
    code = [
        Path(m.__file__)
        for m in (experiment, experiment.audit, experiment.field_partition, experiment.helens_profile_fits)
    ]
    key = dict(
        engine=experiment.engine_sha256(),
        numerics="accelerated",
        legacy=experiment.audit.OLD,
        plan=experiment.audit.digest(experiment.PLAN),
        code={p.name: experiment.audit.digest(p) for p in code},
        sources=experiment.audit.HASHES,
    )
    if key["engine"] != ENGINE or experiment.audit.digest(PLAN) != PLAN_SHA:
        raise ValueError("Expected the registered engine and study plan")
    return key


def missing():
    raise ValueError("Check the two shared inputs and the original checkpoint directory")


class FitBudgetReached(Exception):
    """All requested new fits are complete."""


def run(out, legacy, limit):
    if type(limit) is not int or not 0 <= limit <= 14:
        raise ValueError("Invalid new fit count")
    old = signature()
    common = dict(reference=old, account_plan=PLAN_SHA, driver=experiment.audit.digest(Path(__file__)))
    samples = list(variants())
    if len(samples) != 16 or len({row["evidence"] for row, _ in samples}) != 16:
        raise ValueError("Expected all distinct readings")
    shared = {}
    for arm, _ in samples:
        if origin := arm["legacy_arm"]:
            if not legacy.is_dir():
                missing()
            key = {**old, "survey": origin, "evidence": arm["evidence"]}
            shared[origin] = checked_cache(legacy, key, missing)
    if set(shared) != {"factorial-07", "factorial-15"}:
        missing()
    records = []
    left = limit
    out.mkdir(parents=True, exist_ok=True)
    with experiment.using_numerics("accelerated"), publication_lock(out):
        for arm, data in samples:
            if origin := arm["legacy_arm"]:
                values = shared[origin]
            else:

                def calculate():
                    nonlocal left
                    if left == 0:
                        raise FitBudgetReached
                    left -= 1
                    return experiment.profile(data)

                try:
                    values = checked_cache(out / "checkpoints", {**common, **arm}, calculate)
                except FitBudgetReached:
                    print("Reached the per-session fit limit at", arm["survey"])
                    return
            if values["n"] != len(arm["lines"]):
                raise ValueError("Wrong sample size")
            print(
                arm["survey"], values["volume_km3"], values["posterior_checks"], values["passed"], flush=True
            )
            records.append({**arm, **values})
        dest = out / "accounts.json"
        body = (json.dumps(dict(identity=common, rows=records), indent=2, allow_nan=False) + "\n").encode()
        if dest.exists():
            if dest.read_bytes() != body:
                raise ValueError("Archive differs from replay")
        else:
            part = out / "accounts.part"
            part.write_bytes(body)
            part.replace(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--legacy", type=Path, required=True, help="Original checkpoint directory")
    cli.add_argument(
        "--limit", type=int, choices=range(15), default=14, help="Maximum number of new fits in this session"
    )
    args = cli.parse_args()
    run(args.output, args.legacy, args.limit)
