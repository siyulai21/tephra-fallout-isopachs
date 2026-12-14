"""Construct the six fixed Calbuco comparisons from authenticated, public inputs.

This is an experiment. It does not modify the registered tables or field policy.
"""

import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks import calbuco_thresholds as archive
from benchmarks import andes_calbuco_sensitivity as legacy
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.fitting import evidence_fingerprint

ROOT = archive.ROOT
STUDY = ROOT / archive.STUDY / "qualifiers"
AUDIT = ROOT / "data/audits/calbuco-2015"
ENGINE = "b8386d0b16fff5a6691693b8c6bed21c1d54f09f32267de7d75e75a8035dc722"
SOURCES = {
    STUDY / "PLAN.md": "6eecfe6c14d9e03bd5aa2ef1dea596d310824eb75db1e93465b49232b52df0ef",
    AUDIT / "localities.csv": "02588cf17f91df77302fe0b698dadf2bb6ab4c519defe9e8f8aa561d4a75faef",
    AUDIT / "wrapped-sensitivity.csv": "9bfc54422e761f44da59715023510b36adc09c4fb1b019b880bbe274cd2e21bd",
}
VENT = (-72.618, -41.330)
MODE = "crosswind-polar"
UPPER = {"V-Cz.17": "1", "V-Cz.19": "0.01", "V-Cz.n.a.1": "0.01", "V-CAL022": "0.05"}
LOWER = {"V-Cz.9": "3", "V-Cz.n.a.2": "1", "V-CAL039": "1.5", "V-CAL044": "1"}
EXTRA = {"V-Cz.18": "1", "V-CAL002": "1"}
COUNTS = {
    "inherited": (145, 0, 0, 60),
    "signed": (137, 4, 4, 60),
    "upper": (141, 4, 0, 60),
    "lower": (141, 0, 4, 60),
    "extra": (137, 6, 4, 60),
    "extra-public": (141, 6, 0, 60),
}


def require(message, condition):
    if not condition:
        raise ValueError(message)


def tab(path):
    return list(csv.DictReader(StringIO(path.read_text(encoding="utf-8-sig"))))


def checked_inputs(workbooks=None):
    for p, digest in SOURCES.items():
        require(str(p), sha256(p.read_bytes()).hexdigest() == digest)
    results = archive.check(workbooks=workbooks)
    found = {"V-" + r["site"]: r["value"] for r in results if r["sign"] and not r["range"]}
    expected = {k: "<" + v for k, v in (UPPER | EXTRA).items()}
    expected.update({k: ">" + v for k, v in LOWER.items()})
    require("Table S3 sign roster", expected == found)
    rows = tab(ROOT / archive.ACCEPTED)
    ledger = {r["id"]: r for r in tab(AUDIT / "localities.csv")}
    indexed = {r["EvidenceID"]: r for r in rows}
    require("Wrong roster", len(indexed) == 205 and not set(EXTRA).intersection(indexed))
    for site, level in (UPPER | LOWER | EXTRA).items():
        record = ledger[site]
        require("Wrong archived threshold at " + site, Decimal(record["source_value_cm"]) == Decimal(level))
        if site in EXTRA:
            require(site + " was already used", not record["kind"])
        else:
            observation = indexed[site]
            require(
                site + " changed",
                observation["Kind"] == "measurement" and Decimal(observation["Thickness"]) == Decimal(level),
            )
    return rows, ledger


def reported(rows, ledger, *, with_upper=False, with_lower=False, extras=False):
    # The input IDs double as a check on order. Restored probes go at the end.
    values = [dict(r) for r in rows]
    if extras:
        require("Extras require the upper-bound arm", with_upper)
        for site, level in EXTRA.items():
            raw = ledger[site]
            new = {k: "" for k in values[0]}
            for key in ("Vent Lon", "Vent Lat"):
                new[key] = values[0][key]
            new.update(
                EvidenceID=site,
                Site=raw["site"],
                Lon=raw["longitude"],
                Lat=raw["latitude"],
                Kind="upper_limit",
                Limit_cm=level,
                Reference=raw["reference"] + " Table S3 upper bound.",
            )
            values.append(new)
    for row in values:
        key = row["EvidenceID"]
        if with_upper and key in UPPER or with_lower and key in LOWER:
            row.update(Kind="upper_limit" if key in UPPER else "lower_limit", Limit_cm=row.pop("Thickness"))
            row["Thickness"] = ""
            row["Reference"] += " Table S3 threshold."
    f = StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(values)
    return f.getvalue().encode()


def numerical_identity(a, b):
    require("Event fingerprint", evidence_fingerprint(a) == evidence_fingerprint(b))
    for k in ("xy", "log_value", "log_sd", "censored", "lower_censored", "interval_log_upper", "row_ids"):
        require(
            "Nonidentical numerical input " + k, np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True)
        )


def counts(data):
    return tuple(
        map(
            int,
            (
                (~data.censored).sum(),
                (data.censored & ~data.lower_censored).sum(),
                (data.lower_censored & ~data.interval).sum(),
                data.interval.sum(),
            ),
        )
    )


def read_bytes(blob, folder):
    path = folder / "test.csv"
    path.write_bytes(blob)
    data, meta = read_observations(path)
    require(
        "Vent or digest changed",
        tuple(meta["vent_lonlat"]) == VENT and sha256(blob).hexdigest() == meta["input_sha256"],
    )
    return data


def scenarios(workbooks=None):
    rows, ledger = checked_inputs(workbooks)
    inputs = {
        "inherited": (ROOT / archive.ACCEPTED).read_bytes(),
        "upper": reported(rows, ledger, with_upper=True),
        "lower": reported(rows, ledger, with_lower=True),
        "signed": reported(rows, ledger, with_upper=True, with_lower=True),
        "extra": reported(rows, ledger, with_upper=True, with_lower=True, extras=True),
    }
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        table = {k: read_bytes(blob, folder) for k, blob in inputs.items()}
        alternate = read_bytes(reported(rows, ledger, with_upper=True, extras=True), folder)
        for key, control in (("lower", table["inherited"]), ("signed", table["upper"]), ("extra", alternate)):
            p = folder / "lower.csv"
            p.write_bytes(inputs[key])
            public = fitting_bytes(p)
            fitted = read_bytes(public, folder)
            require("Lower-bound provenance", fitted.reported_minimum.sum() == len(LOWER))
            numerical_identity(fitted, control)
            numerical_identity(fitted.reported_bounds(), table[key])
            if key == "extra":
                inputs["extra-public"] = public
                table["extra-public"] = fitted
    for key, target in COUNTS.items():
        data = table[key]
        require(key + " event counts", counts(data) == target)
        require(key + " continuation changed", legacy.effective_mode(data) == MODE)
        base = table["inherited"]
        first = data.row_ids <= 206
        require(
            key + " changed original observations",
            np.array_equal(data.xy[first], base.xy)
            and np.array_equal(data.row_ids[first], base.row_ids)
            and np.array_equal(data.log_value[first], base.log_value)
            and np.array_equal(data.log_sd[first], base.log_sd)
            and np.array_equal(data.interval_log_upper[first], base.interval_log_upper, equal_nan=True),
        )
    return {k: (inputs[k], table[k]) for k in COUNTS}, ledger


if __name__ == "__main__":
    for k, (blob, d) in scenarios()[0].items():
        print(k, counts(d), sha256(blob).hexdigest(), evidence_fingerprint(d))
