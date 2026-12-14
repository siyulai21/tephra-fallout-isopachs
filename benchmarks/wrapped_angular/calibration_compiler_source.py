"""Public Mingari v1 inputs and optional local fingerprint check of the v2 archive."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "comparisons/wrapped-angular-covariance/calibration/calbuco-2015/compiler"
REFERENCE = Path("data/sources/calbuco-2015/calbuco2015.zip")
PRIOR = "479240bc6a9e87ee67720184470edac6363d5cc6"
DESIGN = "1ef9768f29e1d36c2df581fa52980b1b13e8e2ad"
FROZEN = {
    "PLAN.md": "acba21c89d1589551a0f72fc89317ce85cd9351ca7865089fe1b5e91d91b20ff",
    "sources.json": "4a02185e2a11c973fb5ffb8b63e0e5bed9fef4a59977f7e28fc1b47840e54fc8",
}
V1 = "calbuco2015-master/POST_DATA/"
V2 = "assimilation-master/DATA/"
FEEDS = ("grl54177.csv", "reckziegel.csv")
REMOVED = {"V-Cz.18": "ambiguous", "V-CAL002": "ambiguous",
           "V-Cz.n.a.2": "ambiguous", "R-C22": "repeated"}


def check(test, why):
    if not test:
        raise ValueError(why)


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def manifest():
    for file, expected in FROZEN.items():
        check(digest((OUT / file).read_bytes()) == expected, "Changed registration")
    record = json.loads((OUT / "sources.json").read_bytes())
    for name in FEEDS:
        check(record["v1"]["selected_sha256"][V1 + name] ==
              record["v2"]["selected_sha256"][V2 + name], "Different station feeds")
    return record


def archive(path: Path, release: dict) -> dict[str, bytes]:
    """Only read pinned files, never import software, extract a directory or parse a map."""
    data = path.read_bytes()
    check(len(data) == release["bytes"] and digest(data) == release["sha256"],
          "Unexpected archive digest")
    with ZipFile(BytesIO(data)) as z:
        check(z.comment.decode() == release["zip_comment"], "ZIP release")
        selected = release["selected_sha256"]
        check(all(z.namelist().count(k) == 1 for k in selected), "Member multiplicity")
        contents = {k: z.read(k) for k in selected}
    check({k: digest(b) for k, b in contents.items()} == selected, "Changed ZIP members")
    return contents


def csv_rows(data: bytes):
    return list(csv.DictReader(StringIO(data.decode("utf-8"), newline="")))


@dataclass(frozen=True)
class Sites:
    key: tuple[str, ...]
    lat: np.ndarray
    lon: np.ndarray
    value: np.ndarray
    records: list[dict]


def sites(prior_root: Path, version2: Path | None = None) -> Sites:
    metadata = manifest()
    inputs = archive(prior_root / REFERENCE, metadata["v1"])
    if version2 is not None:
        other = archive(version2, metadata["v2"])
        check(all(other[V2 + k] == inputs[V1 + k] for k in FEEDS), "CSV byte mismatch")
    deposit = csv_rows(inputs[V1 + "deposit.csv"])
    records, keep, skipped = [], {}, {}
    for name, prefix, dataset, count in zip(FEEDS, ("V-", "R-"), ("assimila", "valida"), (163, 45)):
        raw = csv_rows(inputs[V1 + name])
        check(len(raw) == count and len(deposit) == 208, "Release size")
        for j, row in enumerate(raw, 2):
            key = prefix + row["label"]
            check(key not in keep and key not in skipped, "Duplicate key")
            a, b = Decimal(row["thickness_min"]), Decimal(row["thickness_max"])
            y = (a + b) / 2
            x = Decimal(row["latitude"]), Decimal(row["longitude"]), y
            previous = deposit[len(records)]
            check(0 <= a <= b and previous["dataset"] == dataset and
                  x[:2] == (Decimal(previous["latitude"]), Decimal(previous["longitude"])) and
                  abs(Decimal(previous["thickness"]) - y) <= Decimal("1e-12"), "Midpoint check")
            reason = REMOVED.get(key, "")
            records.append(dict(evidence_id=key, member=name, feed_row=j,
                                v1_deposit_row=len(records) + 2,
                                v2_index="" if reason else len(keep),
                                v2_exclusion=reason, affinity_floor=int(y < Decimal("0.1"))))
            (skipped if reason else keep)[key] = x
    check(set(skipped) == set(REMOVED) and skipped["R-C22"] == keep["R-C11"],
          "Unmatched exclusion or repeated site")
    check(len(keep) == 204 and sum(k.startswith("V-") for k in keep) == 160 and
          len({x[:2] for x in keep.values()}) == 204, "Unexpected retained positions")
    lat, lon, value = np.asarray(list(keep.values()), dtype=float).T
    check(np.isfinite([lat, lon, value]).all() and np.all(value >= 0), "Data domain")
    return Sites(tuple(keep), lat, lon, value, records)
