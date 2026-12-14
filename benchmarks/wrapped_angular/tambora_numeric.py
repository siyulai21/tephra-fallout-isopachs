"""Recover the binary input of each Tambora fit across numerical environments.

The first-stage profiles contain hashes of arrays after projection and log
conversion. Library versions can change the last bit. Archive each distinct
coordinate once and check its geography independently. No fit or private data
are needed to recover the 25 hashes.
"""

import argparse
import csv
from hashlib import sha256
import io
import math
from pathlib import Path
from struct import pack

OUT = Path(__file__).resolve().parents[2] / "data/audits/tambora-1815/legacy"
COLUMNS = ("line", "lon", "lat", "x_km", "y_km", "ln_cm")


def key(r):
    return int(r["line"]), float(r["lon"]), float(r["lat"])


def extract():
    """Recover from the driver only in a build with matching fingerprints."""
    from .tambora_legacy import surveys

    seen = {}
    for _, data, rows in surveys():
        positions = {r["line"]: r for r in rows}
        for line, xy, depth in zip(data.row_ids, data.xy, data.log_value, strict=True):
            k = key(positions[line])
            record = (*k, *map(float, xy), float(depth))
            if seen.setdefault(k, record) != record:
                raise ValueError("Point identity depends on design")
    raw = io.StringIO(newline="")
    writer = csv.writer(raw, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(seen[k] for k in sorted(seen))
    return raw.getvalue()


def project(lon, lat):
    """Snyder (1987), USGS PP 1395, pp. 185–187. Oblique ellipsoidal LAEA, km."""
    a = 6378.137
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    e = math.sqrt(e2)

    def q(phi):
        s = math.sin(phi)
        return (1 - e2) * (s / (1 - e2 * s**2) + math.atanh(e * s) / e)

    qp = q(math.pi / 2)
    radius = a * math.sqrt(qp / 2)
    phi0 = math.radians(-8.25)
    beta0 = math.asin(q(phi0) / qp)
    beta = math.asin(q(math.radians(lat)) / qp)
    dlon = math.radians(lon - 118)
    m0 = math.cos(phi0) / math.sqrt(1 - e2 * math.sin(phi0) ** 2)
    d = a * m0 / (radius * math.cos(beta0))
    s0, c0 = math.sin(beta0), math.cos(beta0)
    s, c = math.sin(beta), math.cos(beta)
    b = radius * math.sqrt(2 / (1 + s0 * s + c0 * c * math.cos(dlon)))
    return b * d * c * math.sin(dlon), b / d * (c0 * s - s0 * c * math.cos(dlon))


def fingerprint(rows):
    """Pack canonical points and the three all-zero arrays plus missing upper endpoints."""
    ordered = sorted(rows)
    if len(set((x, y) for x, y, _ in ordered)) != len(ordered):
        raise ValueError("Repeated Tambora position")
    h = sha256()
    for x, y, _ in ordered:
        h.update(pack("<dd", x, y))
    for _, _, depth in ordered:
        h.update(pack("<d", depth))
    h.update(pack("<d", 0) * (3 * len(rows)))
    h.update(pack("<d", math.nan) * len(rows))
    return h.hexdigest()


def table(stream):
    reader = csv.DictReader(stream)
    if tuple(reader.fieldnames) != COLUMNS:
        raise ValueError("Wrong numeric columns")
    lookup = {}
    for r in reader:
        k = key(r)
        if k in lookup or None in r:
            raise ValueError("Duplicate or malformed numeric input")
        values = tuple(float(r[c]) for c in COLUMNS[3:])
        if not math.dist(project(*k[1:]), values[:2]) <= 1e-9:
            raise ValueError("Displaced projected coordinate")
        lookup[k] = values
    return lookup


def recover(conditions, numeric):
    used = set()
    cases = {}
    for r in conditions:
        if r["included"] == "True":
            k = key(r)
            used.add(k)
            if k not in numeric or not abs(math.log(float(r["cm"])) - numeric[k][2]) <= 2e-15:
                raise ValueError("Unidentified row or changed depth")
            cases.setdefault(r["survey"], []).append(numeric[k])
        elif r["included"] != "False":
            raise ValueError("Bad inclusion flag")
    if used != numeric.keys():
        raise ValueError("Unused numeric coordinates")
    return {name: fingerprint(points) for name, points in cases.items()}


def check(path, content):
    with (path / "conditions.csv").open(newline="") as source:
        evidence = recover(csv.DictReader(source), table(io.StringIO(content)))
    with (path / "surveys.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 25 or len(evidence) != 25 or evidence != {r["survey"]: r["evidence"] for r in rows}:
        raise ValueError("Numeric input identity mismatch, retain the original data")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument(
        "--extract", action="store_true", help="Rebuild coordinates only in the original environment"
    )
    a = parser.parse_args()
    file = a.input / "numeric.csv"
    raw = extract() if a.extract else file.read_text()
    check(a.input, raw)
    if a.extract:
        file.write_text(raw)
    print("Matched the 25 exact geographic survey fingerprints")


if __name__ == "__main__":
    main()
