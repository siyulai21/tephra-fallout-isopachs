"""Rebuild the pre-thesis edition and make every changed observation visible by station."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.andes_chaiten import AUDIT, REPORTED, ROOT, dist
from benchmarks.european_airfall import COLUMNS, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from src.empirical_isopach.core.fitting import MARKER, fitting_bytes

FIXTURE = (ROOT / "comparisons/wrapped-angular-covariance/enco-conditioning/chaiten-328"
           / "chaiten-2008-may-fitting.csv")
OLD_FITTING = "f7cd88a8dc1bd2dd7d726f5fad36e6169ef96861d075c1854c97afe36df1c5cd"
OLD_REPORTED = "54fdb2a73f164f9283fb731856795f907689518b54017a563c1098968342c21d"
REVISIONS = AUDIT / "revisions/changes.csv"


def previous():
    if sha256(FIXTURE.read_bytes()).hexdigest() != OLD_FITTING:
        raise ValueError("Pre-thesis fitting fixture differs")
    rows = []
    for row in read_csv(FIXTURE):
        limit = row.pop(MARKER)
        if limit:
            if row["Kind"] != "measurement" or row["Thickness"] != limit:
                raise ValueError("Invalid minimum in fitting fixture")
            row.update(Kind="lower_limit", Limit_cm=limit, Thickness="")
        rows.append(row)
    if sha256(csv_bytes(COLUMNS, rows)).hexdigest() != OLD_REPORTED:
        raise ValueError("Cannot reproduce the old reported amounts")
    return rows


def event(row):
    n = row["Thickness"] or row["Limit_cm"] or row["Lower_cm"]
    return row["Kind"], n, row["Upper_cm"]


def changes():
    old = previous()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "old.csv"
        path.write_bytes(csv_bytes(COLUMNS, old))
        if fitting_bytes(path) != FIXTURE.read_bytes():
            raise ValueError("Different pre-thesis conversion policy")
    rows = []
    for a, b in zip(old, read_csv(REPORTED), strict=True):
        if a == b:
            continue
        if a["Site"] != b["Site"]:
            raise ValueError("Edition site mismatch")
        name = a["Site"]
        if name.startswith("A5c"):
            reason = "Calibrate map-only symbol on thesis UTM."
        elif name in {"F30", "F26"}:
            reason = "Use thesis UTM. Blank thickness column, keep plotted value."
        elif b["EvidenceID"] == "AR-RA06":
            reason = "Use thesis UTM and layers with decimal correction to B."
        elif b["EvidenceID"].startswith("AR-"):
            reason = "Use thesis UTM and layers with the Fig. 4b α alignment."
        else:
            reason = "Use direct thesis UTM and layer sum."
        d = dist((a["Lon"], a["Lat"]), (b["Lon"], b["Lat"]))
        first, second = event(a), event(b)
        changed = first[0] != second[0] or float(first[1]) != float(second[1]) or first[2] != second[2]
        rows.append(dict(station=name, before=a["EvidenceID"], after=b["EvidenceID"],
                         change_m=f"{d:.2f}", changed_event="yes" if changed else "no",
                         old_kind=first[0], old_cm=first[1], old_high_cm=first[2],
                         new_kind=second[0], new_cm=second[1], new_high_cm=second[2], decision=reason))
    if len(rows) != 72 or sum(float(r["change_m"]) > 0 for r in rows) != 53:
        raise ValueError("Changed edition delta")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    revised = changes()
    result = csv_bytes(list(revised[0]), revised)
    if args.verify:
        if result != REVISIONS.read_bytes():
            raise ValueError("Edition changes differ")
    else:
        REVISIONS.parent.mkdir(parents=True, exist_ok=True)
        REVISIONS.write_bytes(result)
    print("Reconciled", len(revised), "rows including", sum(r["changed_event"] == "yes" for r in revised),
          "changes to values or bounds.")
