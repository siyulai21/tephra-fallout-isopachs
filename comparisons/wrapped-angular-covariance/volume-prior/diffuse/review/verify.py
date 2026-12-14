"""Compare the blinded repeated-risk reconstruction to the named public paired file only."""
from pathlib import Path
import csv
import math
from hashlib import sha256
import sys

out = Path(__file__).resolve().parent
base = out/"reconstructed.csv"
candidate = Path(sys.argv[1])
if candidate.name != "paired.csv" or not base.exists():
    raise ValueError("Finish reconstruction before passing the public paired.csv")
for path in (base, candidate):
    print(path.name, sha256(path.read_bytes()).hexdigest())
with base.open() as f:
    rows = list(csv.DictReader(f))
with candidate.open() as f:
    others = list(csv.DictReader(f))
assert len(others) == len(rows) == 216
index = {(r["scale_km"],r["layout"],r["mask"],r["truth"],r["prior"]):r for r in others}
assert len(index) == len(rows)
errors = {}
for row in rows:
    mode = {"full":"uncensored","inner":"truncated"}.get(row["mask"], row["mask"])
    key = row["scale"],row["seed"],mode,row["truth"],row["shift"]
    old = index.pop(key)
    assert int(old["sites"]) == (96 if mode=="uncensored" else 72)
    assert int(old["difference_resolved"]) == int(abs(float(row["change"]))>1.e-7)
    terms = {
        "shared_error":float(row["shared"]),
        "independent_error":float(row["independent"]),
        "independent_minus_shared":float(row["change"]),
        "switch_0_to_1":float(row["independent_only"]),
        "switch_1_to_0":float(row["shared_only"]),
        "disagree":float(row["independent_only"])+float(row["shared_only"]),
    }
    for field, value in terms.items():
        difference = abs(value-float(old[field]))
        assert math.isfinite(difference) and difference < 1.e-8, (key,field,difference)
        errors[field] = max(errors.get(field,0.),difference)
    if row["scale"]=="2500" and row["mask"] in ("inner","full") and row["truth"]=="1":
        print(*key[1:], "independent minus shared, pp",100.*float(row["change"]))
assert not index
for field, error in errors.items():
    print("largest absolute error",field,error)
print("All 216 paired rows verified.")
