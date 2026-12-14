"""Authenticate the published grids and independently re-evaluate their geometry."""

import csv
import json
import math
from pathlib import Path

import numpy as np

import fields
import packet as p

ARCHIVE = "1ea026f486aa5f6dba4004f786c8cd3d56d1e8353beb473c3f695583def4c6b2"
SEAL = "5db33734116e5ad911106a3b01ed5062e07f16cd4de30702b8f585f71cd6cf6a"
POST = "2f4ce942a0e2d8f445c0603a5bb2c37d229e30bf8bc9efdef304ca22e7ecbe4a"
POSTCODE = "c30a80823ec7416de229d5ed469c82cf2d9d43b9d0e561dad2b6ce0897d97506"
GUARD = "94cbb8cbc84801e952afc074b042b9354de72564125e08e85d90023e32d9a978"
RESOLUTION = "3ffc6309a76b0512828c413a83a756683dc1bf628e118e8faff0bf972b482647"
CODE = Path(__file__).resolve().parent
ORDER = ("SCORING.md", "reduce.py", "overlap.py", "summaries.py", "PLAN.md", "preflight.json",
         "environment.py", "networks.py", "probability.py", "worker.py", "inventory.py", "batch.py")


def hash_rows(entries, names):
    p.check(set(entries) == set(names))
    return p.hash_blob("".join(f"{entries[k]}  {k}\n" for k in names).encode())


def listfiles(folder, expected):
    manifest = folder / "SHA256SUMS"
    p.require_hash(manifest, expected)
    paths = {}
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ")
        p.check(name not in paths and name == Path(name).name)
        p.require_hash(folder / name, checksum)
        paths[name] = checksum
    p.check({f.name for f in folder.iterdir()} == set(paths) | {"SHA256SUMS"})
    return paths


def fingerprint(folder, records, meta):
    p.require_hash(folder/"ORIGINAL.md", p.PLAN)
    p.require_hash(folder/"POSTCHECK.md", POST)
    p.require_hash(folder/"seal.json", SEAL)
    seal = json.loads((folder/"seal.json").read_bytes())
    scoring, source = seal["scoring"], seal["guard"]
    p.check(hash_rows(scoring, ORDER) == p.SOURCE)
    p.check(hash_rows(source, ["PLAN.md", "arithmetic.py", "audit.py"]) == POSTCODE)
    original = seal["signed_units"]
    p.check(len(original) == 119 and hash_rows(original, sorted(original)) == p.INVENTORY)
    p.check(p.hash_blob(p.encode(seal["preflight"])) == p.PREFLIGHT)
    p.check(scoring["PLAN.md"] == p.PLAN and source["PLAN.md"] == POST)
    p.check(seal["preflight"]["metadata"] == meta["metadata"])
    p.check(original["inputs/fixed.npz"] == meta["archive_sha256"])
    p.check(original["inputs/fixed.json"] == p.FIXED)
    for name, record in records.items():
        stem = f"complete/{name}/"
        encoded = p.encode(record)
        p.check(p.hash_blob(encoded) == original[stem+"receipt.json"])
        p.check(record["archive_sha256"] == original[stem+"archive.npz"])
        p.check(p.hash_blob((p.hash_blob(encoded)+"\n").encode()) == original[stem+"receipt.sha256"])
        p.check(record["identity"]["metadata"] == meta["metadata"])
    p.require_hash(CODE/"fields.py", meta["metadata"]["audit_source"]["fields.py"])
    p.require_hash(CODE/"arithmetic.py", source["arithmetic.py"])
    for file in ("overlap.py", "summaries.py", "probability.py", "networks.py"):
        p.require_hash(CODE/file, scoring[file])
    return seal


def geometry(meta, arrays):
    """Check fresh radial inversion and Jacobian without running the fitted model."""
    d = fields.D
    xy = arrays["nodes.f64"][:, :2]
    r, theta, w = arrays["nodes.f64"][:, 2:].T
    east, north = fields.metric(xy).T
    p.check(np.max(abs(np.hypot(east, north)-r)) < 1e-9)
    p.check(np.max(abs((north+1j*east)/r-np.exp(1j*theta))) < 1e-12)
    p.check(np.all((r > 0) & (r < d)))
    for j, g, sl in p.grids(meta):
        area = math.fsum(w[sl])/(math.pi*d*d)-1
        p.check(abs(area) <= .01 and abs(area-g["earth_relative"]) < 1e-12)
        if j < 2:
            continue
        n = g["size"]
        m = 2*round((((5**.5-1)/2)*n-1)/2)+1
        p.check(m == g["generator"] and math.gcd(m, n) == 1)
        u, v = np.random.Generator(np.random.PCG64(g["seed"])).random(2)
        f = ((m*np.arange(n)) % n)/n
        expected = 2*math.pi*((f+v) % 1)
        p.check(np.max(abs(np.exp(1j*theta[sl])-np.exp(1j*expected))) < 2e-11)
        z = r[sl]
        b = math.log1p(d/8)
        cdf = (np.log1p(z/8)/b + (1+128/d)*z/(128+z))/2
        derivative = .5/(b*(z+8)) + 64*(1+128/d)/(z+128)**2
        p.check(np.max(abs(cdf-(np.arange(n)+u)/n)) < 2e-14)
        p.check(np.max(abs(w[sl]*n*derivative/(2*math.pi*z)-1)) < 1e-13)
    worst = 0.
    for i, block in enumerate(p.BLOCKS):
        shape, s = block.split("-")
        bearing = fields.bear(int(s))
        _, all_sites = next(fields.design(int(s), shape))
        maximum = float(np.max(fields.radius(all_sites["xy"])))
        documented = meta["truth"][block]
        p.check(abs(documented["last"]-maximum) < 1e-9 and maximum > 300)
        p.check(abs(documented["orientation"]-bearing) < 1e-14)
        radial = np.searchsorted([12., 30., 100., 300., maximum], r, side="right")
        sector = np.floor(((theta-bearing+math.pi/4) % (2*math.pi))/(math.pi/2))
        p.check(np.array_equal(4*radial+sector, arrays["cell.u8"][i]))
        computed = fields.truth(shape, xy, bearing)
        archived = arrays["truth.f64"][i]
        worst = max(worst, float(np.max(np.abs(computed-archived))))
        p.check(worst <= p.EPS)
        for t in p.LEVELS:
            p.check(np.array_equal(computed >= math.log(t), archived >= math.log(t)))
        for j, _, sl in p.grids(meta):
            frac = math.fsum(w[sl]*np.exp(archived[sl]))*1e-5/fields.rest(shape, 0)-1
            p.check(abs(frac-documented["relative_volume_error"][j]) < 1e-12)
    return worst


def verified(folder, calibration):
    meta, records, arrays = p.read(folder/"ordinal.zip", ARCHIVE)
    p.original_units(calibration, records, arrays["nodes.f64"], arrays["bands.u8"])
    p.require_hash(calibration/"instrument/resolution.csv", RESOLUTION)
    with (calibration/"instrument/resolution.csv").open(encoding="utf-8", newline="") as fp:
        old = {(r["shape"], int(r["seed"]), r["arm"]): r for r in csv.DictReader(fp)}
    p.check(len(old) == 36)
    seal = fingerprint(folder, records, meta)
    discrepancy = geometry(meta, arrays)
    return meta, records, arrays, seal, old, discrepancy
