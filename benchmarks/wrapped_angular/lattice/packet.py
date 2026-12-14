"""Encode and verify the fixed four-level artificial footprint experiment."""

from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

PLAN = "61b1cfcbdc60e83128306ed52c282a2b65ddfa6fc0a8b1ec38b9465ace571c9c"
PREFLIGHT = "38f0790ef225427bd80d1fbb9ad0dc0c07a5d32220c9386f51e932df09f7000b"
INVENTORY = "7c86ade50f683f0a286a9958b52d8de044b55ab6806a7729af33ee7c41a842f3"
SCORES = "e657d7bc91fefaa51991ad777c53d226054854751d39bbb358d2c86819c9ba22"
SOURCE = "efca97f85ba820356e41e98021d69d762ea679acac81e2219dcce8da0ce807b2"
FIXED = "2187412f59e66954a180cad13beb5d3fa68550acf59e31b2cc66eb8ee47a3128"
RECEIPTS = "4d0d95748feab9f1a1e9a602a1fe4ba9c2e08db87741dc4b0222a9002b7f11ac"
ORIGINAL = "96e4ab8800b41f0c1484341db45d9974b9d766dc14a7ea2f657f3f4971037b30"
DEVICE = "ce674c0e104dc388ed6b6b2b7ee27edcc07153c1a42818f60991474b67b22982"
ORDERED = "2b96698f95f4ce7e016fc21d2004cb52a7106e041b207fc621368d675dd945ab"
ENGINE_RECORD = "f4893a1644177acace24e26167ea5a1df9243238d77fd7e9f57cf666bd8e8299"
PROBES = "a236615859840c4bba53db4d578ad71bf5eb57e8f7ed16b99ec5e71969008339"
ARMS = ("censored", "capped", "inspected")
BLOCKS = tuple(f"{shape}-{s}" for shape in ("single", "fork", "secondary", "diffuse")
               for s in (72437, 191411, 333667))
LEVELS = (.5, 1., 8., 32.)
SEEDS = (75109, 91397, *range(389017991, 389017999), *range(389018001, 389018009))
NODES = 86016
EPS = 1e-9
SHAPES = {
    "nodes.f64": (NODES, 5),
    "truth.f64": (12, NODES),
    "cell.u8": (12, NODES),
    "bands.u8": (12, 3, NODES),
    "controls.f64": (12, 3, 18, 4, 5),
}


def check(ok, message="Inconsistent footprint package"):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def hash_blob(content):
    return sha256(content).hexdigest()


def file_hash(path):
    check(path.is_file() and not path.is_symlink(), f"Need a regular file at {path}")
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(262144), b""):
            h.update(chunk)
    return h.hexdigest()


def require_hash(path, expected):
    check(file_hash(path) == expected, f"SHA-256 mismatch at {path.name}")


FLAGS = {"cdf_exact", "labels_exact", "targets_exact", "weights_exact",
         "counts_exact", "old_quantiles_exact"}


def verify_comparison(flags, diagnostic, original):
    """Elapsed times can differ. Every claim and numerical diagnostic must match."""
    check(type(flags) is dict and set(flags) == FLAGS and all(x is True for x in flags.values()),
          "Incomplete or nonboolean comparison")
    def without_times(report):
        return encode({k: v for k, v in report.items() if k != "profile"})
    check(without_times(diagnostic) == without_times(original),
          "Regenerated diagnostics differ from the historical record")


def regenerated_receipt(folder, name, original):
    """Check a fresh unit before its payload is independently re-evaluated."""
    check(folder.is_dir() and not folder.is_symlink())
    check({x.name for x in folder.iterdir()} ==
          {"complete.json", "archive.npz", "diagnostics.json", "comparison.json"})
    receipt = folder/"complete.json"
    check(receipt.is_file() and not receipt.is_symlink())
    raw = receipt.read_bytes()
    r = json.loads(raw)
    check(encode(r) == raw and set(r) == {"name", "verified", "raw_sha256", "diagnostics_sha256"})
    check(r["name"] == name)
    require_hash(folder/"archive.npz", r["raw_sha256"])
    require_hash(folder/"diagnostics.json", r["diagnostics_sha256"])
    require_hash(folder/"comparison.json", hash_blob(encode(r["verified"])))
    raw = (folder/"diagnostics.json").read_bytes()
    diagnostic = json.loads(raw)
    check(encode(diagnostic) == raw)
    verify_comparison(r["verified"], diagnostic, original)
    return r, diagnostic


def canonical_array(a):
    check(a.dtype == np.float64 or a.dtype == np.uint8)
    return a.astype("<f8" if a.dtype == np.float64 else "u1", copy=False).tobytes(order="C")


def grids(info):
    check(len(info["grids"]) == 18)
    start = 0
    for j, g in enumerate(info["grids"]):
        size = 2048 if j < 10 else 8192
        pos = j if j < 2 else (j - 2) % 8
        check(g["seed"] == SEEDS[j] and g["shift"] == pos and g["pair"] == pos // 2)
        check(g["size"] == size and g["geometry"] == ("sobol" if j < 2 else "lattice"))
        yield j, g, slice(start, start + size)
        start += size
    check(start == NODES)


def original_units(calibration, records, nodes, classification):
    """Match all 36 source laws to public probe archives and the repeated point control."""
    old = calibration / "synthetic/local-direction.zip"
    new = calibration / "instrument/instrument.zip"
    inputs = calibration / "synthetic/inputs.npz"
    require_hash(old, ORIGINAL)
    require_hash(new, DEVICE)
    require_hash(inputs, PROBES)
    with np.load(inputs, allow_pickle=False) as z:
        check(np.array_equal(z["probes"], nodes[:4096, :2]))
        check(np.array_equal(z["weights"].ravel(), nodes[:4096, 4]))
    with zipfile.ZipFile(old) as point, zipfile.ZipFile(new) as event:
        for src, count in [(point, 169), (event, 27)]:
            check(len(src.namelist()) == len(set(src.namelist())) == count)
            check(hash_blob(src.read("engine.json")) == ENGINE_RECORD)
        text = "".join(f"{hash_blob(event.read(k))}  {k}\n" for k in sorted(event.namelist()))
        check(hash_blob(text.encode()) == ORDERED)
        check(point.read("single-72437-capped.npz") == event.read("control.npz"))
        for i, block in enumerate(BLOCKS):
            for j, name in enumerate(ARMS):
                source = block + "-" + ("capped" if name == "censored" else name)
                folder = event if name == "censored" else point
                kind = "supplement" if name == "censored" else "reference"
                rec = records[f"{block}-{name}"]
                ident = rec["identity"]
                record = folder.read(source + ".json")
                data = json.loads(record)
                values = folder.read(source + ".npz")
                key = dict(json_sha256=hash_blob(record), npz_sha256=hash_blob(values), name=source,
                           role=kind, survey_sha256=data["identity"]["survey_sha256"])
                check(ident["previous"] == key and ident["case"] == f"{block}-{name}")
                check(ident["preflight_sha256"] == PREFLIGHT and ident["treatment"] == name)
                check(ident["probe_sha256"] == data["identity"]["probe_sha256"])
                check(ident["block"] == [block.split("-")[0], int(block.split("-")[1])])
                check(data["archive_sha256"] == key["npz_sha256"])
                check(data["passed"] and data["mode"] == "local-direction" and data["sites"] == 96)
                check(rec["shifts"] == 8 and rec["diagnostics"]["bridge_log_max"] == 0)
                with np.load(io.BytesIO(values), allow_pickle=False) as raw:
                    x = raw["log_cm"]
                check(x.shape == (3, 4096) and hash_blob(canonical_array(x)) == ident["previous_log_sha256"])
                mask = x[1] >= np.log(LEVELS)[:, None]
                check(np.array_equal(mask, np.arange(4)[:, None] < classification[i, j, :4096]))


def classify(cdf, selected, info):
    """Lossless decisions for this study only. Any boundary exception blocks compression."""
    check(cdf.dtype == np.float64 and cdf.shape == (4, NODES) and np.isfinite(cdf).all())
    check(cdf.min() >= -1e-12 and cdf.max() <= 1. + 1e-12 and np.diff(cdf, axis=0).min() >= -1e-12)
    check(selected.dtype == np.float64 and selected.shape == (18, 4, 4) and np.isfinite(selected).all())
    check(np.min(np.abs(cdf - .5)) > 2*EPS, "A point is too close to the cut to use this archive format")
    mask = cdf <= .5
    ordinal = mask.sum(axis=0, dtype=np.uint8)
    check(np.array_equal(np.arange(4)[:, None] < ordinal, mask), "Thresholds are not nested")
    out = np.empty((18, 4, 5))
    for j, _, sl in grids(info):
        p = cdf[:, sl]
        k = np.argmin(abs(p - .5), axis=1)
        check(np.array_equal(selected[j, 0], k))
        out[j, :, 0] = k
        out[j, :, 1] = p[np.arange(4), k]
        out[j, :, 2:] = selected[j, 1:].T
    return ordinal, out


def check_content(meta, rec, arrays):
    check(tuple(meta["blocks"]) == BLOCKS and tuple(meta["arms"]) == ARMS)
    check(tuple(meta["levels_cm"]) == LEVELS)
    check(set(rec) == {f"{b}-{a}" for b in BLOCKS for a in ARMS})
    check(set(arrays) == set(SHAPES))
    for key, shape in SHAPES.items():
        dtype = np.uint8 if key.endswith(".u8") else np.float64
        x = arrays[key]
        check(x.shape == shape and x.dtype == dtype and np.isfinite(x).all())
    nodes = arrays["nodes.f64"]
    check(nodes[:, 2].min() > 0 and nodes[:, 4].min() > 0)
    check(arrays["cell.u8"].max() < 24)
    for lev in LEVELS:
        check(np.min(np.abs(arrays["truth.f64"] - math.log(lev))) > 2*EPS)
    labels = arrays["bands.u8"]
    check(labels.max() <= 4)
    controls = arrays["controls.f64"]
    receipt_hash = []
    for i, block in enumerate(BLOCKS):
        for j, name in enumerate(ARMS):
            unit = f"{block}-{name}"
            r = rec[unit]
            check(r["diagnostics"]["checks"]["passed"] is True)
            check(r["diagnostics"]["completion"]["count"] == 8192)
            check(r["diagnostics"]["mode"] == "local-direction")
            receipt_hash.append(f"{hash_blob(encode(r))}  {unit}/receipt.json\n")
            for gi, g, sl in grids(meta):
                k, native, scalar, median, probability = controls[i, j, gi].T
                check(np.min(k) >= 0 and np.max(k) < g["size"] and np.all(k == np.floor(k)))
                check(np.min(abs(native - .5)) > 2*EPS)
                check(np.max(abs(scalar - native)) <= 1e-10 and np.max(abs(probability - .5)) <= 1e-8)
                check(np.array_equal(native <= .5, median >= np.log(LEVELS)))
                check(np.array_equal(native <= .5, np.arange(4) < labels[i, j, sl][k.astype(int)]))
    check(hash_blob("".join(sorted(receipt_hash)).encode()) == RECEIPTS)


def read(packet, expected):
    """Validate pinned bytes and shape. Never execute or extract an archive member."""
    require_hash(packet, expected)
    with zipfile.ZipFile(packet) as src:
        check(sorted(src.namelist()) == sorted([*SHAPES, "metadata.json", "receipts.json"]))
        meta = json.loads(src.read("metadata.json"))
        rec = json.loads(src.read("receipts.json"))
        arrays = {}
        for key, shape in SHAPES.items():
            datatype = "<f8" if key.endswith(".f64") else "u1"
            check(src.getinfo(key).file_size == math.prod(shape)*np.dtype(datatype).itemsize)
            arrays[key] = np.frombuffer(src.read(key), datatype).reshape(shape)
    check_content(meta, rec, arrays)
    check(meta["format"] == "saturation-footprints-v1")
    for key, arr in arrays.items():
        check(meta["sha256"][key] == hash_blob(canonical_array(arr)))
    check(meta["sha256"]["receipts.json"] == hash_blob(encode(rec)))
    keys = ("arms", "levels_cm", "format", "sha256", "dimensions", "raw_cdf_sha256",
            "nodes_columns", "controls_columns", "nominal_equals_both_perturbations")
    original = {k:v for k,v in meta.items() if k not in keys}
    check(hash_blob(encode(original)) == FIXED)
    check(meta["nominal_equals_both_perturbations"] is True)
    check(meta["dimensions"] == {k:list(v) for k,v in SHAPES.items()})
    return meta, rec, arrays
