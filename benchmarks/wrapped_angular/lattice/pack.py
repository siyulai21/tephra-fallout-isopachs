"""Encode completed 36-case recalculations on fresh paths. No fit or publication."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import packet as p


def packet_files(source, calibration):
    """Historical conversion for custodians of complete original run records."""
    fixed = source / "inputs/fixed.json"
    p.require_hash(fixed, p.FIXED)
    info = json.loads(fixed.read_bytes())
    path = source / "inputs/fixed.npz"
    p.require_hash(path, info["archive_sha256"])
    with np.load(path, allow_pickle=False) as z:
        p.check(sorted(z.files) == ["cell", "nodes", "truth"])
        arrays = {"cell.u8": z["cell"], "nodes.f64": z["nodes"], "truth.f64": z["truth"]}
    bands = arrays["bands.u8"] = np.empty(p.SHAPES["bands.u8"], dtype=np.uint8)
    controls = arrays["controls.f64"] = np.empty(p.SHAPES["controls.f64"])
    roster = source / "complete"
    p.check({x.name for x in roster.iterdir()} == {f"{b}-{a}" for b in p.BLOCKS for a in p.ARMS})
    records, hashes = {}, {}
    for i, block in enumerate(p.BLOCKS):
        for j, arm in enumerate(p.ARMS):
            name = f"{block}-{arm}"
            folder = roster / name
            p.check(not folder.is_symlink() and folder.is_dir())
            js = folder / "receipt.json"
            p.require_hash(js, (folder/"receipt.sha256").read_text().strip())
            record = records[name] = json.loads(js.read_bytes())
            p.check(p.encode(record) == js.read_bytes())
            p.require_hash(folder/"archive.npz", record["archive_sha256"])
            with np.load(folder/"archive.npz", allow_pickle=False) as archive:
                p.check(sorted(archive.files) == ["cdf", "checks", "old_log_cm"])
                current, selected, bridge = archive["cdf"], archive["checks"], archive["old_log_cm"]
            p.check(p.hash_blob(p.canonical_array(bridge)) == record["identity"]["previous_log_sha256"])
            hashes[name] = p.hash_blob(p.canonical_array(current))
            bands[i, j], controls[i, j] = p.classify(current, selected, info)
    info.update(arms=list(p.ARMS), levels_cm=list(p.LEVELS), format="saturation-footprints-v1",
                nominal_equals_both_perturbations=True, raw_cdf_sha256=hashes,
                dimensions=p.SHAPES, nodes_columns=["x", "y", "radius_km", "bearing_rad", "area_km2"],
                controls_columns=["closest_index", "native_cdf", "erfc_cdf", "median_log_cm", "median_cdf"])
    p.check_content(info, records, arrays)
    p.original_units(calibration, records, arrays["nodes.f64"], bands)
    files = {k:p.canonical_array(x) for k,x in arrays.items()}
    files["receipts.json"] = p.encode(records)
    info["sha256"] = {k:p.hash_blob(x) for k,x in files.items()}
    files["metadata.json"] = p.encode(info)
    return files


def regenerated(source, study, calibration):
    """Replace the encoded predictions with a reproduction from 36 fresh raw units.

    Runtime and model receipts stay tied to the historical fits. This route
    requires the archived stimulus and signed metadata and checks the full
    CDF hash before encoding. It never asserts that timing can be reproduced.
    """
    import inputs
    info, records, arrays, _, _, _ = inputs.verified(study, calibration)
    p.check({x.name for x in source.iterdir()} == set(records))
    bands = np.empty(p.SHAPES["bands.u8"], dtype=np.uint8)
    controls = np.empty(p.SHAPES["controls.f64"])
    for i, block in enumerate(p.BLOCKS):
        for j, arm in enumerate(p.ARMS):
            name = f"{block}-{arm}"
            folder = source / name
            p.regenerated_receipt(folder, name, records[name]["diagnostics"])
            with np.load(folder/"archive.npz", allow_pickle=False) as raw:
                p.check(sorted(raw.files) == ["cdf", "checks", "old_log_cm"])
                cdf, selected, bridge = raw["cdf"], raw["checks"], raw["old_log_cm"]
            p.check(bridge.shape == (3, 4096))
            p.check(p.hash_blob(p.canonical_array(bridge)) == records[name]["identity"]["previous_log_sha256"])
            p.check(p.hash_blob(p.canonical_array(cdf)) == info["raw_cdf_sha256"][name])
            bands[i,j], controls[i,j] = p.classify(cdf, selected, info)
    arrays["bands.u8"] = bands
    arrays["controls.f64"] = controls
    p.check_content(info, records, arrays)
    files = {k:p.canonical_array(x) for k,x in arrays.items()}
    files["receipts.json"] = p.encode(records)
    p.check({k:p.hash_blob(x) for k,x in files.items()} == info["sha256"])
    files["metadata.json"] = p.encode(info)
    return files


def create(destination, files):
    with destination.open("xb") as fp, zipfile.ZipFile(fp, "w") as z:
        for key in sorted(files):
            entry = zipfile.ZipInfo(key, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, files[key], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    p.read(destination, p.file_hash(destination))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--assembly", type=Path, help="Original sealed full-probability run")
    mode.add_argument("--units", type=Path, help="Complete set regenerated with refit.py")
    cli.add_argument("--calibration", type=Path, required=True)
    cli.add_argument("--study", type=Path)
    cli.add_argument("--new", type=Path, required=True)
    args = cli.parse_args()
    if args.units:
        study = args.study or args.calibration/"instrument/lattice"
        content = regenerated(args.units, study, args.calibration)
    else:
        content = packet_files(args.assembly, args.calibration)
    create(args.new, content)
    print(p.file_hash(args.new))
