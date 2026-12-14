"""Verify the separate artificial saturation study without refitting or altering its driver.

This is a consistency check. For a later replay, supply the trusted SHA-256
over all file digests to detect even internally coherent changes to summaries.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from . import calibration_instrument as trial
from . import calibration_design as design
from . import calibration_receipts as receipts

require = receipts.require
DRIVER = "de0ce3dc3a8527fd95d408fc0c6d72e6cd689881c9697d8998c9617b32ea0744"
ENGINE = "f4893a1644177acace24e26167ea5a1df9243238d77fd7e9f57cf666bd8e8299"


def unique(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "Repeated receipt field")
    return fields


def finite(token):
    raise ValueError(f"Nonfinite number in JSON: {token}")


def load_arrays(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        require(sorted(archive.files) == ["draws", "log_cm"], "Repeated or unexpected array")
        arrays = dict(archive)
    for x in arrays.values():
        require(x.dtype == np.dtype("<f8") and np.isfinite(x).all(), "Invalid array type or values")
    return arrays


def byte_inventory(files):
    """Also bind JSON values which cannot be recomputed from the available arrays."""
    rows = [f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())]
    return sha256("".join(rows).encode("ascii")).hexdigest()


def load_files(location, names, partial=False):
    valid = {"engine.json"} | {f"{name}.{ext}" for name in names for ext in ("json", "npz")}
    require(not location.is_symlink(), "Use a trusted directory or archive directly")
    if location.is_dir():
        paths = list(location.iterdir())
        if partial:
            ready = {name for name in names if (location / (name + ".json")).is_file()}
            require(not ready or "control" in ready, "Missing replay control")
            valid = {"engine.json"} | {f"{n}.{x}" for n in ready for x in ("json", "npz")}
        require(
            {p.name for p in paths} == valid and all(not p.is_symlink() and p.is_file() for p in paths),
            "Check the full set of unit files",
        )
        return {p.name: p.read_bytes() for p in paths}
    require(not partial, "Check partial progress on a directory")
    with zipfile.ZipFile(location) as z:
        require(sorted(z.namelist()) == sorted(valid), "Check all units and duplicate names")
        return {k: z.read(k) for k in z.namelist()}


def mask_check(jobs, cases):
    supplied = {name: data for name, _, _, _, data in cases}
    targets = {(shape, seed) for shape in design.FIELDS for seed in design.SEEDS}
    require(
        set(jobs) == {"control"} | {f"{shape}-{s}-capped" for shape, s in targets},
        "All twelve events plus the point replay are required",
    )
    seen = set()
    for shape, seed in sorted(targets):
        key = f"{shape}-{seed}-capped"
        full = supplied[f"{shape}-{seed}-inspected"]
        cap = supplied[key]
        d = jobs[key]
        bearing, xy, epsilon, _, _ = design.layout(seed)
        noisy = design.true_log_cm(shape, xy, bearing) + epsilon
        # The original generator rounds the log reading to ten decimals before testing
        # the unrounded threshold. Also check the unrounded noisy reading itself.
        pos = full.row_ids - 1
        require(sorted(pos) == list(range(96)), "Inconsistent inspected observation IDs")
        high = noisy[pos] >= np.log(design.CAP)
        low = noisy[pos] < np.log(design.THRESHOLD)
        require(
            np.array_equal(high, cap.reported_minimum) and np.array_equal(low, cap.censored),
            "Rounding or observation mask differs",
        )
        require(
            np.array_equal(d.lower_censored, high)
            and np.array_equal(d.censored, low | high)
            and not d.interval.any()
            and not d.reported_minimum.any()
            and not d.log_sd.any()
            and np.array_equal(d.row_ids, full.row_ids)
            and np.array_equal(d.xy, cap.xy)
            and np.array_equal(d.log_value, cap.log_value),
            "Unexpected event survey",
        )
        np.testing.assert_allclose(d.xy, xy[pos], rtol=0, atol=1e-9)
        ident = trial.runs.survey_hash(d)
        require(
            ident not in seen and ident not in {trial.runs.survey_hash(x) for x in (cap, full)},
            "Repeated or unchanged event identity",
        )
        seen.add(ident)
    require(
        trial.runs.survey_hash(jobs["control"]) == trial.runs.survey_hash(supplied[trial.CONTROL]),
        "Expected the historical point control",
    )


def check_unit(name, raw, blob, data, probes):
    r = json.loads(raw, object_pairs_hook=unique, parse_constant=finite)
    require(sha256(blob).hexdigest() == r["archive_sha256"], "Wrong array bytes")
    arrays = load_arrays(blob)
    base = dict(
        engine_sha256=ENGINE,
        transport=trial.MODE,
        latitude=trial.LATITUDE,
        survey_sha256=trial.runs.survey_hash(data),
        probe_sha256=sha256(np.asarray(probes, dtype="<f8").tobytes()).hexdigest(),
    )
    expected = dict(base, driver_sha256=DRIVER, name=name, inputs=trial.FROZEN)
    require(r["identity"] == expected, "Input, driver, model, probes or unit differs")
    require(
        set(r["tail"]) == {"draws", "max_km3", "q99_km3", "above_10000_km3", "above_1000_medians"},
        "Different tail fields",
    )
    for k in ("draws", "above_10000_km3", "above_1000_medians"):
        require(type(r["tail"][k]) is int, "Nonintegral draw count")
    require(np.shape(r["joint_volume"]["quantiles_km3"]) == (3,), "Three volume quantiles required")
    # Verify the extended identity first, then adapt it to the original replay API.
    receipts.check_receipt(dict(r, identity=base), arrays, data, trial.LATITUDE, trial.MODE, ENGINE, probes)
    require(r["mode"] == trial.MODE, "Unexpected effective transport")
    require(np.all(np.diff(arrays["log_cm"], axis=0) >= 0), "Unordered spatial quantiles")
    lower = int(data.lower_censored.sum())
    require(
        type(r["lower"]) is int and r["lower"] == lower and (lower == 0) == (name == "control"),
        "Wrong event count or role",
    )
    require(r["sites"] == 96 and not data.interval.any(), "Expected the complete one-sided survey")
    for n in ["upper", "minima", "sites", "retained"]:
        require(type(r[n]) is int and r[n] >= 0, "Wrong count type")
    require(r["retained"] > 0 and r["upper"] > 0, "Missing components or upper limits")
    for ok in [r["passed"], r["map_passed"], r["fit_checks"]["passed"], r["joint_volume"]["passed"]]:
        require(type(ok) is bool, "Invalid pass flag")
    c = r["completion"]
    require(type(c["count"]) is int and c["count"] == 8192, "Wrong number of completions")

    def margin(v):
        return type(v) in (float, int) and np.isfinite(v) and v >= -1e-11

    lo = c["min_lower_margin"]
    require(
        margin(c["min_upper_margin"]) and (margin(lo) if lower else lo is None),
        "Completion outside recorded bounds",
    )
    for step in r["joint_volume"]["refinement"]:
        require(step["maximum_source_refinement_km3"] == 0, "Unexpected proximal-source refinement")
    return r, arrays


def preparation(base, *, refit=False):
    """Check the mask and protocol without opening an event fit."""
    source = base / "inputs.npz"
    original = base / (trial.MODE + ".zip")
    require(trial.runs.digest(Path(trial.__file__)) == DRIVER, "Different instrument driver")
    jobs, probes = trial.roster(source, original)
    cases, xy, weights = trial.read(source)
    require(np.array_equal(xy, probes), "Inconsistent probes")
    mask_check(jobs, cases)
    if refit:
        trial.check_loaded(trial.CANDIDATE)
        with zipfile.ZipFile(original) as z:
            require(
                trial.runs.version_record(trial.MODE) == json.loads(z.read("engine.json")),
                "Different fitting code or runtime from the archived point experiment",
            )
    return jobs, original, cases, xy, weights


def _checked_units(location, base, fingerprint, *, partial):
    """Inspect every supplied unit. Reserve scientific scoring for a complete release."""
    jobs, original, cases, xy, weights = preparation(base)
    files = load_files(location, jobs, partial)
    digest = byte_inventory(files)
    if fingerprint is not None:
        require(digest == fingerprint, "Changed inventory, including receipt bytes")
    require(sha256(files["engine.json"]).hexdigest() == ENGINE, "Wrong engine")
    with zipfile.ZipFile(original) as z:
        require(z.read("engine.json") == files["engine.json"], "Point and event engines differ")
    units = {}
    for name, data in jobs.items():
        if partial and name + ".json" not in files:
            continue
        summary, arrays = check_unit(name, files[name + ".json"], files[name + ".npz"], data, xy)
        if name == "control":
            trial.verify_control(original, summary, arrays)
        units[name] = (summary, arrays)
    missing = [name for name in jobs if name not in units]
    return digest, units, missing, (original, cases, xy, weights)


def verified(location, base, fingerprint=None):
    """Return only a complete and consistent roster, including every numerical warning."""
    digest, units, missing, (original, cases, xy, weights) = _checked_units(
        location, base, fingerprint, partial=False
    )
    require(not missing, "Incomplete study")
    archive = receipts.replay(
        original, [(key, d) for key, _, _, _, d in cases], trial.LATITUDE, trial.MODE, xy
    )
    reference = {k: (row, z) for k, row, z in archive}
    require(len(reference) == 84 and len(units) == 13, "Incomplete trial")
    return digest, units, reference, xy, weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("location", type=Path, nargs="?", help="Complete instrument directory or ZIP")
    p.add_argument(
        "--preflight", action="store_true", help="Check the model, runtime and inputs before a refit"
    )
    p.add_argument(
        "--base", type=Path, default=trial.runs.STUDY / "synthetic", help="Public reference directory"
    )
    p.add_argument("--expected", help="Trusted SHA-256 of the ordered file inventory")
    p.add_argument("--progress", action="store_true", help="Check only complete units in an idle directory")
    args = p.parse_args()
    if args.preflight:
        if args.location is not None or args.progress or args.expected is not None:
            p.error("Use --preflight before fitting. Do not supply any results.")
        jobs, *_ = preparation(args.base, refit=True)
        print("Checked the frozen model, runtime and observation masks")
        for name, d in jobs.items():
            print(name, len(d.xy), int(d.lower_censored.sum()), trial.runs.survey_hash(d))
        return
    if args.location is None:
        p.error("Provide a directory or ZIP, or use --preflight before a fit")
    if args.progress:
        h, units, missing, _ = _checked_units(args.location, args.base, args.expected, partial=True)
        print("Inventory SHA-256", h)
        print("Consistent instrument units", len(units), "of", len(units) + len(missing))
        print("Next missing unit", missing[0] if missing else "none")
        print("Run the full verification before scoring. Check saved hashes independently.")
        return
    digest, units, ref, *_ = verified(args.location, args.base, args.expected)
    print("Inventory SHA-256", digest)
    if args.expected is None:
        print("No independent inventory supplied. Consistency checks only.")
    print(len(ref), "reference fits. One point control and twelve mixed-event surveys.")
    for name, (r, _) in units.items():
        print(name, "passed" if r["passed"] else "numerical warning")


if __name__ == "__main__":
    main()
