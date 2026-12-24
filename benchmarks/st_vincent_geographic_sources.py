"""Extract a compact factual record from the two director-verified St Vincent principal fits."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path

from benchmarks.st_vincent_airfall import N, case, path
from benchmarks.st_vincent_sources import AUDIT
from benchmarks.wrapped_angular import idw_control as idw

OUT = AUDIT / "geographic"
DESIGN = OUT / "DESIGN.md"
SOURCE = OUT / "source.json"
COMMIT = "cfd623523c59377d9186f759739f4a577bd8d2a8"
PLAN_HASH = "13bb73ab9edda3e2fee8302a72559aa3e17d7740570b69b87f3ef4e816e6272d"
SOURCE_HASH = "e2d941cfe624d68dc8f411ed90795b357cb1475ad9789c5df4ec23ad5bfbe57f"
ENGINE = "e2399f0abcd2bcd45245d4300982388064181bbe76b684daf71116da03cc3916"
RECORD = ("row_id", "log_score", "cdf", "primary_median_cm", "bed_median_cm")
BUNDLE = ("report.json", "partitions.json", "heldout.csv.gz", "earth-integrals.json",
          "posterior.npz", "deposit.json", "median-grid.npz")
PARAMS = "volume-methods/volume-methods.json"
METHODS = "volume-methods/volume-methods.csv"


def file_hash(filename: Path):
    digest = sha256()
    with filename.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_check(folder, raw, report):
    """Verify source identity before reducing. Avoid pinning illustration and README bytes."""
    manifest = folder / "artifacts.json"
    payload = json.loads(manifest.read_bytes())
    fingerprint = payload["identity"]
    for key in ("protocol", "engine_sha256", "numerical_backend", "input_sha256", "observation_model"):
        if report[key] != fingerprint[key]:
            raise ValueError(f"Artifactual identity mismatch at {key}")
    if (report["engine_sha256"] != ENGINE or report["numerical_backend"] != "accelerated" or
            report["observation_model"] != "all-site" or
            fingerprint["continuation"] != report["fit"]["continuation"]):
        raise ValueError("Unexpected principal engine or model")
    hashes = {}
    for name in BUNDLE:
        hashes[name] = file_hash(folder / name)
        if (payload["artifacts_sha256"][name] != hashes[name] or
                name in raw and idw.digest(raw[name]) != hashes[name] or
                name in report["artifacts_sha256"] and report["artifacts_sha256"][name] != hashes[name]):
            raise ValueError(f"Invalid principal digest {name}")
    volume = json.loads((folder / PARAMS).read_bytes())
    hashes[METHODS] = file_hash(folder / METHODS)
    if (volume["native_manifest_sha256"] != file_hash(manifest) or
            volume["native_median_grid_sha256"] != hashes["median-grid.npz"] or
            volume["input_sha256"] != report["input_sha256"] or
            volume["artifacts_sha256"]["volume-methods.csv"] != hashes[METHODS]):
        raise ValueError("Unverified contour and volume-methods source")
    return hashes, volume


def volume_evidence(folder, report, volume):
    grid = json.loads((folder / "deposit.json").read_bytes())
    integral = json.loads((folder / "earth-integrals.json").read_bytes())
    values = list(csv.DictReader(io.StringIO((folder / METHODS).read_text(encoding="utf-8"))))
    if (grid["median_map_volume_km3"] != volume["direct_km3"] or
            any(v["input_sha256"] != report["input_sha256"] for v in values) or
            volume["training_rows"] != report["fit"]["training_rows"]):
        raise ValueError("Volume methods and fit do not agree on inputs or median grid")
    powers = {screen: fit["parameters"]["power law"]["exponent"] for screen, fit in volume["fits"].items()
              if "power law" in fit["parameters"]}
    snapshots = []
    for row in values:
        name, screen = row["method"], row["screen"]
        if name == "power law" and (powers[screen] <= 2) != (row["infinite_plane_tail_diverges"] == "True"):
            raise ValueError("Infinite-plane convergence flag disagrees with exponent")
        snapshots.append(dict(method=name, screen=screen, principal=row["principal"] == "True",
                              km3=float(row["volume_km3"]), exponent=powers[screen] if name == "power law" else None,
                              diverges=row["infinite_plane_tail_diverges"] or None,
                              distal_km3=float(row["distal_km3"]) if row["distal_km3"] else None,
                              ranks=int(float(row["ranks"])) if row["ranks"] else None))
    return dict(map_quantile_probabilities=integral["probabilities"],
                pointwise_map_integrals_km3=integral["volumes_km3"],
                integral_passed=integral["passed"], relative_refinement=integral["relative_refinement"],
                draw_interval_95_km3=report["conditional_interval95_km3"],
                draw_checks_passed=report["draw_checks_passed"], grid_passed=grid["posterior_checks_passed"],
                direct_grid_km3=volume["direct_km3"], bulk_methods=snapshots)


def extract_case(folder: Path, unit):
    slug, raw = idw.release(case(unit), path(unit), folder)
    rows, skipped, report, splits, archive = idw.verify_source(slug, raw)
    if skipped or len(rows) != N[unit] or any(s.kind != "measured" for s in rows.values()):
        raise ValueError("This supplement requires the specified point-only surveys")
    outputs, volume = manifest_check(folder, raw, report)
    slots, probes = idw.score_case(slug, raw)
    if (sum(r["bad_forecasts"] for r in slots) or len(probes) != 2*len(archive) or
            any(p["invalid"] for p in probes)):
        raise ValueError("Invalid, incomplete or unmatched holdout records")
    checks = idw.numerical_status(report["fit"], report["regional_numerics"])
    inventory = []
    for row in slots:
        design, k = row["design"], row["fold"]
        key = f"{design}-{k}"
        block = splits.get(key)
        item = dict(design=design, fold=k, status=row["status"], reason=row["reason"])
        if block:
            if block["fit"].get("continuation", "original") != report["fit"]["continuation"]:
                raise ValueError("Unexpected change of continuation in this study")
            forecasts = [[int(i), *(float(archive[key, i][v]) for v in RECORD[1:])] for i in block["test"]]
            if any(not (math.isfinite(log_score) and 0 <= cdf <= 1)
                   for i, log_score, cdf, primary, bed in forecasts):
                raise ValueError("Non-finite score or invalid CDF")
            item.update(train=block["train"], forecasts=forecasts)
        inventory.append(item)
    return dict(
        slug=slug, source_sha256=outputs, input_sha256=report["input_sha256"],
        vent_lonlat=report["vent_lonlat"], protocol=report["protocol"],
        backend=report["numerical_backend"], engine_sha256=report["engine_sha256"],
        all_site_status=checks[0], all_site_reason=checks[1],
        all_site_checks=report["regional_numerics"], validation=report["validation"],
        volumes=volume_evidence(folder, report, volume),
        slots=inventory,
    )


def capture(root: Path):
    return idw.serialize(dict(
        design_commit=COMMIT, design_sha256=PLAN_HASH, idw_protocol_sha256=idw.PROTOCOL,
        forecast_columns=RECORD, cases={unit: extract_case(root / case(unit), unit) for unit in N}))


def verify(root=None):
    # Only the two IDW links moved. Check the original signed bytes after
    # reversing exactly this relocation. The numerical receipt stays pinned.
    original = DESIGN.read_bytes().replace(
        b"https://github.com/siyulai21/tephra-fallout-isopachs/blob/"
        b"5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/",
        b"../../../../comparisons/wrapped-angular-covariance/idw-control/",
    )
    if sha256(original).hexdigest() != PLAN_HASH or file_hash(idw.BASE / "PROTOCOL.md") != idw.PROTOCOL:
        raise ValueError("Changed comparison design")
    raw = SOURCE.read_bytes()
    if idw.digest(raw) != SOURCE_HASH:
        raise ValueError("Changed St Vincent holdout source")
    if root and raw != capture(root):
        raise ValueError("The principal release differs from the compact record")
    receipt = json.loads(raw)
    if (tuple(receipt["forecast_columns"]) != RECORD or receipt["design_commit"] != COMMIT or
            receipt["idw_protocol_sha256"] != idw.PROTOCOL or receipt["design_sha256"] != PLAN_HASH):
        raise ValueError("Unexpected control protocol")
    for unit, r in receipt["cases"].items():
        if (file_hash(path(unit)) != r["input_sha256"] or r["slug"] != case(unit)
                or r["engine_sha256"] != ENGINE):
            raise ValueError(f"Different survey or engine at {unit}")
    return receipt["cases"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--principal", type=Path, help="Root with two verified unit packets")
    parser.add_argument("--write", action="store_true", help="Rebuild the pinned source export")
    args = parser.parse_args()
    if args.write:
        if not args.principal:
            parser.error("--principal is required for extraction")
        raw = capture(args.principal)
        if idw.digest(raw) != SOURCE_HASH:
            raise ValueError("Source digest changed")
        SOURCE.write_bytes(raw)
    verify(None if args.write else args.principal)


if __name__ == "__main__":
    main()
