"""Median-map products for the primary single-field method and supported alternatives."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..core.archive import load_inventory
from ..core.audit import audited_data
from ..core.catalog import dataset_record
from ..core.fitting import model_input
from ..core.numerics import current_backend, using_numerics
from ..models import STEERED
from ..models.wrapped_angular.report import OBSERVATION_MODEL, engine_sha256, publication_lock
from ..thickness_area import estimates
from ..visualization.deposit import read_json, write_json
from ..visualization.deposit_field import digest
from . import MODEL, PROTOCOLS
from .maps import render
from .surface import product_surface
from .validation import folds, summarize

FILES = ("median-grid.npz", "deposit.png", "deposit.json", "thickness-area.csv", "sites.csv",
         "support.json", "archive-probes.json", "folds.csv", "partitions.json", "report.json", "README.md")


def identity(path, meta, name, archives=None, *, method=MODEL):
    _, origin = load_inventory(path, archives)
    package = Path(__file__).resolve().parent
    engine = sha256(engine_sha256().encode())
    for folder in (package, package.parent / "models"):
        for file in sorted(folder.glob("*.py")):
            engine.update(file.name.encode() + file.read_bytes())
    return dict(model=method, protocol=PROTOCOLS[method], observation_model=OBSERVATION_MODEL,
                numerical_backend=current_backend().name, engine_sha256=engine.hexdigest(), name=name,
                input_sha256=meta["input_sha256"], inventory_sha256=digest(origin) if origin else None,
                presentation=meta.get("presentation"), reported_source_sha256=meta.get("reported_source_sha256"))


def verified(folder, expected):
    """Bind the requested edition to its signed artifacts, including nested identities."""
    try:
        manifest = read_json(folder / "artifacts.json")
        if (manifest["identity"] != expected or expected["model"] not in PROTOCOLS or
                expected["protocol"] != PROTOCOLS[expected["model"]] or expected["observation_model"] != OBSERVATION_MODEL):
            return False
        hashes = manifest["artifacts_sha256"]
        if set(hashes) != set(FILES) or not all(digest(folder / k) == hashes[k] for k in FILES):
            return False
        native = read_json(folder / "deposit.json")
        report = read_json(folder / "report.json")
        archive = read_json(folder / "archive-probes.json")
        with np.load(folder / "median-grid.npz", allow_pickle=False) as grid:
            source = json.loads(str(grid["sources_json"]))
            return (str(grid["input_sha256"]) == expected["input_sha256"]
                    and source == {k: expected[k] for k in ("model", "protocol")}
                    and report["identity"] == expected
                    and all(native[k] == expected[k] for k in ("model", "protocol", "input_sha256"))
                    and archive["inventory_sha256"] == expected["inventory_sha256"]
                    and native["median_grid_sha256"] == hashes["median-grid.npz"]
                    and native["figure_sha256"] == hashes["deposit.png"]
                    and native["thickness_area_sha256"] == hashes["thickness-area.csv"])
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return False


def verified_volumes(folder, output):
    try:
        receipt = read_json(output / "volume-methods.json")
        hashes = receipt["artifacts_sha256"]
        method = read_json(folder / "artifacts.json")["identity"]["model"]
        return (receipt["protocol"] == PROTOCOLS[method] + "-thickness-area" and receipt["model"] == method
                and receipt["algorithm_sha256"] == estimates.algorithm_sha256()
                and receipt["native_manifest_sha256"] == digest(folder / "artifacts.json")
                and receipt["native_median_grid_sha256"] == digest(folder / "median-grid.npz")
                and set(hashes) == set(estimates.ESTIMATE_FILES)
                and all(digest(output / k) == hashes[k] for k in hashes))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _volumes(folder, output, data, meta):
    # Keep the original comparisons alongside the SPS segmented estimate.
    # Give the result its own protocol, even when the two maps happen to agree.
    output.mkdir(parents=True, exist_ok=True)
    method = read_json(folder / "artifacts.json")["identity"]["model"]
    protocol = PROTOCOLS[method] + "-thickness-area"
    receipt_path = output / "volume-methods.json"
    if receipt_path.exists() and read_json(receipt_path).get("protocol") != protocol:
        raise FileExistsError("Refusing to replace volume estimates from another model")
    if not receipt_path.exists() and any((output / k).exists() for k in estimates.ESTIMATE_FILES):
        raise FileExistsError("Existing volume files have no matching receipt")
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        rows = estimates.write_estimates(folder, stage, data, meta)
        path = stage / "volume-methods.json"
        receipt = read_json(path)
        receipt.update(protocol=protocol, model=method)
        write_json(path, receipt)
        estimates.replace_estimates(stage, output)
    return rows


def calculate(path, folder, output):
    folder, output = Path(folder), Path(output)
    data, meta = audited_data(model_input(path, output))
    with publication_lock(folder):
        edition = read_json(folder / "artifacts.json")["identity"]
        if (not verified(folder, edition) or edition["input_sha256"] != meta["input_sha256"]
                or edition["reported_source_sha256"] != meta.get("reported_source_sha256")):
            raise ValueError("Observation edition or deposit artifacts differ from receipt")
        if folder.resolve() == output.resolve():
            raise ValueError("Use a separate directory for volume calculations")
        output.mkdir(parents=True, exist_ok=True)
        with publication_lock(output):
            return _volumes(folder, output, data, meta)


def publish(folder, edition, data, meta, surface, validation):
    """Write into a fresh staging directory. Install the signed volume receipt last."""
    from .pages import packet_page

    field, details, station = surface
    if (any(details[k] != edition[k] for k in ("model", "protocol", "input_sha256", "numerical_backend"))
            or details["archive"]["inventory_sha256"] != edition["inventory_sha256"]):
        raise ValueError("Wrong surface or archive edition")
    frame, groups = validation
    if set(frame.model) != {edition["model"]} or set(frame.input_sha256) != {edition["input_sha256"]}:
        raise ValueError("Wrong forecast model or input edition")
    frame.to_csv(folder / "folds.csv", index=False, float_format="%.10g")
    write_json(folder / "partitions.json", groups)
    write_json(folder / "archive-probes.json", details["archive"])
    station_column = "fitted_median_cm" if edition["model"] == STEERED else "regional_median_cm"
    receipt, geometry = render(folder, data, meta, edition["name"], field, details)
    sites = pd.DataFrame({"row_id": data.row_ids, station_column: 10.**station,
                          "interpolated_median_cm": 10.**field.at_xy(*data.xy.T)})
    if "segmented_map" in receipt:
        sites["mapped_sps_cm"] = 10.**np.array(receipt["outer_contour"]["mapped_log10_cm"])
    sites.to_csv(folder / "sites.csv", index=False)
    report = dict(identity=edition, observations=len(station), training_rows=data.row_ids.tolist(),
                  fit={k: v for k, v in details.items() if k not in ("archive", "quantile_integrals")},
                  validation=summarize(frame), conditional_interval95_km3=None,
                  volume_uncertainty="Pointwise quantile integrals only. No joint spatial draws.")
    write_json(folder / "report.json", report)
    (folder / "README.md").write_text(packet_page(report, receipt, geometry), encoding="utf-8")
    write_json(folder / "artifacts.json", dict(identity=edition, artifacts_sha256={p: digest(folder/p) for p in FILES}))
    if not verified(folder, edition):
        raise ValueError("Inconsistent publication receipt")
    _volumes(folder, folder / "volume-methods", data, meta)
    if not verified_volumes(folder, folder / "volume-methods"):
        raise ValueError("Inconsistent volume receipt")
    return report


def fit_dataset(path, output, name=None, resume=False, archives=None, numerics="accelerated", method=MODEL):
    """Fit a user's CSV or registered eruption, using fresh training complements."""
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    with using_numerics(numerics), publication_lock(folder):
        path = model_input(path, folder)
        data, meta = audited_data(path)
        record = dataset_record(path)
        name = name or (record["name"] if record else Path(path).stem)
        edition = identity(path, meta, name, archives, method=method)
        volumes = folder / "volume-methods"
        if resume and verified(folder, edition):
            if not verified_volumes(folder, volumes):
                _volumes(folder, volumes, data, meta)
            return read_json(folder / "report.json")
        if any(p.name != ".wrapped-publication.lock" for p in folder.iterdir()):
            raise FileExistsError("Use a fresh output directory or --resume with a matching publication fit")
        with TemporaryDirectory(dir=folder, prefix=".trend-") as tmp:
            stage = Path(tmp)
            validation = folds(path, data, meta, record["slug"] if record else Path(path).stem, method=method)
            surface = product_surface(data, meta, path=path, archives=archives, method=method)
            report = publish(stage, edition, data, meta, surface, validation)
            for filename in (*FILES, "volume-methods", "artifacts.json"):
                os.replace(stage / filename, folder / filename)
        return report
