"""Fit, validate and publish a wrapped angular covariance reconstruction."""

from contextlib import contextmanager
from tempfile import TemporaryDirectory
import os
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile
import numpy as np
import pandas as pd
from ...core.audit import audited_data
from ...core.fitting import model_input
from ...core.geometry import survey_bounds
from ...core.numerics import BACKENDS, REFERENCE, current_backend, using_numerics
from ...contour_support import audit_contours
from ...visualization.deposit import render_deposit
from ...core.archive import load_inventory, positions
from .fitting import fit
from .integrate import integrate, joint_volumes, log_volume_mean_bound
from .geometry import DEFAULT_CONTINUATION, DISPERSED_MODES
from .packet import FAMILY, effective_mode, protocol, write
from .validation import OUTER_ONLY, ContourView, buffer_plan, partitions

OBSERVATION_MODEL = "all-site"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def validation_digest(plan):
    return sha256(json.dumps(plan, allow_nan=False, sort_keys=True).encode()).hexdigest()


def engine_sha256():
    root = Path(__file__).parent
    empirical = root.parents[1]
    paths = [
        *root.glob("*.py"),
        *sorted((empirical / "core").glob("*.py")),
        empirical / "contour_support.py",
        *sorted((empirical / "visualization").glob("*.py")),
        empirical / "assets/wrapped-source-areas.json",
        *sorted((empirical / "assets/relief").glob("*.json")),
        *sorted((empirical / "thickness_area").glob("*.py")),
    ]
    digest = sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(empirical.parent).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@contextmanager
def publication_lock(folder):
    # Serialize writers for the same destination. A terminated process releases the OS lock.
    with (folder / ".wrapped-publication.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def numerical_checks(diag):
    receipts = diag["corrections"]
    ess = min(i["relative_ess"] for i in receipts)
    spread = np.ptp([i["log_evidence_correction"] for i in receipts])
    return dict(
        screen_retained=diag["screen_mass_retained"],
        max_ep_residual=diag["max_ep_residual"],
        min_relative_ess=ess,
        log_evidence_scramble_range=float(spread),
        passed=bool(
            diag["screen_mass_retained"] >= 0.99998
            and diag["max_ep_residual"] < 3.0e-6
            and ess >= 0.1
            and spread < 0.1
        ),
    )


def archive_predictions(path, archives, data, meta, deposit, posterior):
    inventory, origin = load_inventory(path, archives)
    sites = inventory["sites"]
    result = dict(inventory_sha256=digest(origin) if origin else None, sites=[], scenarios={})
    if not sites:
        return result
    xy = positions(sites, meta["vent_lonlat"])
    latent = np.exp(deposit.quantiles(xy, (0.025, 0.5, 0.975))).T
    for station, pt, q in zip(sites, xy, latent, strict=True):
        result["sites"].append(
            dict(
                id=station["id"],
                site=station["name"],
                reading=station["reading"],
                latent_cm=q.tolist(),
                coincident_row_ids=data.row_ids[np.linalg.norm(data.xy - pt, axis=1) < 1.0e-6].tolist(),
            )
        )
    for scenario in inventory["scenarios"]:
        limits = scenario["effective_limit_cm"]
        pts = xy[[next(i for i, s in enumerate(sites) if s["id"] == code) for code in limits]]
        if len(pts):
            log_limit = np.log(list(limits.values()))
            probability = posterior.distribution(pts, True).cdf(log_limit)
        else:
            probability = np.array([])
        result["scenarios"][scenario["id"]] = dict(
            assumption=scenario["assumption"],
            effective_limit_cm=limits,
            probability_below=probability.tolist(),
        )
    return result


def sensitivity(data, meta, continuation=DEFAULT_CONTINUATION):
    """Change only the angular spectrum while retaining the same marginal variance and derivative."""
    _, _, predict, diag = fit(data, meta["vent_lonlat"][1], covariance="three-harmonic", continuation=continuation)
    return dict(
        covariance="three-harmonic",
        check=numerical_checks(diag),
        rows=predict["row_id"].tolist(),
        primary_median_cm=predict["primary_median_cm"].tolist(),
        bed_log_score=predict["log_score"].tolist(),
    )


def summarise_folds(events, folds):
    summaries = {}
    for design, part in events.groupby("design", sort=False):
        groups = []
        for k, rows in part.groupby("fold"):
            point = rows.loc[rows.kind.eq("point"), "cdf"]
            checks = numerical_checks(folds[f"{design}-{k}"]["fit"])
            groups.append(
                dict(
                    fold=int(k),
                    sites=len(rows),
                    negative_log_score=float(-rows.log_score.mean()),
                    coverage50_exact=float(point.between(0.25, 0.75).mean()) if len(point) else None,
                    coverage95_exact=float(point.between(0.025, 0.975).mean()) if len(point) else None,
                    checks=checks,
                )
            )

        def mean(key):
            values = [g[key] for g in groups if g[key] is not None]
            return float(np.mean(values)) if values else None

        summaries[design] = dict(
            folds=groups,
            negative_log_score=mean("negative_log_score"),
            coverage50_exact=mean("coverage50_exact"),
            coverage95_exact=mean("coverage95_exact"),
            all_folds_passed=all(g["checks"]["passed"] for g in groups),
        )
    return summaries


def assemble(
    folder,
    data,
    meta,
    name,
    diagnostics,
    folds,
    volume,
    prior,
    archive,
    validation_plan,
):
    write_json(folder / "archive-probes.json", archive)
    write_json(folder / "partitions.json", folds)
    write_json(folder / "earth-integrals.json", volume)
    events = pd.read_csv(folder / "heldout.csv.gz")
    checks = numerical_checks(diagnostics)
    joint = volume["joint_volume"]
    report = dict(
        protocol=protocol(diagnostics.get("continuation", "original")),
        family=FAMILY,
        engine_sha256=engine_sha256(),
        dataset=name,
        input_sha256=meta["input_sha256"],
        vent_lonlat=meta["vent_lonlat"],
        observation_model=OBSERVATION_MODEL,
        observations=dict(
            sites=len(data.xy),
            measured=int((~data.censored & ~data.reported_minimum).sum()),
            at_reported_minimum=int(data.reported_minimum.sum()),
            upper=int((data.censored & ~data.interval).sum()),
            interval=int(data.interval.sum()),
        ),
        fit=diagnostics,
        regional_numerics=checks,
        prior_sensitivity=prior,
        validation=summarise_folds(events, folds),
        independent_draw_integration="Positive annular quadrature over physical Earth",
        conditional_interval95_km3=[joint["quantiles_km3"][0], joint["quantiles_km3"][-1]],
        joint_volume_refinement=joint["refinement"],
        draw_checks_passed=bool(checks["passed"] and volume["passed"] and joint["passed"]),
        artifacts_sha256={n: digest(folder / n) for n in FIT_FILES},
    )
    report["numerical_backend"] = current_backend().name
    if validation_plan.get("design") == OUTER_ONLY:
        report["validation_support"] = validation_plan
    write_json(folder / "report.json", report)
    receipt = render_deposit(folder, data, meta, name)
    return report, receipt


def wrapped_dataset(path, output, name=None, resume=False, archives=None,
                   continuation=DEFAULT_CONTINUATION, numerics=REFERENCE):
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    with using_numerics(numerics), publication_lock(folder):
        return _run_locked(path, folder, name, resume, archives, continuation)


def _run_locked(path, folder, name, resume, archives, continuation):
    from ...thickness_area.estimates import publish_estimates, replace_estimates, verified_estimates, write_estimates

    path = model_input(path, folder)
    data, meta = audited_data(path)
    continuation = effective_mode(data.xy, meta["vent_lonlat"][1], continuation)
    _, inventory_path = load_inventory(path, archives)
    from ...core.catalog import dataset_record

    record = dataset_record(path)
    name = name or (record["name"] if record else Path(path).stem)
    identity = dict(
        protocol=protocol(continuation),
        engine_sha256=engine_sha256(),
        numerical_backend=current_backend().name,
        input_sha256=meta["input_sha256"],
        name=name,
        observation_model=OBSERVATION_MODEL,
        inventory_sha256=digest(inventory_path) if inventory_path else None,
    )
    if continuation != "original":
        identity["continuation"] = continuation
    _, validation_plan = buffer_plan(data, meta, path)
    if validation_plan.get("design") == OUTER_ONLY:
        identity.update(validation_design=OUTER_ONLY, validation_sha256=validation_digest(validation_plan))
    if resume and verified_release(folder, identity):
        volumes = folder / "volume-methods"
        if not verified_estimates(folder, volumes):
            publish_estimates(folder, volumes, data, meta)
        return json.loads((folder / "report.json").read_text())
    with TemporaryDirectory(dir=folder, prefix=".wrapped-fit-") as tmp:
        stage = Path(tmp)
        report = _calculate(path, stage, name, archives, data, meta, continuation, validation_plan)
        write_manifest(stage, identity)
        if not verified_release(stage, identity):
            raise ValueError("Fit identity or artifacts changed during calculation. The earlier release is intact.")
        volumes = stage / "volume-methods"
        volumes.mkdir()
        write_estimates(stage, volumes, data, meta)
        (folder / "volume-methods").mkdir(exist_ok=True)
        replace_estimates(volumes, folder / "volume-methods")
        for name in (*RELEASE_FILES, "artifacts.json"):
            os.replace(stage / name, folder / name)
    return report


def _calculate(path, folder, name, archives, data, meta, continuation, validation_plan):
    lat = meta["vent_lonlat"][1]
    deposit, posterior, rows, diag = fit(data, lat, continuation=continuation)
    write(folder / "posterior.npz", deposit, meta)
    pd.DataFrame(rows).to_csv(folder / "measured-sites.csv.gz", index=False)
    archive = archive_predictions(path, archives, data, meta, deposit, posterior)
    volume = integrate(deposit, data.xy, lat)
    volume["joint_volume"] = joint_volumes(deposit, data, lat)
    if continuation in DISPERSED_MODES:
        volume["joint_volume"]["regional_log_mean_bound_km3"] = log_volume_mean_bound(deposit.regional)
        volume["joint_volume"]["transport_warning"] = (
            "Experimental. Very broad fallout can exceed the upper interval. "
            "The log bound applies to the retained regional mean volume only."
        )
    views = []
    events = []
    folds = {}
    for design in ("geographic", "quadrants", "distal"):
        for k, train, test in partitions(data, meta, path, design):
            if train is None or not len(train.xy) or not len(test.xy):
                continue
            deleted, _, pred, detail = fit(train, lat, target=test, continuation=continuation)
            folds[f"{design}-{k}"] = dict(
                train=train.row_ids.tolist(), test=test.row_ids.tolist(), fit=detail
            )
            events.append(pd.DataFrame(pred).assign(design=design, fold=k))
            if design == "geographic":
                views.append(ContourView(deleted))
    if not events:
        raise ValueError("No populated buffered holdout retains training observations")
    pd.concat(events).to_csv(folder / "heldout.csv.gz", index=False)
    support, *_ = audit_contours(ContourView(deposit), data, survey_bounds(data.xy), views)
    (folder / "support.json.gz").write_bytes(
        gzip.compress((json.dumps(support, allow_nan=False) + "\n").encode(), mtime=0)
    )
    prior = sensitivity(data, meta, continuation)
    report, _ = assemble(folder, data, meta, name, diag, folds, volume, prior, archive, validation_plan)
    return report


FIT_FILES = (
    "posterior.npz",
    "measured-sites.csv.gz",
    "heldout.csv.gz",
    "support.json.gz",
    "archive-probes.json",
    "earth-integrals.json",
    "partitions.json",
)
RELEASE_FILES = FIT_FILES + (
    "report.json",
    "deposit.json",
    "deposit.png",
    "median-grid.npz",
    "thickness-area.csv",
    "README.md",
)


def verified_release(folder, identity):
    """Verify file hashes and bind resume to the solver that produced the fit.

    Only the outer receipt records the expected identity. Re-labelling that
    receipt must not allow an earlier solver to satisfy a new resume request.
    """
    try:
        saved = json.loads((folder / "artifacts.json").read_text())
        if not isinstance(saved, dict) or saved.get("identity") != identity:
            return False
        hashes = saved.get("artifacts_sha256")
        if not (
            isinstance(hashes, dict)
            and set(hashes) == set(RELEASE_FILES)
            and all(digest(folder / k) == hashes[k] for k in RELEASE_FILES)
        ):
            return False
        report = json.loads((folder / "report.json").read_text())
        archive = json.loads((folder / "archive-probes.json").read_text())
        if not all(isinstance(item, dict) for item in (identity, report, archive)):
            return False
        if "validation_support" in report or "validation_design" in identity or "validation_sha256" in identity:
            plan = report["validation_support"]
            if (not isinstance(plan, dict) or plan["design"] != OUTER_ONLY
                    or identity["validation_design"] != OUTER_ONLY
                    or identity["validation_sha256"] != validation_digest(plan)):
                return False
        fields = ("input_sha256", "observation_model", "protocol", "engine_sha256", "numerical_backend")
        continuation = identity.get("continuation", "original")
        if (any(report.get(k) != identity.get(k) for k in fields)
                or report["dataset"] != identity["name"]
                or not isinstance(report["fit"], dict)
                or report["fit"].get("continuation", "original") != continuation
                or archive["inventory_sha256"] != identity.get("inventory_sha256")
                or any(report["artifacts_sha256"][k] != hashes[k] for k in FIT_FILES)):
            return False
        expected = identity.get("numerical_backend", REFERENCE)
        with np.load(folder / "posterior.npz", allow_pickle=False) as packet:
            return (expected in BACKENDS and str(packet.get("numerical_backend", REFERENCE)) == expected
                    and str(packet["input_sha256"]) == identity["input_sha256"]
                    and str(packet.get("continuation", "original")) == continuation
                    and str(packet["protocol"]) == identity["protocol"])
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        return False


def write_manifest(folder, identity):
    hashes = {k: digest(folder / k) for k in RELEASE_FILES}
    write_json(folder / "artifacts.json", dict(identity=identity, artifacts_sha256=hashes))
