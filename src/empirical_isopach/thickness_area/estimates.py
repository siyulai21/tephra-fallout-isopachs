"""Whole-Earth fallout volume from a verified deposit and its evidence-supported isopachs."""

import json
from hashlib import sha256
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import numpy as np
import pandas as pd

from ..core.audit import audited_data
from ..core.fitting import model_input
from ..models.wrapped_angular.report import OBSERVATION_MODEL, digest, publication_lock, verified_release
from ..visualization.deposit_field import read_grid
from .classical_thinning import choose_count, exponential_segments, ordered_ranks, outward_weibull, Power
from ..models import STEERED
from .terminal import SEGMENTED, single_field_band, segmented_estimate
from .contours import SCREENS, rank_table, select_ranks, superlevels

PROTOCOL = "wrapped-all-site-thickness-area-v2"
FAMILIES = ("multi-segment exponential", "power law", "Weibull")
DIRECT = "whole-Earth integration"
ESTIMATE_FILES = ("contour-selection.csv", "volume-methods.csv", "thickness-area.png", "profiles.csv")


def algorithm_sha256():
    root = Path(__file__).parent
    files = (
        "area_laws.py",
        "classical_thinning.py",
        "contours.py",
        "estimates.py",
        "plots.py",
        "terminal.py",
    )
    return sha256(b"".join(name.encode() + (root / name).read_bytes() for name in files)).hexdigest()


def fit_band(band, stop):
    """Calibrate each curve on the same ranks and continue from the same outer anchor."""
    x, logt = ordered_ranks(band.sqrt_area_km, band.thickness_cm)
    t = np.exp(logt)
    inner, outer = band.iloc[-1], band.iloc[0]
    count, scores = choose_count(x, t)
    segments = exponential_segments(x, logt)
    exponent, intercept = np.polyfit(np.log(x / np.exp(np.log(x).mean())), logt, 1)
    curves = {
        FAMILIES[0]: segments[count],
        FAMILIES[1]: Power(np.exp(np.log(x).mean()), intercept, max(0.0, -exponent)),
        FAMILIES[2]: outward_weibull(x, t),
    }
    rows = []
    for family, law in curves.items():
        tail = law.integral(x[-1], stop, t[-1])
        infinite = law.integral(x[-1], np.inf, t[-1])
        fitted = law.predict_log(x)
        inner_tail = law.integral(x[0], stop, t[0])
        rows.append(
            dict(
                method=family,
                volume_km3=outer.enclosed_km3 + tail,
                mapped_core_km3=outer.enclosed_km3,
                distal_km3=tail,
                whole_profile_km3=inner.enclosed_km3 + inner_tail,
                infinite_plane_tail_km3=infinite if np.isfinite(infinite) else None,
                infinite_plane_tail_diverges=not np.isfinite(infinite),
                distal_shape_status=(
                    "flat distal segment"
                    if family == FAMILIES[0] and law.rates[-1] == 0
                    else "unidentified Weibull scale"
                    if family == FAMILIES[2] and law.rate == 0
                    else "decreasing"
                ),
                rank_fit_rmse_log_cm=np.sqrt(np.mean((fitted - logt) ** 2)),
                inner_cm=t[0],
                outer_cm=t[-1],
                outer_sqrt_area_km=x[-1],
                ranks=len(x),
                segments=count if family == FAMILIES[0] else None,
            )
        )
    details = dict(
        segment_forecast_mae_log_cm={str(k): v for k, v in scores.items()},
        identifiable_counts=list(segments),
        parameters={key: asdict(law) for key, law in curves.items()},
    )
    return rows, curves, details


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def calculate(path, fit, output):
    """Verify all native inputs and publish the derived files together, with a receipt written last."""
    fit, output = Path(fit), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data, meta = audited_data(model_input(path, output))
    with ExitStack() as stack:
        stack.enter_context(publication_lock(fit))
        if output.resolve() != fit.resolve():
            stack.enter_context(publication_lock(output))
        manifest = json.loads((fit / "artifacts.json").read_text())
        identity = manifest["identity"]
        if identity["input_sha256"] != meta["input_sha256"] or not verified_release(fit, identity):
            raise ValueError("Observation edition or native deposit artifacts differ from their receipt")
        return publish_estimates(fit, output, data, meta)


def verified_estimates(fit, output, *, archived=False):
    """Check current results or replay the frozen Wrapped volume edition."""
    # Original five source files at c494a31a, before the SPS terminal method.
    expected = ("de16da821895ed13d8bab6101c923b234ba9cf15b9f9508b10ad0e0e5a804c6a"
                if archived else algorithm_sha256())
    try:
        receipt = json.loads((output / "volume-methods.json").read_text())
        hashes = receipt["artifacts_sha256"]
        return (
            receipt["protocol"] == PROTOCOL
            and receipt["algorithm_sha256"] == expected
            and receipt["native_manifest_sha256"] == digest(fit / "artifacts.json")
            and set(hashes) == set(ESTIMATE_FILES)
            and all(digest(output / name) == hashes[name] for name in ESTIMATE_FILES)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def publish_estimates(fit, output, data, meta):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        rows = write_estimates(fit, stage, data, meta)
        replace_estimates(stage, output)
    return rows


def replace_estimates(stage, output):
    """Install the new receipt last and remove a verified obsolete generated table."""
    receipt = output / "volume-methods.json"
    obsolete = output / "source-stations.csv"
    if receipt.is_file() and obsolete.is_file():
        try:
            old_hash = json.loads(receipt.read_text())["artifacts_sha256"].get(obsolete.name)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            old_hash = None
        if old_hash is not None and old_hash == digest(obsolete):
            obsolete.unlink()
    for name in (*ESTIMATE_FILES, receipt.name):
        os.replace(stage / name, output / name)


def write_estimates(fit, stage, data, meta):
    from .plots import plate

    manifest = json.loads((fit / "artifacts.json").read_text())
    if manifest["identity"].get("observation_model") != OBSERVATION_MODEL:
        raise ValueError("Volume estimates require a current all-site wrapped fit")
    native = json.loads((fit / "deposit.json").read_text())
    field = read_grid(fit / "median-grid.npz")
    ranks, direct, _ = rank_table(field, data)
    np.testing.assert_allclose(direct, native["median_map_volume_km3"], rtol=1.0e-9)
    stop = np.sqrt(np.pi) * field.radii[-1]
    shared = dict(input_sha256=meta["input_sha256"])
    direct_row = dict(method=DIRECT, volume_km3=direct, **shared)
    rows, details, curves = [direct_row], {}, {}
    bands = {s: select_ranks(ranks, coverage) for s, coverage in SCREENS.items()}
    principal = next((s for s in ("survey-majority", "site-brackets-only") if bands[s].size), None)
    steered = manifest["identity"].get("model") == STEERED
    terminal = None
    if steered:
        principal, ix = single_field_band(ranks)
        terminal = segmented_estimate(ranks, stop)
        if (bool(terminal) != bool(native["terminal"]) or (terminal and (
                terminal.keys() != native["terminal"].keys() or any(
                terminal[k] != v if isinstance(v, str) else not np.isclose(terminal[k], v, rtol=1e-9, atol=0)
                for k, v in native["terminal"].items())))):
            raise ValueError("Inconsistent terminal estimate for the published map")
        if terminal:
            bands[principal] = ix
            rows.append(dict(**terminal, principal=True, **shared))
    for screen, indices in bands.items():
        ranks[screen] = False
        ranks.loc[indices, screen] = True
        if len(indices):
            values, laws, detail = fit_band(ranks.iloc[indices], stop)
            curves[screen], details[screen] = laws, detail
            rows.extend(dict(**q, screen=screen, principal=screen == principal, **shared) for q in values)
    direct_row.update(principal=True, screen="entire Earth", distal_km3=None)
    if principal is None:
        rows.extend(
            dict(method=family, screen="insufficient evidence", principal=True, volume_km3=None, **shared)
            for family in FAMILIES
        )
    frame = pd.DataFrame(rows)
    if steered:
        # Separate the single headline volume from matched sensitivities.
        frame["selected_band"] = frame["principal"]
        frame["principal"] = frame["method"] == SEGMENTED
    frame.to_csv(stage / "volume-methods.csv", index=False)
    ranks.to_csv(stage / "contour-selection.csv", index=False)
    # Sample the complete direct profile separately from the observation-defined fit candidates.
    # The most distal map can be many orders of magnitude thinner than the displayed panel.
    highest, lowest = field.log10_cm.max(), field.log10_cm.min()
    display_floor = max(lowest, -12.0)
    log_levels = np.unique(
        np.r_[
            lowest - 1.0e-8,
            np.linspace(display_floor, highest, 121),
            np.log10(ranks.thickness_cm),
            highest - 1.0e-6,
        ]
    )
    levels = np.power(10.0, np.maximum(log_levels, -300.0))
    direct_area = superlevels(field, levels)[0]
    profile = pd.DataFrame(dict(thickness_cm=levels, direct_area_km2=direct_area))
    profile.to_csv(stage / "profiles.csv", index=False)
    totals = frame[frame.selected_band if steered else frame.principal].set_index("method").volume_km3
    plate(
        native["eruption"],
        ranks,
        principal,
        curves.get(principal, {}),
        stop,
        profile,
        totals,
        stage / "thickness-area.png",
        presentation=native.get("presentation"), terminal=terminal,
    )
    receipt = dict(
        protocol=PROTOCOL,
        algorithm_sha256=algorithm_sha256(),
        input_sha256=meta["input_sha256"],
        native_manifest_sha256=digest(fit / "artifacts.json"),
        native_median_grid_sha256=digest(fit / "median-grid.npz"),
        observation_model=OBSERVATION_MODEL,
        training_rows=data.row_ids,
        whole_earth_area_km2=stop**2,
        direct_km3=direct,
        principal_screen=principal,
        **({"terminal": terminal} if steered else {}),
        fits=details,
        artifacts_sha256={p.name: digest(p) for p in sorted(stage.iterdir())},
    )
    (stage / "volume-methods.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False, default=plain) + "\n"
    )
    return frame
