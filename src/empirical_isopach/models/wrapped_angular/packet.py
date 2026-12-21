"""Portable, versioned posterior for replaying any geographic query or whole field."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import numpy as np
from ...core.earth import EarthDomain
from ...core.numerics import REFERENCE
from .geometry import (
    ALL_BEARING, TWO_REACH, DEFAULT_CONTINUATION, LOCAL_DIRECTION, LOCAL_MODES, NORMALIZED_TRANSPORT,
    TAPERED_ADVECTION, DISPERSED, LOCALIZED, NARROW, Continuation,
)
from .field import Coefficients, RegionalField, Deposit, CoherentFields

FAMILY = "wrapped-angular-covariance"
PROTOCOL = "wrapped-angular-cumulative-thinning-v1"


PROTOCOL_V2 = "wrapped-angular-source-and-transport-v2"


PROTOCOL_V3 = "wrapped-angular-dilution-v3"


PROTOCOL_V4 = "wrapped-angular-two-reach-v4"
PROTOCOL_V6 = "wrapped-angular-local-direction-v6"
PROTOCOL_V7 = "wrapped-angular-normalized-transport-v7"
PROTOCOL_V8 = "wrapped-angular-tapered-advection-v8"
PROTOCOL_V9 = "wrapped-angular-dispersed-transport-v9"
PROTOCOL_V10 = "wrapped-angular-localized-transport-v10"
PROTOCOL_V11 = "wrapped-angular-narrow-transport-v11"
LOCAL_PROTOCOLS = (PROTOCOL_V6, PROTOCOL_V7, PROTOCOL_V8, PROTOCOL_V9, PROTOCOL_V10, PROTOCOL_V11)


def effective_mode(xy, latitude, continuation=DEFAULT_CONTINUATION):
    """Resolve the mode of an all-site fit from its own training survey.

    A local slope is inactive without two-direction support. In that case
    the default fit writes the equivalent polar representation. The
    experimental transport means remain distinct even without local support.
    """
    if continuation != LOCAL_DIRECTION:
        return continuation
    axis = EarthDomain.wgs84(latitude).axis_scale
    return Continuation.from_training(continuation, xy, axis).mode


def protocol(mode):
    if mode == NARROW:
        return PROTOCOL_V11
    if mode == LOCALIZED:
        return PROTOCOL_V10
    if mode == DISPERSED:
        return PROTOCOL_V9
    if mode == NORMALIZED_TRANSPORT:
        return PROTOCOL_V7
    if mode == TAPERED_ADVECTION:
        return PROTOCOL_V8
    if mode == LOCAL_DIRECTION:
        return PROTOCOL_V6
    if mode == TWO_REACH:
        return PROTOCOL_V4
    if mode in ALL_BEARING:
        return PROTOCOL_V3
    return PROTOCOL if mode == "original" else PROTOCOL_V2


def write(path, deposit, meta):
    reg = deposit.regional
    if reg.continuation.reach is not None:
        raise ValueError("Experimental angular reach cannot be saved as a released wrapped fit")
    if reg.continuation.flank is not None:
        raise ValueError("Experimental sparse flanks cannot be saved as a released wrapped fit")
    arrays = dict(
        protocol=protocol(reg.continuation.mode),
        continuation=reg.continuation.mode,
        inner_radius_km=reg.continuation.inner_radius_km,
        upwind_variance=np.asarray(reg.continuation.upwind_variance),
        input_sha256=meta["input_sha256"],
        vent_lonlat=meta["vent_lonlat"],
        covariance=reg.covariance,
        weights=reg.weights,
        axis=reg.axis,
        designs=np.array([g.design for g in reg.groups]),
        source=json.dumps(deposit.source),
        prior_only=deposit.prior_only,
    )
    if reg.continuation.mode in LOCAL_MODES:
        arrays["directional_support"] = reg.continuation.support
    if deposit.numerical_backend != REFERENCE:
        arrays["numerical_backend"] = deposit.numerical_backend
    # Source parameters were updated conditional on these exact regional realizations.
    # Retain their coefficients across changes in eigenvector signs or BLAS implementations.
    bank = deposit.bank
    arrays["bank_count"] = bank.count
    arrays["bank_designs"] = np.array([g[2] for g in bank.groups])
    for i, (pop, index, _, shape, beta) in enumerate(bank.groups):
        arrays.update(
            {f"bank_pop_{i}": pop, f"bank_index_{i}": index, f"bank_shape_{i}": shape, f"bank_beta_{i}": beta}
        )
    if deposit.params is not None:
        arrays.update(source_params=deposit.params, regional_centre=deposit.centres)
    for i, g in enumerate(reg.groups):
        for key in ("index", "shape", "beta", "covariance"):
            arrays[f"{key}_{i}"] = getattr(g, key)
    with NamedTemporaryFile(dir=Path(path).parent, delete=False) as tmp:
        try:
            np.savez_compressed(tmp, **arrays)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
    os.replace(tmp.name, path)


def read(path, meta):
    with np.load(path, allow_pickle=False) as f:
        version = str(f["protocol"])
        if version in (PROTOCOL_V2, PROTOCOL_V3, PROTOCOL_V4, *LOCAL_PROTOCOLS):
            continuation = Continuation(
                str(f["continuation"]), float(f["inner_radius_km"]), tuple(f.get("upwind_variance", ())),
                float(f["directional_support"]) if version in LOCAL_PROTOCOLS else 0.0,
            )
        else:
            continuation = Continuation()
        if (
            version != protocol(continuation.mode)
            or str(f["input_sha256"]) != meta["input_sha256"]
            or not np.array_equal(f["vent_lonlat"], meta["vent_lonlat"])
        ):
            raise ValueError("Posterior protocol, fitting edition or vent differs")
        groups = [
            Coefficients(tuple(row), *(f[f"{name}_{i}"] for name in ("index", "shape", "beta", "covariance")))
            for i, row in enumerate(f["designs"])
        ]
        reg = RegionalField(float(f["axis"]), f["weights"], groups, str(f["covariance"]), continuation)
        draws = [
            (
                int(f[f"bank_pop_{i}"]),
                f[f"bank_index_{i}"],
                tuple(row),
                f[f"bank_shape_{i}"],
                f[f"bank_beta_{i}"],
            )
            for i, row in enumerate(f["bank_designs"])
        ]
        return Deposit(
            reg,
            json.loads(str(f["source"])),
            CoherentFields(reg.axis, reg.covariance, int(f["bank_count"]), draws, continuation),
            f.get("source_params"),
            f.get("regional_centre"),
            bool(f["prior_only"]),
            numerics=str(f.get("numerical_backend", REFERENCE)),
        )


class MapView:
    statistic = "Pointwise median primary fallout thickness"

    def __init__(self, deposit, latitude):
        self.deposit = deposit
        self.domain = EarthDomain.wgs84(latitude)

    def values(self, xy, probabilities):
        xy = np.asarray(xy)
        mask = np.isfinite(xy).all(axis=1) & (self.domain.rho(xy) <= self.domain.rho_max)
        arr = np.full((len(probabilities), len(xy)), np.nan)
        if mask.any():
            arr[:, mask] = self.deposit.quantiles(xy[mask], probabilities, prior_power=12) / np.log(10.0)
        return arr

    def central(self, xy):
        return self.values(xy, (0.5,))[0]
