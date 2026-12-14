"""Buffered outer folds and common contour-screen inputs with recorded row membership."""

import csv
import numpy as np
from pyproj import Geod
from ...core.earth import EarthDomain
from ...core.catalog import dataset_record
from ...core.validation import InsufficientNestedSupport, automatic_buffer, spatial_folds, training_mask
from ...core.distributions import EmpiricalMarginals

# Duplicate descriptions and named sub-sections of the same field occurrence in
# the two-phase Millennium audit.
LINKED = (
    ("Lv53-23", "Lv53-27", "old-058"),
    ("miy-guan", "miy-west", "miy-E", "old-002"),
    ("sun-HSG", "costa-P78"),
    ("sun-YC", "costa-P79"),
    ("machida-11", "machida-12"),
)


OUTER_ONLY = "wrapped-outer-only-v1"
DESIGNS = ("geographic", "quadrants", "distal")


def _inputs(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = dict(enumerate(csv.DictReader(stream), 2))
    linked = []
    ids = {r.get("EvidenceID"): i for i, r in rows.items() if r.get("EvidenceID")}
    for group in LINKED:
        if all(k in ids for k in group):
            linked.append([ids[k] for k in group])
    return rows, linked


def _blocks(data, meta, rows, linked, design, buffer):
    if design == "distal":
        lon, lat = meta["vent_lonlat"]
        xy = np.array([[float(rows[i]["Lon"]), float(rows[i]["Lat"])] for i in data.row_ids])
        radius = Geod(ellps="WGS84").inv(np.full(len(xy), lon), np.full(len(xy), lat), *xy.T)[2]
        tr, te = training_mask(data, radius >= np.quantile(radius, 0.75), True, buffer)
        blocks = [(0, data.subset(tr), data.subset(te))]
    else:
        blocks = list(spatial_blocks(data, meta["vent_lonlat"][1], design, buffer))
        if design == "geographic" and linked:
            initial = spatial_folds(data.xy, 4)
            labels = initial.copy()
            for group in linked:
                mask = np.isin(data.row_ids, group)
                choices = np.unique(initial[mask])
                if len(choices) > 1:
                    centre = data.xy[mask].mean(0)
                    neighbours = [data.xy[(initial == k) & ~mask] for k in choices]
                    distances = [
                        np.linalg.norm(points.mean(0) - centre) if len(points) else np.inf
                        for points in neighbours
                    ]
                    labels[mask] = choices[np.argmin(distances)]
            blocks = []
            for k in range(4):
                if np.any(labels == k):
                    tr, te = training_mask(data, labels, k, buffer)
                    blocks.append((k, data.subset(tr), data.subset(te)))
                else:
                    blocks.append((k, None, data.subset(labels == k)))
    for k, train, test in blocks:
        if train is not None:
            for group in linked:
                if np.isin(test.row_ids, group).any():
                    train = train.subset(~np.isin(train.row_ids, group))
            # At zero buffer, moving a linked group can separate identical
            # locations. They must still never be present on both sides.
            if linked and not buffer:
                withheld = set(map(tuple, test.xy))
                keep = np.array([tuple(x) not in withheld for x in train.xy], dtype=bool)
                train = train.subset(keep)
        yield k, train, test


def _support(train, test, linked):
    """Count support after exclusions, without looking at observation magnitudes."""
    if train is None or not len(test.xy):
        return dict(status="empty-test")
    measure = ~train.censored & ~train.reported_minimum
    two_sided = measure | train.interval
    # Multiple descriptions of one occurrence cannot supply independent support.
    # Exclude the cluster from *counts* when its representative would be ambiguous.
    # The likelihood and test exclusions still use the declared rows.
    ambiguous = np.zeros(len(train.xy), bool)
    for group in linked:
        mask = np.isin(train.row_ids, group)
        if mask.sum() > 1:
            ambiguous |= mask
    measure &= ~ambiguous
    two_sided &= ~ambiguous
    points = np.unique(train.xy[measure], axis=0)
    support = len(np.unique(train.xy[two_sided], axis=0))
    rank = int(np.linalg.matrix_rank(points - points.mean(axis=0))) if len(points) else 0
    if len(points) < 4 or rank < 2 or support < 6:
        status = "insufficient-training"
    elif measure.sum() >= 6:
        status = "measured"
    else:
        status = "interval-assisted"
    return dict(
        status=status,
        measured=int(measure.sum()),
        distinct_measured=len(points),
        rank=rank,
        distinct_two_sided=support,
        linked_not_counted=train.row_ids[ambiguous].tolist(),
    )


def _receipt(data, blocks, linked):
    result = {}
    for design, tests in blocks.items():
        for k, train, test in tests:
            detail = _support(train, test, linked)
            selected = [] if train is None else train.row_ids.tolist()
            withheld = test.row_ids.tolist()
            excluded = set(data.row_ids.tolist()) - set(selected) - set(withheld)
            if train is not None:
                detail["excluded"] = sorted(excluded)
            duplicates = [
                key
                for key, record in result.items()
                if withheld and record["test"] == withheld and record["train"] == selected
            ]
            result[f"{design}-{k}"] = dict(train=selected, test=withheld, **detail, repeats=duplicates)
    return result


def _sparse_plan(data, meta, rows, linked, failure):
    """Four actual complements, fixed before fitting. No inner tuning is permitted."""
    choices = []
    attempts = []
    for attempt in failure.attempts:
        buffer = attempt["buffer_km"]
        geographic = list(_blocks(data, meta, rows, linked, "geographic", buffer))
        counts = [_support(train, test, linked) for _, train, test in geographic]
        statuses = [detail["status"] for detail in counts]
        if all(s == "measured" for s in statuses):
            level = "measured"
        elif all(s in ("measured", "interval-assisted") for s in statuses):
            level = "interval-assisted"
        else:
            level = "unsupported"
        attempts.append(dict(buffer_km=buffer, fraction=attempt["fraction"], level=level, folds=counts))
        if level != "unsupported":
            choices.append((level, buffer, geographic))
    if not choices:
        raise ValueError("Insufficient independent support for four wrapped outer folds") from failure
    # First prefer six measurements at every fold, even at a smaller buffer.
    level, buffer, geographic = min(choices, key=lambda c: (c[0] != "measured", -c[1]))
    blocks = {"geographic": geographic}
    for design in DESIGNS[1:]:
        blocks[design] = list(_blocks(data, meta, rows, linked, design, buffer))
    masks = _receipt(data, blocks, linked)
    return buffer, dict(
        design=OUTER_ONLY,
        level=level,
        proposed_km=failure.proposed_km,
        buffer_km=buffer,
        nested_attempts=failure.attempts,
        outer_attempts=attempts,
        masks=masks,
    )


def buffer_plan(data, meta, path):
    """Return the historical buffer unless the registered survey needs an outer-only trial."""
    try:
        return automatic_buffer(data)
    except InsufficientNestedSupport as failure:
        if (dataset_record(path) or {}).get("validation_design") != OUTER_ONLY:
            raise
        return _sparse_plan(data, meta, *_inputs(path), failure)


def partitions(data, meta, path, design="geographic"):
    if design not in DESIGNS:
        raise ValueError(f"Unknown holdout design {design}")
    buffer, plan = buffer_plan(data, meta, path)
    for k, train, test in _blocks(data, meta, *_inputs(path), design, buffer):
        if plan.get("design") == OUTER_ONLY:
            status = plan["masks"][f"{design}-{k}"]["status"]
            if status not in ("measured", "interval-assisted"):
                train = None
        yield k, train, test


def spatial_blocks(data, latitude, design, buffer):
    if design == "geographic":
        labels = spatial_folds(data.xy, 4)
    elif design == "quadrants":
        axis = EarthDomain.wgs84(latitude).axis_scale
        east, north = (data.xy * [1 / axis, axis]).T
        bearings = np.arctan2(east, north) % (2 * np.pi)
        labels = np.floor(bearings / (np.pi / 2)).astype(int).clip(0, 3)
    else:
        raise ValueError(f"Unknown holdout design {design}")
    for fold in range(4):
        test = labels == fold
        if test.any():
            train, test = training_mask(data, labels, fold, buffer)
            yield fold, data.subset(train), data.subset(test)
        else:
            yield fold, None, data.subset(test)


class ContourView:
    """Fixed coherent quadrature for the shared full/deletion support screen."""

    def __init__(self, deposit):
        self.deposit = deposit
        self.bank = deposit.regional.coherent(128, 49037)
        self.median_grid_batch = 384

    def distribution(self, xy, observation=False, log_sd=None, calibrated=False):
        if observation:
            raise ValueError("Contour support requires the latent field")
        z = self.bank(xy).reshape(-1, len(xy))
        inner = self.deposit.local(xy)
        if inner.any():
            # Replace the sample median with the source-conditioned quantile at
            # those sites. The support screen and regional integral use its median.
            q = self.deposit.quantiles(xy[inner], (0.5,))[0]
            z[:, inner] += q - np.median(z[:, inner], axis=0)
        return EmpiricalMarginals(z)
