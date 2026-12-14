"""Whole connected-set withholding for the Pollena share comparison."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
from . import partial_exposure
from .enco_pollena_components import empty, gaussian_block, one_step


DISTANCE = 100.
SETS = ((111, 147), tuple(range(150, 162)), (228, 229, 231, 232, 233))


def connected(joins):
    """All connected components of accepted UTM coordinates at most 100 m apart."""
    sites = joins.sort_values("source_id")
    ids = sites.source_id.to_numpy(dtype=int)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate source identities")
    xy = sites[["utm33n_e_m", "utm33n_n_m"]].to_numpy(dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError("Missing position")
    links = np.sum((xy[:, None]-xy[None])**2, axis=2)
    edges = []
    labels = ids.copy()
    for i, j in zip(*np.nonzero(np.triu(links <= DISTANCE**2, k=1)), strict=True):
        if not links[i, j] > 0.:
            raise ValueError("Repeated accepted position")
        labels[labels == max(labels[i], labels[j])] = min(labels[i], labels[j])
        edges.append(dict(first=ids[i], second=ids[j], distance_m=np.sqrt(links[i, j])))
    assigned = {k: v for k, v in zip(ids, labels, strict=True)}
    grouped = joins.assign(cluster=joins.source_id.map(assigned))
    return grouped, pd.DataFrame(edges, columns=["first", "second", "distance_m"])


def membership(joins):
    """Known groups from the published audit. Stop on any identity change."""
    grouped, edges = connected(joins)
    selected = grouped[grouped.group == "complete"]
    parts = [tuple(sorted(x.source_id)) for key, x in grouped.groupby("cluster")
             if len(x) > 1 and key in set(selected.cluster)]
    if (len(joins) != 123 or len(selected) != 37 or selected.cluster.nunique() != 30
            or tuple(parts) != SETS):
        raise ValueError("Unexpected withholding groups")
    return grouped, edges


@dataclass
class Removal:
    cluster: int
    complete: np.ndarray
    held: np.ndarray
    known: np.ndarray


def removals(data, panel_sites, complete):
    """Position in the 37-row target list, and positions in the panel-specific data."""
    if (not set(data.row_ids) == set(panel_sites.fitting_row)
            or len(data.row_ids) != len(panel_sites) or data.censored.any()):
        raise ValueError("Mismatch between observation rows and accepted positions")
    mapping = {r: i for i, r in enumerate(data.row_ids)}
    places = np.arange(len(data.row_ids))
    targets = np.array([mapping[x] for x in complete.fitting_row])
    blocked = []
    for component, sites in panel_sites.groupby("cluster", sort=True):
        selected = np.flatnonzero(complete.cluster.to_numpy() == component)
        if not len(selected) or len(sites) == 1:
            continue
        held = np.array(sorted(mapping[r] for r in sites.fitting_row))
        known = np.setdiff1d(places, held, assume_unique=True)
        if (not np.isin(targets[selected], held).all()
                or not np.array_equal(np.flatnonzero(np.isin(targets, held)), selected)):
            raise ValueError("Clustered readings and shares disagree")
        blocked.append(Removal(int(component), selected, held, known))
    return targets, blocked


def perturb(targets, item, readings, means, covariance):
    """Verify that changing all withheld readings leaves the likelihood unchanged."""
    result = gaussian_block(targets, item.known, readings, means, covariance)
    changed = readings.copy()
    changed[item.held] += np.log(11.)
    changed_result = gaussian_block(targets, item.known, changed, means, covariance)
    for original, updated in zip(result, changed_result, strict=True):
        if not np.array_equal(original, updated):
            raise ArithmeticError("A clustered holdout entered the training likelihood")
    return result


def blocked_forecast(data, latitude, targets, blocked, mode):
    """Keep the same coordinate geometry while removing connected training groups."""
    axis = EarthDomain.wgs84(latitude).axis_scale
    layout = Continuation.from_training(mode, data.xy, axis, data.xy)
    if not blocked or layout.mode != mode or data.censored.any():
        raise ValueError("Missing changed trials or different geometry")
    altered = np.concatenate([x.complete for x in blocked])
    primary, direct = empty(len(altered)), empty(len(blocked))
    offsets = np.r_[0, np.cumsum([len(x.complete) for x in blocked])]
    n = 0
    for gid, group in enumerate(partial_exposure.groups_for(data, axis, layout)):
        if len(group.mean) != 882:
            raise ArithmeticError("Missing shapes in a covariance group")
        columns = slice(n, n+len(group.mean))
        n += len(group.mean)
        covariance = group.gram+np.diag(group.independent**2+data.log_sd**2+1.e-9)
        prior = np.log(group.prior)+layout.log_shape_prior
        for j, item in enumerate(blocked):
            rows = slice(offsets[j], offsets[j+1])
            test = targets[item.complete]
            terms, mu, cov = perturb(test, item, data.log_value, group.mean, covariance)
            primary.logw[rows, columns] = terms+prior
            primary.mu[rows, columns] = mu.T
            primary.var[rows, gid] = np.diag(cov)
            # Independent first target in this set by direct precision. The
            # other held rows are absent before the one-step calculation.
            sub = np.r_[test[0], item.known]
            ll, mean, var = one_step(0, data.log_value[sub], group.mean[:, sub],
                                     covariance[np.ix_(sub, sub)])
            direct.logw[j, columns] = ll+prior
            direct.mu[j, columns] = mean
            direct.var[j, gid] = var
    if n != 225792 or gid != 255:
        raise ValueError("Incomplete prior")
    primary.normalize()
    direct.normalize()
    return primary, direct, layout
