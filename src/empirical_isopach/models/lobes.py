"""Conditional two-lobe hypothesis for a unit measured only as a sum."""
from dataclasses import dataclass

import numpy as np
from scipy.special import log_expit, log_softmax, logsumexp

from ..core.earth import EarthDomain
from . import fractions
from .wrapped_angular.crosswind import Flanks


@dataclass(frozen=True)
class Opening:
    """Angular prior. Bearings are clockwise from north, angles here in radians."""
    column: int
    bisector: float
    radius: float

    def kernels(self, xy, earth):
        r = earth.rho(xy)
        planar = xy * [1 / earth.axis_scale, earth.axis_scale]
        a = self.bisector
        directions = np.array([[np.sin(a), np.cos(a)], [np.cos(a), -np.sin(a)]])
        cosine, sine = (planar @ directions / np.where(r > 0., r, 1.)[:, None]).T
        # Equal shares at the vent and at the common antipode. Smoothly
        # open the two branches on opposite sides of the given bisector.
        gain = .5 * (1. + cosine) * r**2 / (r**2 + (.5*self.radius)**2)
        gain *= 1. - (r / earth.rho_max)**2
        return log_expit(gain[:, None] * (sine[:, None] * [6., -6.] - 3.))


@dataclass(frozen=True)
class Branches(fractions.Allocation):
    """Allocation in which the two columns replace their pooled parent.

    The pooled fit precedes the flank adjustment. Use observed_logs for
    comparisons to field measurements, including at withheld locations.
    """
    pooled: fractions.Fractions
    flanks: tuple[Flanks, Flanks] | None

    def observed_logs(self, xy, total):
        """Return the adjusted fields in the observation design's unit order."""
        v = self.phase_logs(xy, total)
        j = self.pooled.opening.column
        return np.column_stack((v[:, :j], logsumexp(v[:, j:j+2], axis=1), v[:, j+2:]))

    def log_shares(self, xy, total):
        v = self.pooled.log_shares(xy, total)
        pair = self.pooled.opening
        j = pair.column
        conditional = log_softmax(pair.kernels(np.asarray(xy), self.earth), axis=1)
        both = v[:, [j]] + conditional
        if self.flanks is not None:
            both -= np.column_stack([f.pressure(xy) for f in self.flanks])
        # Reallocate across the entire partition to preserve the fixed
        # total. This can enlarge OTHER units, which also require review.
        return log_softmax(np.column_stack((v[:, :j], both, v[:, j+1:])), axis=1)


def fit(study, log_total_cm, unit, *, bisector_deg, branches, crosswind=True, sections=None):
    """Fit pooled responses once. Return clockwise then counterclockwise branches.

    A stated prior, never evidence for separate events. Use the sum of the
    two branches to score withheld unit observations. Only direct readings
    of the pooled unit can supply directional coverage for these lobes.
    """
    names = study.names
    if (unit not in names or len(names) < 2 or isinstance(branches, str) or len(branches) != 2
            or any(not isinstance(n, str) or not n.strip() or n.strip() != n
                   or n in {"ALL", "undifferentiated"} or "+" in n or "|" in n for n in branches)
            or len(set(branches)) != 2 or set(branches) & set(names)
            or not np.isfinite(bisector_deg)):
        raise ValueError("Specify a pooled unit, two new branch names and a finite bisector")
    j = names.index(unit)
    latitude = study.table.vent[1]
    earth = EarthDomain.wgs84(latitude)
    data = study.table.data.subset(study.direct(j))
    distances = earth.rho(np.unique(data.xy, axis=0))
    positive = distances[distances > 0.]
    if not len(positive):
        raise ValueError("No off-vent direct support for this unit")
    opening = Opening(j, np.deg2rad(bisector_deg), float(np.median(positive)))
    pooled = fractions.fit(study, log_total_cm, sections=sections, opening=opening)
    flanks = None
    if crosswind:
        weights = np.exp(log_softmax(opening.kernels(data.xy, earth), axis=1))
        flanks = tuple(Flanks.from_training(data, latitude, membership=w) for w in weights.T)
    labels = (*names[:j], *branches, *names[j+1:])
    return Branches(labels, earth, pooled, flanks)
