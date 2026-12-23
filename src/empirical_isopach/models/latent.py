"""One weakly observed fallout package inferred through the observation sums."""

from dataclasses import dataclass

import numpy as np

from ..core.validation import valid_training


@dataclass(frozen=True)
class LatentFall:
    """A tilted radial exponential in the vent-centred equal-area chart.

    The log field is concave. The bounded tilt still permits an exponential
    tail at power one. Above one a single smooth maximum can move downwind.
    """
    log_vent_cm: float
    length_km: float
    tilt: tuple[float, float]
    power: float
    reference_km: float

    def log_cm(self, xy):
        scaled = np.asarray(xy) / self.length_km
        return self.log_vent_cm - np.linalg.norm(scaled, axis=-1)**self.power + scaled @ self.tilt

    def jacobian(self, xy):
        """Log thickness derivative in log amplitude, log length and physical tilt."""
        scaled = np.asarray(xy) / self.length_km
        radial = self.power * np.linalg.norm(scaled, axis=1)**self.power
        return np.column_stack((np.ones(len(xy)), radial - scaled @ self.tilt, scaled))


@dataclass(frozen=True)
class CloudPrior:
    power: float
    length_km: float
    log_scale: float

    @classmethod
    def from_training(cls, data, operators, index, power):
        if not 1. <= power <= 2.:
            raise ValueError("Latent fall requires a thinning power between one and two")
        # A minimum, upper limit or optional membership alone cannot establish
        # the range of a missing phase. Derive all scales from training only.
        certain = np.array([all(index in g for g in op) for op in operators], dtype=bool)
        sites = data.subset(certain & ~data.reported_minimum & ~data.censored)
        if not valid_training(sites):
            raise ValueError("Insufficient spatial support from measured sums for a latent fall")
        r = np.linalg.norm(sites.xy, axis=1)
        # Keep a dense inner survey from capping the length well inside
        # a sampled distal tail. Avoid using the maximum as a length scale.
        middle, outer = np.quantile(r[r > 0], [.5, .9])
        length = max(.5 * middle, outer/3.)
        x = sites.xy / length
        if np.linalg.matrix_rank(np.c_[np.ones(len(x)), (r/length)**power, x]) < 4:
            raise ValueError("Latent thinning is confounded with the survey geometry")
        return cls(power, float(length), float(np.median(sites.log_value)))

    def decode(self, params):
        amplitude, stretch, east, north = params
        tilt = .9 * np.array([east, north]) / np.sqrt(1 + east**2 + north**2)
        return LatentFall(float(self.log_scale + amplitude), float(self.length_km*np.exp(stretch)),
                          tuple(map(float, tilt)), self.power, self.length_km)

    @staticmethod
    def penalty(params):
        amplitude, stretch, east, north = params
        # Half-normal penalty on thickness, with zero as the limiting mode.
        return .5*((np.exp(amplitude)/5.)**2 + (stretch/np.log(2.))**2 + east**2 + north**2)

    bounds = ((-18., np.log(100.)), (-np.log(5.), np.log(3.)), (-5., 5.), (-5., 5.))
