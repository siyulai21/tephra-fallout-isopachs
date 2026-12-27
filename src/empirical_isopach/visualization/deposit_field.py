"""The wrapped median evaluated on a portable equal-area polar grid."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..core.earth import EarthDomain
from ..core.numerics import REFERENCE

FIRST_CM = 0.5


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def open_field(folder, meta):
    """Verify the input, posterior bytes and protocol before evaluating a fit."""
    from ..models.wrapped_angular.packet import MapView, protocol, read

    folder = Path(folder)
    report_path = folder / "report.json"
    report = json.loads(report_path.read_text())
    packet = folder / "posterior.npz"
    packet_hash = digest(packet)
    if (report["input_sha256"] != meta["input_sha256"]
            or packet_hash != report["artifacts_sha256"]["posterior.npz"]):
        raise ValueError("Wrapped angular posterior and observation identities differ")
    posterior = read(packet, meta)
    if report.get("numerical_backend", REFERENCE) != posterior.numerical_backend:
        raise ValueError("Wrapped angular report and posterior numerical backends differ")
    if report["protocol"] != protocol(posterior.regional.continuation.mode):
        raise ValueError("Wrapped angular report and posterior protocols differ")
    return MapView(posterior, meta["vent_lonlat"][1]), {
        "report.json": digest(report_path), "posterior.npz": packet_hash
    }


@dataclass
class PolarField:
    """Periodic field on equal-area chart radii and uniformly spaced bearings clockwise from north."""
    radii: np.ndarray
    log10_cm: np.ndarray
    axis: float

    @property
    def angles(self):
        return np.arange(self.log10_cm.shape[1]) * (2*np.pi/self.log10_cm.shape[1])

    def native_cm(self, cm):
        """Threshold on the stored grid corresponding to a displayed thickness."""
        return cm

    def outer_crossings(self, cm):
        """Outermost exceedance on each bearing, retaining detections beyond gaps."""
        t = np.log10(cm)
        high = self.log10_cm >= t
        n = len(self.radii)
        last = n - 1 - high[::-1].argmax(axis=0)
        j = np.arange(len(last))
        inside = high.any(axis=0)
        result = np.full(len(j), np.nan)
        rim = inside & (last == n-1)
        result[rim] = self.radii[-1]
        k = j[inside & ~rim]
        i = last[k]
        frac = (t - self.log10_cm[i,k]) / (self.log10_cm[i+1,k] - self.log10_cm[i,k])
        result[k] = self.radii[i] + frac * (self.radii[i+1] - self.radii[i])
        return result

    def area(self, cm, *, stride=1, phase=0):
        """Sum every radial interval above threshold, including detached rings. Chart area is physical km²."""
        indices = np.unique(np.r_[np.arange(0, len(self.radii), stride), len(self.radii)-1])
        r = self.radii[indices, None]
        z = self.log10_cm[indices, phase::stride]
        a, b = z[:-1], z[1:]
        t = np.log10(cm)
        above_a, above_b = a >= t, b >= t
        split = above_a != above_b
        frac = np.divide(t-a, b-a, out=np.zeros_like(a), where=split)
        cut = r[:-1] + frac * np.diff(r, axis=0)
        annulus = np.where(above_a & above_b, np.diff(r**2, axis=0), 0.)
        annulus += np.where(split, np.where(above_a, cut**2-r[:-1]**2, r[1:]**2-cut**2), 0.)
        return float(np.pi * annulus.sum() / z.shape[1])

    def at_xy(self, x, y):
        """Evaluate the periodic log-thickness interpolant at paired chart coordinates."""
        xx, yy = np.asarray(x)/self.axis, np.asarray(y)*self.axis
        ang = np.append(self.angles, 2*np.pi)
        z = np.column_stack((self.log10_cm, self.log10_cm[:, 0]))
        interpolator = RegularGridInterpolator((self.radii, ang), z, bounds_error=False, fill_value=np.nan)
        return interpolator((np.hypot(xx, yy), np.arctan2(xx, yy) % (2*np.pi)))


    def on_grid(self, x, y):
        return self.at_xy(*np.meshgrid(x, y))



def read_grid(path):
    with np.load(path, allow_pickle=False) as packet:
        return PolarField(packet["radii_km"], packet["log10_cm"], float(packet["axis"]))


def write_map_grid(path, field, meta, sources):
    np.savez_compressed(
        path, radii_km=field.radii, log10_cm=field.log10_cm, axis=field.axis,
        input_sha256=meta["input_sha256"], sources_json=json.dumps(sources, sort_keys=True),
    )


def polar_nodes(data, latitude, n_radii, n_angles):
    """Log-spaced radial profiles cover the centre through the antipode and resolve the near vent."""
    domain = EarthDomain.wgs84(latitude)
    positive = domain.rho(data.xy)
    off_vent = positive[positive>0]
    first = np.clip(off_vent.min()/16,.01,1.) if len(off_vent) else .01
    radii = np.r_[0., np.geomspace(first, domain.rho_max, n_radii-1)]
    # The antipode is a coordinate singularity. Sample its interior limit and assign it to the rim.
    rr = radii[1:].copy()
    rr[-1] *= 1.-1e-8
    theta = np.arange(n_angles) * (2*np.pi/n_angles)
    xy = np.stack((np.outer(rr, np.sin(theta))*domain.axis_scale,
                   np.outer(rr, np.cos(theta))/domain.axis_scale), axis=-1)
    return radii, xy.reshape(-1,2), domain.axis_scale


def sample_field(view, data, latitude, n_radii=193, n_angles=240):
    radii, points, axis = polar_nodes(data, latitude, n_radii, n_angles)
    z = np.r_[np.repeat(view.central(np.zeros((1,2))), n_angles), view.central(points)]
    if not np.isfinite(z).all():
        raise ValueError("The physical Earth contains nonfinite median thicknesses")
    return PolarField(radii, z.reshape(n_radii,n_angles), axis)


def doubling_levels(max_cm):
    if not np.isfinite(max_cm) or max_cm <= 0:
        raise ValueError("Thickness must be positive and finite")
    return FIRST_CM * 2.**np.arange(max(0, np.floor(np.log2(max_cm/FIRST_CM)+1e-12))+1)
