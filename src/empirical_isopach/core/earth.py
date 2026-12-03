"""Boundary-independent fallout volume on the complete WGS84 surface.

The ellipsoidal LAEA image of Earth is an ellipse, not the infinite plane.
Its area element is rho d(rho) d(theta). Only numerical resolution is refined;
no thickness threshold, map boundary or user-selected rectangle truncates mass.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import roots_legendre
from pyproj import Geod

@dataclass(frozen=True)
class EarthDomain:
    authalic_radius_km: float
    axis_scale: float
    vent_latitude: float

    @classmethod
    def wgs84(cls, latitude):
        if not np.isfinite(latitude) or abs(latitude) > 90:
            raise ValueError('Source latitude must be finite and between -90 and 90.')
        earth = Geod(ellps='WGS84')
        a, e2 = earth.a/1000, earth.f*(2-earth.f)
        e = np.sqrt(e2)
        def q(s):
            return (1-e2)*(s/(1-e2*s*s)+np.arctanh(e*s)/e)
        qp = q(1.)
        radius = a*np.sqrt(qp/2)
        phi = np.deg2rad(latitude)
        if abs(latitude) == 90:
            scale = 1.
        else:
            beta = np.arcsin(q(np.sin(phi))/qp)
            scale = a*np.cos(phi)/(np.sqrt(1-e2*np.sin(phi)**2)*radius*np.cos(beta))
        return cls(float(radius), float(scale), float(latitude))

    @property
    def rho_max(self):
        return 2*self.authalic_radius_km

    def rho(self, xy):
        return np.linalg.norm(np.asarray(xy)*[1/self.axis_scale, self.axis_scale], axis=-1)

    def arc_km(self, rho):
        """Distance on the authalic sphere, not an ellipsoidal geodesic."""
        return 2*self.authalic_radius_km*np.arcsin(np.clip(np.asarray(rho)/self.rho_max,0,1))

    def describe(self):
        return {'ellipsoid':'WGS84', 'source_latitude_degrees':self.vent_latitude,
                'authalic_radius_km':self.authalic_radius_km, 'axis_scale':self.axis_scale,
                'ellipse_semiaxes_km':[self.rho_max*self.axis_scale,self.rho_max/self.axis_scale],
                'surface_area_km2':float(np.pi*self.rho_max**2),
                'extent_rule':'Complete physical Earth; no user-selected integration boundary.',
                'projection_method':'Ellipsoidal Lambert azimuthal equal area, EPSG method 9820.'}


def earth_cells(domain, edges, radial_order, angular_order, radial_scale, phase=.5):
    """Positive product quadrature, log radial transform, exact Earth boundary.

    Yield one annulus at a time. Edges subdivide quadrature, never omit volume.
    """
    if (radial_order < 2 or angular_order < 4 or radial_scale <= 0
            or not np.isfinite(radial_scale) or not 0 <= phase < 1):
        raise ValueError('Invalid global quadrature settings.')
    edges = np.asarray(edges,float)
    if (len(edges)<2 or edges[0]!=0 or edges[-1]!=domain.rho_max
            or not np.isfinite(edges).all() or np.any(np.diff(edges)<=0)):
        raise ValueError('Annuli must partition the entire Earth exactly once.')
    u, w = roots_legendre(radial_order)
    theta = (np.arange(angular_order)+phase)*2*np.pi/angular_order
    direction = np.column_stack((domain.axis_scale*np.cos(theta),np.sin(theta)/domain.axis_scale))
    for low, high in zip(edges[:-1],edges[1:]):
        t0,t1 = np.log1p(np.array([low,high])/radial_scale)
        t = t0+(u+1)*(t1-t0)/2
        rho = radial_scale*np.expm1(t)
        weight = w*(t1-t0)/2 *rho*radial_scale*np.exp(t)*2*np.pi/angular_order
        yield (rho[:,None,None]*direction[None,:,:]).reshape(-1,2), np.repeat(weight,angular_order)
