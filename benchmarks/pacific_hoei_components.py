"""Explain an already fitted peak through the linear decomposition of expected log thickness."""
from collections import defaultdict
import numpy as np

from benchmarks.pacific_hoei_miyaji import require
from src.Laea import make_laea_transform
from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, BEARING_INDEX, CROSSWIND_POLAR, SHAPES, basis,
)

TERMS = ("anchor", "isotropic", "advection", "polar", "dilution", "intercept", "radial", "angular")
BRANCH = ("base", "finite", "full")


def separate(post, xy):
    """Re-evaluate the three crosswind-polar branches and average additive log effects.

    This is a conditional description with the fitted posterior weights fixed.
    It is not an ablation or the log of the mixture-median depth.
    """
    regional = post.regional
    cont = regional.continuation
    require(cont.mode == CROSSWIND_POLAR and post.source is None, "Decomposition model")
    coords = xy*np.array([1./regional.axis, regional.axis])
    r2 = (coords**2).sum(axis=1)
    rim = np.sqrt(np.maximum(1.-r2/(2*6371.007180918)**2, 0.))
    w = regional.weights
    result = np.empty((len(w), len(TERMS), len(xy)))
    counts = np.zeros(len(w), dtype=int)
    shapes = defaultdict(float)
    for g in regional.groups:
        scale = g.design[0]
        q = np.sqrt(r2+scale**2)
        c = scale/q
        x = basis(xy, regional.axis, *g.design, regional.covariance, cont)
        for i, code, beta in zip(g.index, g.shape, g.beta, strict=True):
            counts[i] += 1
            family, j = divmod(int(code), len(SHAPES))
            reach, e, a = SHAPES[j]
            alpha = 1./(reach*(1.-e))
            shapes[scale, BRANCH[family], reach, e, int(BEARING_INDEX[j])] += w[i]
            along = (np.sin(a)*coords[:, 0]+np.cos(a)*coords[:, 1])*rim
            cross = 1.-along/q
            elongation = e/(1.-e)
            spread = cont.upwind_variance[BEARING_INDEX[j]]*elongation*c*(1.-c)*(cross/2.)**3
            stretch = elongation*(1.-c)*cross*(0., c, 1.)[family]
            radial = slice(1, 1+len(BANDS))
            angular = slice(1+len(BANDS), None)
            result[i] = np.array([
                np.full(len(xy), np.log(100.)),
                np.log1p(alpha*q)-np.log1p(alpha*scale)-3.*np.log(q/scale)-alpha*(q-scale),
                alpha*e*along, -3.*np.log1p(spread), -3.*np.log1p(stretch),
                beta[0]*x[:, 0], x[:, radial] @ beta[radial], x[:, angular] @ beta[angular],
            ])
    law = regional.distribution(xy)
    require((counts == 1).all() and np.isclose(sum(shapes.values()), 1., rtol=1.e-12) and
            np.allclose(result.sum(axis=1), law.means, atol=1.e-10, rtol=1.e-12),
            "Log components do not reconstruct regional means")
    terms = np.einsum("i,ijk->jk", w, result)
    expected = np.asarray(w) @ law.means
    require(np.allclose(terms.sum(axis=0), expected, rtol=1.e-12, atol=1.e-10), "Weighted log means")
    categories = [dict(scale_km=float(scale), branch=branch, reach_km=float(reach),
                       eccentricity=float(e), bearing_deg=bearing*22.5, weight=float(mass))
                  for (scale, branch, reach, e, bearing), mass in sorted(shapes.items())]
    return terms, expected, categories


def decompose(post, data, vent, anchors):
    ll = np.array([(a["lon"], a["lat"]) for a in anchors])
    fwd = make_laea_transform(*vent)[0]
    xy = np.column_stack(fwd.transform(*ll.T))
    xy[0] = 0.
    distance = np.linalg.norm(data.xy*[1./post.regional.axis, post.regional.axis], axis=1)
    nearest = int(distance.argmin())
    sites = [a["site"] for a in anchors]+["nearest"]
    xy = np.vstack((xy, data.xy[nearest]))
    components, expected, categories = separate(post, xy)
    median = post.quantiles(xy, (.5,))[0]
    require(np.allclose(np.exp(median[:-1]), [a["median_cm"] for a in anchors], rtol=1.e-8, atol=1.e-8),
            "Fixed probes and source decomposition differ")
    rows = [dict(site=key, expected_log_cm=expected[i], log_median_cm=median[i],
                 **dict(zip(TERMS, components[:, i], strict=True))) for i, key in enumerate(sites)]
    return rows, categories
