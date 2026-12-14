"""Post hoc distances between local WorldCover openings, following the fixed tests.

Use a three-dimensional chord bound for an exact WGS84 nearest pair among
the classified pixel centres in the archived square. Geometry is descriptive.
"""
import argparse

import numpy as np
from pyproj import Transformer
from scipy import ndimage
from scipy.spatial import cKDTree

from benchmarks import andes_reclus_benitez as site


EARTH = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
OUT = site.OUT/"opening-gaps.csv"


def cartesian(p):
    return np.column_stack(EARTH.transform(*p.T, np.zeros(len(p))))


def nearest(first, second):
    """True geodesic distances cannot be smaller than through-Earth chords."""
    a, b = cKDTree(cartesian(first)), cKDTree(cartesian(second))
    distances, candidates = b.query(a.data, k=1)
    i = np.argmin(distances)
    j = candidates[i]
    upper = site.GEOD.inv(*first[i], *second[j])[2]
    possible = a.sparse_distance_matrix(b, upper+1.e-4, output_type="ndarray")
    if len(possible) == 0:
        raise ArithmeticError("No nearest pair")
    p, q = possible["i"], possible["j"]
    d = site.GEOD.inv(*first[p].T, *second[q].T)[2]
    k = int(np.argmin(d))
    return float(d[k]), int(p[k]), int(q[k])


def compute(layer, codes, spec, positions, centre):
    lon, lat = spec.centres()
    proj = Transformer.from_crs(4326, f"+proj=aeqd +lon_0={centre[0]} +lat_0={centre[1]} "
                                 "+ellps=WGS84 +units=m +type=crs", always_xy=True)
    u, v = proj.transform(lon, lat)
    inside = np.maximum(abs(u), abs(v)) <= site.RADIUS
    circles = {}
    for name in site.SITES:
        a, b = positions[name]
        centre_mask = (abs(lon-a)<.001) & (abs(lat-b)<.001)
        y, x = np.nonzero(centre_mask)
        within = site.GEOD.inv(np.full(len(y), a), np.full(len(y), b), lon[y, x], lat[y, x])[2] <= 30
        circles[name] = y[within], x[within]

    def groups_in(groups, name):
        labels = sorted(site.membership(groups, circles[name]))
        if not labels:
            raise ValueError(f"No opening within 30 m of {name}")
        return np.isin(groups, labels)

    def pix(mask):
        return np.column_stack([lon[mask], lat[mask]])

    out = []
    cache = {}
    for label, values in site.OPEN.items():
        for n in (4, 8):
            groups, _ = ndimage.label(inside & np.isin(codes, values), site.structure(n))
            far = groups_in(groups, "M21")
            for k in ("S11", "PATICE"):
                near = groups_in(groups, k)
                if np.any(far & near):
                    raise ValueError("An opening is shared, revisit the original result")
                key = np.packbits(near).tobytes(), np.packbits(far).tobytes()
                if key not in cache:
                    cache[key] = nearest(pix(near), pix(far))
                d, i, j = cache[key]
                y1, x1 = np.argwhere(near)[i]
                y2, x2 = np.argwhere(far)[j]
                edge = site.boundary(inside, n)
                out.append(dict(year=layer, neighbours=n, classes=label, near=k,
                                near_size=int(near.sum()), far_size=int(far.sum()),
                                near_edge=int(np.any(edge & near)), far_edge=int(np.any(edge & far)),
                                gap_centres_m=round(d, 2), first_row=int(y1), first_col=int(x1),
                                second_row=int(y2), second_col=int(x2)))
    return out


def run(write=False):
    p, _ = site.points()
    centre, _, specs = site.grids(p)
    rows = []
    with np.load(site.SRC/"windows.npz", allow_pickle=False) as saved:
        for layer in site.ASSETS[-2:]:
            rows.extend(compute(layer, saved[layer], specs[layer], p, centre))
    table = site.dc.tab(rows)
    if write:
        OUT.write_bytes(table)
    elif OUT.read_bytes() != table:
        raise ValueError("Changed opening comparisons")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print("Checked", len(run(parser.parse_args().write)), "gaps")
