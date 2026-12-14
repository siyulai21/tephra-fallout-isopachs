"""Post hoc site-scale water identity, topography and locality tests for R1."""
import argparse
from dataclasses import replace
from hashlib import sha256
from math import ceil
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy import ndimage
import shapely

from benchmarks import andes_reclus_stern as s
from benchmarks import andes_reclus_stern_grids as sg
from benchmarks import andes_reclus_openings as openings


PLAN = s.terrain.SRC/"S11-BASINS.md"
SIGNED = "e997e6a3e6bafefdf318fc043f2935ddd2125dc83d56971c9c9763c4257d3ce0"
OUT = s.OUT / "basins"
WINDOWS = s.SRC / "basins.npz"
LAKES = ("LA", "LD", "SE")
SPEC = (
    sg.Profile("GLO90", 800, 1200, 26, 25, 1),
    sg.Profile("GLO30", 2400, 3600, 74, 70, 1),
    sg.Profile("WC20", 12000, 12000, 450, 280, 3),
    sg.Profile("WC21", 12000, 12000, 450, 280, 3),
)


def site_groups():
    if s.terrain.digest(PLAN) != SIGNED:
        raise ValueError("Changed basin follow-up")
    sites = s.anchors()
    candidates = s.digit_checks(sites)[0]
    marked = sorted({r["key"] for r in s.dc.read_csv(s.OUT/"dumestre.csv")
                     if r["double_angle_and_height"] == "1" and r["key"] in candidates})
    if marked != ["PD-663387", "PD-663787", "PD-676387", "PD-677387"]:
        raise ValueError("Inspect the primary reference tests")
    dry = {"PD-P": sites["PD-P"], **{key: candidates[key] for key in marked}}
    all_groups = dict(dry)
    for tag in LAKES:
        a, b = sites[tag].xy, sites[tag+"-P"].xy
        all_groups[tag] = replace(sites[tag], grid=4326, x=(a[0]+b[0])/2, y=(a[1]+b[1])/2)
    return sites, dry, all_groups


def native(directory, dry, groups):
    tiles = sg.records()
    return {q.key: sg.stack(q, groups if q.area else dry, tiles, directory) for q in SPEC}


def windows(directory, dry, groups, write):
    if write:
        if directory is None:
            raise ValueError("Use original tiles for regeneration")
        result = native(directory, dry, groups)
        np.savez_compressed(WINDOWS, keys=np.array(list(groups)), **result)
        return result
    with np.load(WINDOWS, allow_pickle=False) as z:
        if list(z["keys"]) != list(groups):
            raise ValueError("Check position order")
        result = {k.key: z[k.key] for k in SPEC}
    if directory is not None:
        for k, value in native(directory, dry, groups).items():
            if not np.array_equal(value, result[k]):
                raise ValueError(f"New native values {k}")
    return result


def index(spec, ref, target):
    cols, rows = spec.indices(ref)
    x, y = spec.indices(target)
    j, i = int(y[spec.radius_y]-rows[0]), int(x[spec.radius_x]-cols[0])
    if not (0 <= j < len(rows) and 0 <= i < len(cols)):
        raise ValueError("Reference point outside native cover window")
    return j, i


def square(spec, ref, radius):
    lon, lat = spec.centres(ref)
    projection = f"+proj=aeqd +lon_0={ref[0]} +lat_0={ref[1]} +ellps=WGS84 +units=m +type=crs"
    u, v = Transformer.from_crs(4326, projection, always_xy=True).transform(lon, lat)
    inside = np.maximum(abs(u), abs(v)) <= radius
    if inside[[0, -1], :].any() or inside[:, [0, -1]].any():
        raise ValueError("Square extends outside window")
    return lon, lat, u, v, inside


def cell_area(latitude, dx, dy):
    """Ellipsoid strip integral from the native north and south parallels."""
    e = np.sqrt(s.GEOD.es)
    y = np.deg2rad(latitude)
    step = np.pi/(360*dy)

    def antiderivative(phi):
        t = np.sin(phi)
        return (t/(1-(e*t)**2) + np.arctanh(e*t)/e)/2

    return ((antiderivative(y+step)-antiderivative(y-step))
            * s.GEOD.a**2 * (1-e**2) * np.pi/(180*dx))


def lake(spec, codes, xy, p, q, fields):
    """p is the S11 location. q is the PATICE position."""
    x, y, u, v, inside = fields
    anchor = index(spec, xy, q)
    water = (codes == 80) & inside
    if not water[anchor] or not water.any():
        raise ValueError("Expected water at compilation point in primary table")
    d = np.full(x.shape, np.inf)
    xs, ys = x[water], y[water]
    d[water] = s.GEOD.inv(np.full(len(xs), p[0]), np.full(len(xs), p[1]), xs, ys)[2]
    areas = cell_area(y[:, 0], spec.dx, spec.dy)
    rows = []
    for n in (4, 8):
        labels, _ = ndimage.label(water, sg.ben.structure(n))
        comp = labels == labels[anchor]
        near = float(d[comp].min())
        any_near = float(d.min())
        edge = np.any(comp & sg.ben.boundary(inside, n))
        row = dict(layer=spec.key, neighbours=n, nearest_water_m=round(any_near, 2),
                   within100_any=int(any_near <= 100), nearest_linked_m=round(near, 2),
                   within100_linked=int(near <= 100), touches_edge=int(edge),
                   water_pixels=int(comp.sum()), area_km2="", radius_m="", width_km="", height_km="",
                   elongation="", from_S11_m="", from_PATICE_m="", fraction_radius_PATICE="")
        if not edge:
            j, _ = np.nonzero(comp)
            w = areas[j]
            a, b = u[comp], v[comp]
            centre = np.average([a, b], axis=1, weights=w)
            cov = np.cov([a, b], aweights=w, ddof=0)
            minor, major = np.linalg.eigvalsh(cov)
            radius = np.sqrt(w.sum()/np.pi)
            az, _, r = s.GEOD.inv([xy[0]]*2, [xy[1]]*2, [p[0], q[0]], [p[1], q[1]])
            centres = np.array([np.sin(np.deg2rad(az)), np.cos(np.deg2rad(az))])*np.array(r)
            length = np.linalg.norm(centres-centre[:, None], axis=0)
            row.update(area_km2=round(float(w.sum()/1e6), 5), radius_m=round(float(radius), 2),
                       width_km=round(float(np.ptp(a))/1000, 3), height_km=round(float(np.ptp(b))/1000, 3),
                       elongation=round(float(np.sqrt(major/minor)), 3) if minor > 0 else "",
                       from_S11_m=round(float(length[0]), 2), from_PATICE_m=round(float(length[1]), 2),
                       fraction_radius_PATICE=round(float(length[1]/radius), 4))
        rows.append(row)
    return rows


def bridge_count(inside, water, near, far, n):
    """Smallest number of nonwater pixels required on a path between the sets."""
    kernel = sg.ben.structure(n)
    if not (np.any(near) and np.any(far) and np.all(water[near | far])):
        raise ValueError("Expected two nonempty water sets")
    reached = ndimage.binary_propagation(near, structure=kernel, mask=water & inside)
    count = 0
    while not np.any(reached & far):
        one = ndimage.binary_dilation(reached, kernel) & inside
        if np.array_equal(one, reached):
            raise ValueError("No route across native square")
        reached = ndimage.binary_propagation(one, structure=kernel, mask=one | (water & inside))
        count += 1
    return count


def gap_test(spec, codes, xy, p, q, fields):
    """Post hoc sensitivity of separated components to small mask changes."""
    x, y, _, _, inside = fields
    anchor = index(spec, xy, q)
    subset = (np.abs(x-p[0]) < .002) & (np.abs(y-p[1]) < .002)
    d = np.full(x.shape, np.inf)
    xx, yy = x[subset], y[subset]
    d[subset] = s.GEOD.inv(np.full(len(xx), p[0]), np.full(len(xx), p[1]), xx, yy)[2]
    water = (codes == 80) & inside
    rows = []
    for n in (4, 8):
        labels, _ = ndimage.label(water, sg.ben.structure(n))
        near = np.isin(labels, list(sg.ben.membership(labels, d <= 100)))
        far = labels == labels[anchor]
        count = bridge_count(inside, water, near, far, n)
        row = dict(layer=spec.key, neighbours=n, edits=count, gap_centres_m=0.,
                   near_row="", near_col="", far_row="", far_col="")
        if count:
            dist, i, j = openings.nearest(np.column_stack((x[near], y[near])),
                                           np.column_stack((x[far], y[far])))
            r, c = np.argwhere(near)[i]
            a, b = np.argwhere(far)[j]
            row.update(gap_centres_m=round(dist, 2), near_row=int(r), near_col=int(c),
                       far_row=int(a), far_col=int(b))
        rows.append(row)
    return rows


def edge_level(surface, inside, centre, n):
    """Binary search for the first reachable point on the mapped boundary."""
    if not inside[centre] or np.min(surface[inside]) < -100 or not np.isfinite(surface[inside]).all():
        raise ValueError("Bad central elevation or missing data")
    steps = sg.ben.structure(n)
    levels = np.unique(surface[inside])
    rim = sg.ben.boundary(inside, n)
    start, stop = 0, len(levels)

    def reaches(k):
        labels, _ = ndimage.label(inside & (surface <= levels[k]), steps)
        tag = labels[centre]
        return tag and (labels[rim] == tag).any()

    while start < stop:
        mid = (start+stop)//2
        if reaches(mid):
            stop = mid
        else:
            start = mid+1
    if start >= len(levels):
        raise ValueError("No path to boundary")
    return float(levels[start])


def relief(key, spec, z, xy):
    _, _, u, v, inside = square(spec, xy, 2000.)
    centre = spec.radius_y, spec.radius_x
    a = z[np.hypot(u, v) <= 100]
    h = float(z[centre])
    rows = []
    for n in (4, 8):
        level = edge_level(z, inside, centre, n)
        rows.append(dict(key=key, layer=spec.key, neighbours=n, starting_m=round(h, 2),
                         count100=len(a), min100_m=round(float(a.min()), 2),
                         max100_m=round(float(a.max()), 2), rim_access_m=round(level, 2),
                         rise_m=round(level-h, 2)))
    return rows


def ground(key, spec, classes, fields):
    _, _, u, v, inside = fields
    centre = spec.radius_y, spec.radius_x
    near = np.hypot(u, v) <= 30
    out = []
    for mode, codes in sg.ben.OPEN.items():
        opened = inside & np.isin(classes, codes)
        for n in (4, 8):
            labels, _ = ndimage.label(opened, sg.ben.structure(n))
            limits = sg.ben.membership(labels, sg.ben.boundary(inside, n))
            for method, kernel in (("centre", centre), ("disk", near)):
                local = sg.ben.membership(labels, kernel)
                out.append(dict(key=key, layer=spec.key, classes=mode, neighbours=n,
                                sampling=method, centre_code=int(classes[centre]),
                                components=len(local), reaches_edge=int(bool(limits & local)) if local else ""))
    return out


def crossings(p, q, pace):
    """Geodesic interpolation and the same full-resolution levels as terrain.mask."""
    az, _, metres = s.GEOD.inv(*p, *q)
    n = int(ceil(metres/pace))
    t = metres*(np.arange(n)+.5)/n
    x, y, _ = s.GEOD.fwd(np.full(n, p[0]), np.full(n, p[1]), np.full(n, az), t)
    j, i = np.floor((y+90)/10), np.floor((x+180)/10)
    if np.ptp(i) or np.ptp(j):
        raise ValueError("This comparison requires one GSHHG tile")
    codes = np.zeros(n, dtype="u1")
    for k in (1, 5, 2, 3, 4):
        layer = s.terrain.geometry(f"f/{int(i[0])}/{int(j[0])}/{k}")
        if layer is not None:
            codes[shapely.intersects_xy(layer, x, y)] = k
    for z in (0, n//2, n-1):
        if (s.terrain.mask(x[z], y[z]) == "ocean") != (codes[z] == 0):
            raise ValueError("Mask disagreement")
    frac = float((codes == 0).mean())
    return dict(max_step_m=pace, length_m=round(metres, 2), midpoints=n,
                ocean_midpoints=int(np.count_nonzero(codes == 0)), ocean_km=round(metres*frac/1000, 4),
                ocean_fraction=round(frac, 5))


def calculate(sites, dry, groups, arrays):
    lakes, gaps, ridges, opened, routes, receipts = [], [], [], [], [], []
    for i, (key, group) in enumerate(groups.items()):
        fields = square(SPEC[2], group.xy, 2500 if key in LAKES else 2000)
        for spec in SPEC:
            if not spec.area and key in LAKES:
                continue
            a = arrays[spec.key][i]
            if a.shape != spec.shape:
                raise ValueError("Wrong native dimensions")
            receipts.append(dict(key=key, layer=spec.key, bytes_sha256=sha256(a.tobytes()).hexdigest()))
            if key in LAKES:
                stats = lake(spec, a, group.xy, sites[key].xy, sites[key+"-P"].xy, fields)
                lakes.extend(dict(key=key, **row) for row in stats)
                stress = gap_test(spec, a, group.xy, sites[key].xy, sites[key+"-P"].xy, fields)
                gaps.extend(dict(key=key, **row) for row in stress)
            elif spec.area:
                opened.extend(ground(key, spec, a, fields))
            else:
                ridges.extend(relief(key, spec, a, group.xy))
    for ref in s.CENTRES:
        for k, site in {**dry, "PD": sites["PD"]}.items():
            for pace in (50, 10):
                routes.append(dict(key=k, ref=ref, **crossings(sites[ref].xy, site.xy, pace)))
    return {"lakes.csv": lakes, "gaps.csv": gaps, "ridges.csv": ridges, "open.csv": opened,
            "crossings.csv": routes, "windows.csv": receipts}


def run(*, directory=None, write=False):
    sites, dry, groups = site_groups()
    arrays = windows(directory, dry, groups, write)
    data = calculate(sites, dry, groups, arrays)
    for name, rows in data.items():
        body = s.dc.tab(rows)
        target = OUT/name
        if write:
            target.write_bytes(body)
        elif target.read_bytes() != body:
            raise ValueError(f"Changed {name}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--write", action="store_true")
    report = run(**vars(parser.parse_args()))
    print("Checked", sum(map(len, report.values())), "basin and control rows")
