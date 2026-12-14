"""Partition the signed Calbuco Earth integrals by initial WGS84 bearing and radius."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from benchmarks.andes_calbuco import AUDIT, GEOD, INPUT, VENT
from benchmarks.andes_calbuco_sensitivity import effective_mode, reference
from benchmarks.european_airfall import json_bytes, read_csv
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.models.wrapped_angular.integrate import PROBABILITIES, RULES
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256

OUT = AUDIT / "direction"
DATA = "2ff3db38a8990ee30e47d4ffaf07261c30d164395f04deae9857fc4d2f75217b"
ENGINE = "f104a51ba67da750a11540bbcc0d5792bba14d3eff5cfaca8c2699b728581d29"
SIGNED = {"posterior.npz": "fd4ad09e8e0b37f63e84a09bb723306e1e1adba6722955a57f036b18042cba77",
          "earth-integrals.json": "77e455bd6862873140ad20065e2f444c8c13bc4bebcb3ec3d2e06d356a9a6ed8"}
DOMAIN = EarthDomain.wgs84(VENT[1])
INVERSE = make_laea_transform(*VENT)[1]
LABELS = ("q25", "median", "q75")
DENSE = 32


def source():
    data, meta = audited_data(INPUT)
    if meta["input_sha256"] != DATA or len(data.xy) != 205:
        raise ValueError("Calbuco input changed")
    stations = read_csv(INPUT)
    ranked = sorted((GEOD.inv(*VENT, float(r["Lon"]), float(r["Lat"]))[0] % 360, r["EvidenceID"])
                    for r in stations)
    gap, a, b = max(((right[0]-left[0]) % 360, left, right)
                    for left, right in zip(ranked, ranked[1:]+ranked[:1], strict=True))
    if (a[1], b[1]) != ("V-Chile_n.a.9", "V-627") or not 238.9 < gap < 239.1:
        raise ValueError("Different largest open bearing interval")
    raw = (AUDIT / "archive-sites.json").read_bytes()
    archive = []
    for p in json.loads(raw)["sites"]:
        az, _, distance = GEOD.inv(*VENT, p["longitude"], p["latitude"])
        if 0 < (az-a[0]) % 360 < gap:
            archive.append(dict(id=p["id"], reading=p["reading"], bearing_deg=az % 360,
                                distance_km=distance/1000))
    edges = np.unique([0., 3., 30., 300., DOMAIN.rho(data.xy).max(), DOMAIN.rho_max])
    header = dict(input_sha256=DATA, engine_sha256=ENGINE, signed_sha256=SIGNED, vent=list(VENT),
                  archive_sha256=sha256(raw).hexdigest(), archive_in_gap=archive,
                  angle_deg=gap, start_id=a[1], start_deg=a[0], end_id=b[1], end_deg=b[0],
                  annulus_edges_km=edges.tolist(), angular_subdivisions=DENSE)
    return data, meta, header


def signed_field(folder, data, meta):
    if engine_sha256() != ENGINE:
        raise ValueError("Use the signed 8d94fc05 engine for a field replay")
    for name, digest in SIGNED.items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed Calbuco packet member {name}")
    post, detail, earth = reference(folder, meta, effective_mode(data))
    if (detail["training_rows"] != data.row_ids.tolist() or post.source is not None
            or not earth["passed"] or tuple(earth["probabilities"]) != PROBABILITIES):
        raise ValueError("Changed training set, source, or integration")
    return post, earth


def directions(rho, theta):
    x = rho*np.cos(theta)*DOMAIN.axis_scale
    y = rho*np.sin(theta)/DOMAIN.axis_scale
    lon, lat = INVERSE.transform(x, y)
    if np.ndim(theta) == 0:
        return GEOD.inv(*VENT, lon, lat)[0] % 360
    def centre(pair):
        return tuple(np.full_like(x, v, dtype=float) for v in pair)
    azimuth = GEOD.inv(*centre(VENT), lon, lat)[0] % 360
    opposite = (VENT[0]+180., -VENT[1])
    clearance = GEOD.inv(*centre(opposite), lon, lat)[2]/1000
    return azimuth, clearance


def wrapped_change(value):
    return (value+180) % 360-180


def boundary(rho, n, phase, start, end):
    """Check orientation *before* solving for the two crossing edges.

    The ellipsoidal inverse geodesic near an antipode can lose the radial
    winding. Unresolved mass is carried through instead of assigning bearings.
    """
    step = 2*np.pi/n
    angles = phase + np.arange(n*DENSE)/DENSE
    bearing, clearance = directions(rho, step*angles)
    increments = wrapped_change(np.roll(bearing, -1)-bearing)
    nodes = bearing[::DENSE]
    mask = ((nodes-start) % 360 < (end-start) % 360) & (nodes != start)
    edge = np.flatnonzero(mask != np.roll(mask, -1))
    dense = (bearing-start) % 360 < (end-start) % 360
    dense_edge = np.flatnonzero(dense != np.roll(dense, -1))
    minimum = float(np.min(clearance))
    closed = float(increments.sum()/360)
    valid = (np.isfinite(increments).all() and np.isfinite(minimum) and minimum > 150
             and (increments < 0).all() and increments.min() > -90 and abs(closed+1) < 1.e-8
             and len(edge) == 2 and np.array_equal(edge, dense_edge//DENSE)
             and not np.any(np.isin(nodes, [start, end])))
    meta = dict(valid=bool(valid), sampled_antipode_km=minimum, winding=closed,
                max_bearing_step_deg=float(abs(increments).max()), n_edges=len(edge))
    cuts = {}
    if valid:
        for i in edge:
            # Chart angle increases counter-clockwise. WGS84 bearings decrease.
            name, target = ("leave", start) if mask[i] else ("enter", end)
            def offset(f):
                return wrapped_change(directions(rho, step*(phase+i+f))-target)
            if not (0 < offset(0) < 90 and -90 < offset(1) < 0):
                meta["valid"] = False
                break
            f = brentq(offset, 0., 1., xtol=1.e-12)
            if abs(offset(f)) > 1.e-6:
                meta["valid"] = False
                break
            cuts[name] = (int(i), f)
    for name in ("enter", "leave"):
        i, f = cuts.get(name, (-1, -1.)) if meta["valid"] else (-1, -1.)
        meta.update({name+"_left": i, name+"_fraction": f})
    return meta, mask


def geometry(header):
    edges = header["annulus_edges_km"]
    for index, (order, n, phase) in enumerate(RULES):
        for annulus, (xy, area) in enumerate(earth_cells(DOMAIN, edges, order, n, 8.0, phase)):
            radii = DOMAIN.rho(xy).reshape(order, n)
            if not np.allclose(radii, radii[:, :1], atol=1.e-10, rtol=1.e-12):
                raise ValueError("Changed ring geometry")
            for j in range(order):
                sl = slice(n*j, n*(j+1))
                if not np.all(area[sl] == area[n*j]):
                    raise ValueError("Unequal angular weights within a radial ring")
                rho = float(radii[j, 0])
                audit, mask = boundary(rho, n, phase, header["start_deg"], header["end_deg"])
                info = dict(rule=index, annulus=annulus, ring=j, rho_km=rho, n=n, node_area_km2=area[n*j],
                            gap_nodes=int(mask.sum()) if audit["valid"] else -1, **audit)
                yield info, xy[sl], mask


def records(post, grid):
    _, points, _ = zip(*grid, strict=True)
    xy = np.concatenate(points)
    values = np.concatenate([np.exp(post.quantiles(xy[i:i+96], PROBABILITIES)).T
                             for i in range(0, len(xy), 96)])
    cursor = 0
    for r, _, mask in grid:
        n = r["n"]
        mass = values[cursor:cursor+n]*r["node_area_km2"]*1.e-5
        cursor += n
        row = dict(r)
        for k, label in enumerate(LABELS):
            m = mass[:, k]
            row[label+"_total"] = m.sum()
            row[label+"_centre"] = m[mask].sum() if r["valid"] else 0.
            for name in ("enter", "leave"):
                j = r[name+"_left"]
                for shift, side in enumerate(("a", "b")):
                    row[f"{label}_{name}_{side}"] = m[(j+shift) % n] if r["valid"] else 0.
        yield row
    if cursor != len(values):
        raise ValueError("Unused map nodes")


def gap_mass(rows, key):
    """Correct whole-node allocation by integrating a linear arc on each crossed segment."""
    centre = rows[key+"_centre"]
    result = centre.copy()
    for name in ("enter", "leave"):
        a, b = (rows[f"{key}_{name}_{side}"] for side in ("a", "b"))
        f = rows[name+"_fraction"]
        left = a*f + (b-a)*f*f/2
        # For a crossing from inside to outside, replace a/2 with the integral
        # to f. For the opposite crossing use the complementary correction.
        result += (1 if name == "leave" else -1)*(left-a/2)
    return result


def partition(rings):
    """Summarize absolute km³ and global shares. Bound the contribution of skipped rings."""
    high = int(rings.annulus.max())
    for rule, bundle in rings.groupby("rule"):
        for key in LABELS:
            total = bundle[key+"_total"].sum()
            mass = bundle[key+"_total"]
            inside = gap_mass(bundle, key)
            if ((mass < 0).any() or (~np.isfinite(inside)).any() or (inside < 0).any() or (inside > mass).any()):
                raise ValueError("Invalid bearing allocation")
            centre = bundle[key+"_centre"]
            unresolved = mass.where(~bundle.valid, 0.)
            if not (inside[~bundle.valid] == 0).all():
                raise ValueError("Unresolved nodes contributed to the assigned gap")
            keys = {**{f"ring-{j}": bundle.annulus == j for j in range(high+1)},
                    "within-max": bundle.annulus < high, "all": bundle.annulus <= high}
            for band, select in keys.items():
                m, p, c, u = (x[select].sum() for x in (mass, inside, centre, unresolved))
                yield dict(rule=rule, target=key, band=band, total_km3=m, gap_km3=p, other_km3=m-p-u,
                           unresolved_km3=u, whole_node_gap_km3=c, fraction_all=m/total,
                           gap_fraction_all=p/total, gap_upper_fraction_all=(p+u)/total)


def table(frame):
    return frame.to_csv(index=False, float_format="%.16g", lineterminator="\n").encode()


def closure(records, signed):
    for (rule, annulus), group in records.groupby(["rule", "annulus"]):
        expected = signed["rules"][rule]["annulus_quartile_volumes_km3"][annulus]
        np.testing.assert_allclose([group[k+"_total"].sum() for k in LABELS], expected, rtol=1e-9, atol=0.)


def build(folder):
    data, meta, header = source()
    post, earth = signed_field(folder, data, meta)
    grid = list(geometry(header))
    print("Checked geometry", len(grid), "rings, CPU", time.process_time(), flush=True)
    rows = pd.DataFrame(list(records(post, grid)))
    closure(rows, earth)
    fields = {"rings.csv": table(rows), "partition.csv": table(pd.DataFrame(list(partition(rows))))}
    packet = dict(**header, nodes=int(rows.n.sum()), rings=len(rows), invalid=int((~rows.valid).sum()),
                  annulus_quartile_volumes_km3=[r["annulus_quartile_volumes_km3"] for r in earth["rules"]],
                  sha256={name: sha256(body).hexdigest() for name, body in fields.items()})
    return {**fields, "direction.json": json_bytes(packet)}


FROZEN_PARTITION = "9ebfffda23f8a58f632bf825b197dfa0155f759036d85e5e6c29552e3858a13a"


def compare_geodesics(header, packet):
    """Compare only recomputed WGS84 inverse results, never keys or stored data."""
    differences = []

    def compare(local, stored, keys, label):
        copy = dict(local)
        for k in keys:
            delta = local[k] - stored[k]
            # Absolute limits in degrees and km. Never wrap a changed endpoint.
            if not abs(delta) <= 1.e-10:
                raise ValueError(f"Changed geometry at {label}.{k}: {delta!r}")
            if delta:
                differences.append(f"{label}.{k} {delta:+.8g}")
            copy[k] = stored[k]
        return copy

    records, expected = header["archive_in_gap"], packet["archive_in_gap"]
    if [r["id"] for r in records] != [r["id"] for r in expected]:
        raise ValueError("Changed geometry or station order inside gap")
    result = compare(header, packet, ("angle_deg", "start_deg", "end_deg"), "gap")
    result["archive_in_gap"] = [
        compare(r, t, ("bearing_deg", "distance_km"), r["id"])
        for r, t in zip(records, expected, strict=True)
    ]
    if differences:
        warnings.warn("Calbuco geodesic roundoff, local minus archived: " + ", ".join(differences),
                      RuntimeWarning, stacklevel=2)
    return result


def check_header(raw, header, *, archived):
    # Keep all three files byte-locked. Test reconstructed distances and
    # bearings separately from exact metadata and node membership.
    if archived and sha256(raw).hexdigest() != FROZEN_PARTITION:
        raise ValueError("Changed archived directional receipt")
    packet = json.loads(raw)
    if archived:
        local = header["annulus_edges_km"]
        stored = packet["annulus_edges_km"]
        if len(local) != 6 or not abs(local[4] - stored[4]) <= 8 * math.ulp(stored[4]):
            raise ValueError("Different outer survey radius")
        header = {**header, "annulus_edges_km": [*local[:4], stored[4], local[5]]}
        header = compare_geodesics(header, packet)
    for k, v in header.items():
        if packet[k] != v:
            raise ValueError(f"Changed geometry or data edition at {k}: {v!r} != {packet[k]!r}")
    return packet


def check_grid(rows, grid):
    """Compare the reconstructed cuts on the integration disk, including their effect on mass."""
    discrete = ["rule", "annulus", "ring", "n", "gap_nodes", "valid", "n_edges", "enter_left", "leave_left"]
    for key in discrete:
        if not np.array_equal(rows[key], grid[key]):
            raise ValueError("Changed node or cut identity at " + key)
    cuts = ["enter_fraction", "leave_fraction"]
    other = [k for k in grid if k not in cuts + ["max_bearing_step_deg"]]
    pd.testing.assert_frame_equal(rows[other], grid[other], rtol=1e-8, atol=1.e-9, check_dtype=False)
    # PROJ versions differ in the inverse projection near the centre.
    delta = abs(rows.max_bearing_step_deg - grid.max_bearing_step_deg)
    if not ((delta <= 1.e-5) & (grid.max_bearing_step_deg < 0.16)).all():
        raise ValueError("Changed bearing spacing")
    check = rows.copy()
    for key in cuts:
        delta = abs(rows[key] - grid[key])
        arc_m = delta * 2000 * np.pi * rows.rho_km / rows.n
        if not (grid[key].between(0., 1.) & (delta <= 0.002) & (arc_m <= 0.01)).all():
            raise ValueError("Changed bearing cut " + key)
        check[key] = grid[key]
    # Keep the archived node masses. Evaluate every band with the local cuts.
    left, right = (pd.DataFrame(list(partition(t))) for t in (rows, check))
    pd.testing.assert_frame_equal(left, right, rtol=0., atol=2.e-8)


def verify(folder, *, archived=True):
    _, _, header = source()
    packet = check_header((folder / "direction.json").read_bytes(), header, archived=archived)
    for name in ("rings.csv", "partition.csv"):
        if sha256((folder / name).read_bytes()).hexdigest() != packet["sha256"][name]:
            raise ValueError("Changed directional output")
    rows = pd.read_csv(folder / "rings.csv")
    if (len(rows), rows.n.sum(), (~rows.valid).sum()) != (packet["rings"], packet["nodes"], packet["invalid"]):
        raise ValueError("Changed ring counts")
    closure(rows, {"rules": [{"annulus_quartile_volumes_km3": v} for v in packet["annulus_quartile_volumes_km3"]]})
    grid = pd.DataFrame([r for r, _, _ in geometry(header)])
    if archived:
        check_grid(rows, grid)
    else:
        pd.testing.assert_frame_equal(rows[grid.columns], grid, rtol=1e-8, atol=1.e-9, check_dtype=False)
    calculated = pd.DataFrame(list(partition(rows)))
    target = pd.read_csv(folder / "partition.csv")
    pd.testing.assert_frame_equal(calculated, target, rtol=1e-9, atol=1.e-12, check_dtype=False)
    return packet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--principal", type=Path)
    parser.add_argument("--output", default=OUT, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.principal:
        for name, body in build(args.principal).items():
            path = args.output / name
            if args.verify:
                if path.read_bytes() != body:
                    raise ValueError(f"Directional replay differs at {name}")
            else:
                args.output.mkdir(exist_ok=True, parents=True)
                path.write_bytes(body)
    elif not args.verify:
        parser.error("Supply --principal or --verify")
    result = verify(args.output, archived=args.principal is None)
    print("Checked", result["nodes"], "nodes,", result["invalid"], "unassigned rings", flush=True)
