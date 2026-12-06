"""Reconcile Yamagata's field symbols and replay two local station charts."""
import numpy as np
from pyproj import Geod, Transformer
from scipy.optimize import least_squares

from benchmarks.european_airfall import SOURCE, accept, hold, read_csv, record

GEOD = Geod(ellps="WGS84")
FORWARD = Transformer.from_crs(4326, 32654, always_xy=True)
INVERSE = Transformer.from_crs(32654, 4326, always_xy=True)
FOLDER = SOURCE / "shikotsu-1"


def fukushima(rows):
    """Reconstruct summed fall beds in the Tarumizu field survey, Fig. 8."""
    folder = SOURCE / "aira-osumi"
    source = read_csv(folder / "fukushima-controls.csv")
    fwd = Transformer.from_crs(4326, 32652, always_xy=True)
    inv = Transformer.from_crs(32652, 4326, always_xy=True)
    target = np.asarray([fwd.transform(*lonlat(r)) for r in source])
    # Scale bar in the original 776-pixel crop. Fit translation and rotation in metres.
    metres_per_px = 10000 / (209 * 776 / 465)

    def project(points, v):
        delta = (np.asarray(points) - [233, 290]) * [metres_per_px, -metres_per_px]
        c, s = np.cos(v[2]), np.sin(v[2])
        return delta @ [[c, s], [-s, c]] + v[:2]

    pixels = [xy(r)[:2] for r in source]
    start = [*fwd.transform(130.6589, 31.581), 0.016]
    def residuals(v):
        return np.r_[(project(pixels, v) - target).ravel(), (v[2] - 0.016) * 1800]
    fit = least_squares(residuals, start, loss="soft_l1", f_scale=90, xtol=1e-14)
    for station in read_csv(folder / "fukushima-pixels.csv"):
        reading = station["printed_cm"]
        coord = inv.transform(*project(xy(station)[:2], fit.x))
        if GEOD.inv(*coord, *lonlat(station))[2] > 12:
            raise ValueError(f"Tarumizu registration mismatch at {station['id']}")
        r = record(station["id"], "Tarumizu fall section " + station["id"],
                   station["longitude"], station["latitude"], reading, "mapped field-section sum",
                   "Fukushima and Kobayashi (2000), Figs. 4, 6 and 8, §4, p. 232 · https://doi.org/10.18940/kazan.45.4_225")
        if station["selection"] == "use":
            accept(r, "lower_limit" if reading.endswith("+") else "measurement", reading.rstrip("+"),
                   "Sum of the identified basal and intercalated Ōsumi fall layers. The measured stratified and massive Tarumizu current facies are excluded. Local erosion or non-preservation can reduce the preserved fall.")
        else:
            hold(r, "", station["reason"], station["native_match"])
        rows.append(r)


def xy(row):
    return [float(row["x_px"]), float(row["y_px"]), 1.0]


def lonlat(row):
    return [float(row["longitude"]), float(row["latitude"])]


def nagaoka(rows):
    """Locate the actual field symbols in the rotated regional Ōsumi map."""
    folder = SOURCE / "aira-osumi"
    controls = read_csv(folder / "nagaoka-controls.csv")
    forward = Transformer.from_crs(4326, 32652, always_xy=True)
    inverse = Transformer.from_crs(32652, 4326, always_xy=True)
    projected = np.asarray([forward.transform(*lonlat(r)) for r in controls])
    pixels = np.asarray([xy(r) for r in controls])
    for i in range(len(controls)):
        keep = np.arange(len(controls)) != i
        check = np.linalg.lstsq(pixels[keep], projected[keep], rcond=None)[0]
        if np.linalg.norm(pixels[i] @ check - projected[i]) > 1200:
            raise ValueError("Nagaoka graticule check exceeds 1.2 km")
    affine = np.linalg.lstsq(pixels, projected, rcond=None)[0]
    for field in read_csv(folder / "nagaoka-pixels.csv"):
        lon, lat = inverse.transform(*(xy(field) @ affine))
        row = record(field["id"], field["site"], f"{lon:.4f}", f"{lat:.4f}",
                     field["printed_cm"], "regional map field symbol",
                     "Nagaoka (1988), Fig. 17, p. 69, Geographical Reports of Tokyo Metropolitan University 23, 49–122")
        if field["decision"] == "use":
            accept(row, "measurement", field["printed_cm"], field["reason"])
        else:
            hold(row, "", field["reason"], field["accepted_id"])
        rows.append(row)


def yamagata(rows):
    controls = read_csv(FOLDER / "yamagata-controls.csv")
    anchors = [r for r in controls if r["role"] != "field-check"]
    design = np.asarray([xy(r) for r in anchors])
    target_km = np.asarray([FORWARD.transform(*lonlat(r)) for r in anchors]) / 1000
    weights = np.asarray([2. if r["role"] == "landmark" else 1. for r in anchors])[:, None]
    start = np.linalg.lstsq(design, target_km, rcond=None)[0]
    fit = least_squares(lambda v: ((design @ v.reshape(3, 2) - target_km) * weights).ravel(),
                        start.ravel(), loss="soft_l1", f_scale=0.35)
    transform = fit.x.reshape(3, 2)

    def position(r):
        return INVERSE.transform(*(1000 * (xy(r) @ transform)))

    for check in (r for r in controls if r["role"] == "field-check"):
        if GEOD.inv(*position(check), *lonlat(check))[2] > 700:
            raise ValueError("Yamagata registration displaced the independent Bibi field check")
    # Compare against the previous inventory and the new station records before adding map-only points.
    located = [r for r in rows if r["longitude"] and r["latitude"]]
    registration = []
    for s in read_csv(FOLDER / "yamagata-pixels.csv"):
        key, raw, status = s["id"], s["printed_cm"], s["reader_status"]
        center = position(s)
        distance, nearest = min((GEOD.inv(*center, *lonlat(r))[2] / 1000, r["id"]) for r in located)
        ref = f"Yamagata (2000), Fig. 4 p. 448, {key} · https://juen.repo.nii.ac.jp/records/4757"
        r = record(key, f"Spfa-1 field station {key}", *(f"{v:.4f}" for v in center),
                   raw or s["candidate_reading"], "labeled field symbol", ref, s["note"])
        if status == "zero":
            hold(r, "", "Printed zero. The paper gives no inspected recognition threshold at this station.")
        elif status == "unresolved":
            hold(r, "", "Symbol and value overlap other ink. The possible reading is retained for review.")
        elif raw == "600" and nearest == "S060":
            hold(r, "", "Bibi is independently named and described in the text. Use the native field position once.", nearest)
        elif distance <= 3.5:
            hold(r, "", f"Within the registration uncertainty of {nearest} ({distance:.2f} km). An independent historical exposure cannot be established.")
        else:
            accept(r, "measurement", raw, "Individually labeled station on the author's fallout-thickness map. No located earlier station falls within the 3.5 km registration screen.")
        rows.append(r)
        registration.append(dict(id=key, x_px=s["x_px"], y_px=s["y_px"], longitude=r["longitude"],
                                 latitude=r["latitude"], raw_cm=raw, possible_reading=s["candidate_reading"],
                                 nearest_record=nearest, nearest_km=f"{distance:.3f}", decision=r["decision"]))
    return registration


def check_local_charts(rows):
    controls = read_csv(FOLDER / "local-map-controls.csv")
    sites = {r["id"]: r for r in rows}
    for section in read_csv(FOLDER / "guide-scaled-sections.csv"):
        height = int(section["base_y_px"]) - int(section["top_y_px"])
        bar = int(section["bar_bottom_y_px"]) - int(section["bar_top_y_px"])
        # Allow a pixel of ambiguity in both measured spans, then round the ceiling up to 10 cm.
        ceiling = 10 * int(np.ceil((height + 1) * int(section["bar_cm"]) / (bar - 1) / 10))
        if not str(ceiling) == section["ceiling_cm"] == sites[section["id"]]["value_cm"]:
            raise ValueError(f"Printed section disagrees with the archived ceiling at {section['id']}")
    oka = [r for r in controls if r["map"] == "Oka Fig. 3"]
    anchors = [r for r in oka if r["role"] == "anchor"]

    def pixel(r):
        x, y, _ = xy(r)
        return complex(x, -y)

    z = np.asarray([pixel(r) for r in anchors])
    target = [complex(*FORWARD.transform(*lonlat(r))) for r in anchors]
    a, b = np.linalg.lstsq(np.column_stack((z, np.ones(len(z)))), target, rcond=None)[0]

    def bridge(r):
        p = a * pixel(r) + b
        return INVERSE.transform(p.real, p.imag)

    for t in oka:
        if GEOD.inv(*bridge(t), *lonlat(t))[2] > 20:
            raise ValueError("Oka station control residual exceeds 20 m")
    tomari = [r for r in controls if r["map"] == "HEPCO p. 268"]
    plant = next(r for r in tomari if r["role"] == "anchor")
    x0, y0, _ = xy(plant)

    def offshore(r):
        x, y, _ = xy(r)
        bearing = np.degrees(np.arctan2(x - x0, y0 - y))
        metres = np.hypot(x - x0, y0 - y) * 20000 / 116
        return GEOD.fwd(*lonlat(plant), bearing, metres)[:2]

    for t in tomari:
        if GEOD.inv(*offshore(t), *lonlat(t))[2] > 2500:
            raise ValueError("Offshore chart disagrees with the independent coastal checks")
    for s in read_csv(FOLDER / "local-map-stations.csv"):
        position = bridge(s) if s["id"] == "OKA-L1" else offshore(s)
        if GEOD.inv(*position, *lonlat(sites[s["id"]]))[2] > 10:
            raise ValueError(f"Station chart disagrees with the archived position for {s['id']}")
