"""Check the graticules of Miyaji (1988) against Fuji vents and Lake Yamanaka."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from pyproj import Geod, Transformer

from benchmarks.european_airfall import read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_sources import FOLDER, centre, crater_rims

HISTORY = FOLDER/"history"
DIGESTS = {
    "chronology.csv": "c17c9fd22079c4e0e0188b6699dc234198ba3bf6a5e5487b89d497c2ca07d875",
    "revisions.json": "93edda09abf79e04361e0ebcf2c4f424538b04c5e5185074250df7ba81278ec1",
    "context-map.json": "2d6f74a35b33ac91ed72a4d4149537ae3881a77f73ed31f8809193e1f89f3c83",
    "context-references.json": "d7891fe431e7b827075a97a85a17cdfeec0e1d0be7bde628c4e6203d06252d9a",
    "context-sections.json": "bd9a2b52f4c050d4ab4646f1b6f7dfcad44424fee0f3358af509ad7b98e522ba",
    "context-sites.csv": "f38acf7bc8cc372ec24a2584484c10028259b2fcf4c5359a68c78b0ead96ca4f",
    "koyama-terrain.json": "f40a018ec0d84380067e140a77dc11592a573bb34f97796d50b4edd8e82b434c",
    "ohnuma-logs.csv": "89f12de92dac23ab144b2834f1432ef247ba591d5d8961c3a7e85f8647cc1638",
    "ohnuma.json": "139d304d1e16c3e6f72b3b45cead7d14300fc4eed4ad188ad0971d2f54c81d75",
    "ohnuma-registration.json": "5e0f1923c92e60c6b6f9f16dfadac98ed8dc73002f56d5ab284e07cabafcb008",
    "miyaji-marks.csv": "9af2648c2e40c6ca2fc5080d9c0760fd43c29bde69ced6030641d835dabd5121",
    "miyaji-logs.csv": "329767e4c057cdc5ec0d7dfca34eda4d91b24d83f89e92813b076502534b0cd8",
    "yamanaka-source.json": "de253c817940321aef8710d425c4e889b41bdb1d77e25c8729a16794c07bfd4f",
    "yamanaka.csv": "86c699faf0390301e42e347d950b84358e75f9a0cccbb4d2943e1fae6bdade7a",
}
TOKYO = Geod(ellps="bessel")
# Freeze the EPSG:4301 to WGS84 geocentric translation. A local PROJ grid
# installation must not alter these coordinates or the datum perturbation.
PIPELINE = (
    "proj=pipeline step proj=unitconvert xy_in=deg xy_out=rad step proj=push v_3 "
    "step proj=cart ellps=bessel step proj=helmert x=-146.414 y=507.337 z=680.507 "
    "step inv proj=cart ellps=WGS84 step proj=pop v_3 step proj=unitconvert xy_in=rad xy_out=deg"
)
TO_WGS84 = Transformer.from_pipeline(PIPELINE)


def verify_hashes():
    for filename, expected in DIGESTS.items():
        if sha256((HISTORY/filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Historical source changed: {filename}")


@dataclass(frozen=True)
class Frame:
    longitude: float
    latitude: float
    meridian: tuple
    parallel: tuple
    ten_km: tuple
    scan_ppi: tuple
    summit: tuple
    hoei: tuple
    lake: tuple = ()

    def scale(self):
        left, right = self.ten_km
        dx = 10000/math.dist(left, right)
        return dx, dx*self.scan_ppi[0]/self.scan_ppi[1]

    def local(self, x, y):
        """Signed offsets from the printed meridian and parallel at this mark."""
        dx, dy = self.scale()
        (x0, y0), (x1, y1) = self.meridian
        (x2, y2), (x3, y3) = self.parallel
        e = dx*(x-x0-(x1-x0)*(y-y0)/(y1-y0))
        n = dy*(y2-y+(y3-y2)*(x-x2)/(x3-x2))
        return e, n

    def locate(self, x, y, *, tokyo=True):
        """Local azimuthal approximation. Unknown printed datum is tested twice."""
        east, north = self.local(x, y)
        a = math.degrees(math.atan2(east, north))
        geod = TOKYO if tokyo else GEOD
        lon, lat, _ = geod.fwd(self.longitude, self.latitude, a, math.hypot(east, north))
        return TO_WGS84.transform(lon, lat) if tokyo else (lon, lat)

    def project(self, lon, lat):
        """Return the map pixels implied by the same graticule, for visual overlays."""
        ll = TO_WGS84.transform(lon, lat, direction="INVERSE")
        a, _, d = TOKYO.inv(self.longitude, self.latitude, *ll)
        zero = np.asarray(self.local(0, 0))
        mat = np.column_stack([self.local(1, 0), self.local(0, 1)])-zero[:, None]
        offset = d*np.array([math.sin(math.radians(a)), math.cos(math.radians(a))])
        return tuple(np.linalg.solve(mat, offset-zero))


# Opposite graticule ticks in zero-based native pixels. For Figure 5, refer
# to the stated panel crops. The summit and Hōei vent points are checks only.
FRAMES = {
    "index": Frame(138.75, 35+10/60, ((1149, 542), (1147, 2609)), ((340, 2185), (2075, 2188)),
                   ((535, 2570), (943, 2570)), (348, 347), (1089, 1326), (1144, 1400),
                   ((1534, 1045), (1555, 1032), (1622, 1047), (1673, 1066), (1706, 1030),
                    (1721, 1055), (1685, 1096), (1621, 1127), (1578, 1096))),
    "yu": Frame(138.75, 35+20/60, ((391, 76), (401, 1179)), ((58, 803), (1565, 804)),
                ((206, 1162), (594, 1160)), (352, 348), (340, 700), (385, 769),
                ((752, 431), (764, 417), (845, 435), (887, 451), (909, 415), (934, 435),
                 (889, 482), (834, 503), (790, 477))),
    "os": Frame(138+40/60, 35+20/60, ((486, 72), (486, 995)), ((48, 424), (816, 423)),
                ((380, 961), (766, 959)), (352, 348), (721, 319), (768, 388)),
}


def lake_runs(copies: Path):
    """Extract a minimal replayable shoreline proxy from local GSI DEM files."""
    from scipy.ndimage import label

    info = json.loads((HISTORY/"yamanaka-source.json").read_text())
    values = {}
    for r in info["members"]:
        x, y = map(int, r["tile"].removesuffix(".txt").split("/")[-2:])
        p = copies/f"dem-14-{x}-{y}.txt"
        if sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"GSI has changed this tile: {x}/{y}")
        cell = np.genfromtxt(p, delimiter=",") == 980.5
        if cell.shape != (256, 256) or cell.sum() != r["n980"]:
            raise ValueError("Unexpected Lake Yamanaka elevations")
        values[x, y] = cell
    xs, ys = map(lambda v: sorted(set(v)), zip(*values))
    mask = np.block([[values[x, y] for x in xs] for y in ys])
    components, _ = label(mask)
    chosen = np.bincount(components.ravel())[1:].argmax()+1
    y, x = np.where(components == chosen)
    rows = ["y,left,right"]
    for row in np.unique(y):
        cells = x[y == row]+256*xs[0]
        for group in np.split(cells, np.where(np.diff(cells) > 1)[0]+1):
            rows.append(f"{row+256*ys[0]},{group[0]},{group[-1]}")
    return ("\n".join(rows)+"\n").encode()


def lake_boundary():
    """Global 14/256 tile cell centres on the inside edge of the lake mask."""
    cells = {(x, int(r["y"])) for r in read_csv(HISTORY/"yamanaka.csv")
             for x in range(int(r["left"]), int(r["right"])+1)}
    if len(cells) != 103622:
        raise ValueError("Incomplete lake area")
    edge = [(x, y) for x, y in cells if any((x+a, y+b) not in cells for a, b in
                                             ((1, 0), (-1, 0), (0, -1), (0, 1)))]
    x, y = np.asarray(sorted(edge)).T
    n = 2**14 * 256
    return (x+.5)*360/n-180, np.degrees(np.arctan(np.sinh(np.pi*(1-2*(y+.5)/n))))


def receipt():
    verify_hashes()
    rings = crater_rims(include_hoei=True)
    shore = lake_boundary()
    checks = []
    for key, f in FRAMES.items():
        targets = [("C036 summit", f.summit, centre(rings[56])),
                   ("C001 main crater", f.hoei, centre(rings[82]))]
        if key == "index":
            targets.append(("Suginasawa 573 / Loc. 115", (1583, 1281), (138.86666, 35.37375)))
        elif key == "yu":
            targets.append(("Suginasawa 94 cm / Loc. 115", (808.1, 656.1), (138.86666, 35.37375)))
        for datum in ("Tokyo", "WGS84"):
            for name, pixel, site in [*targets, *((f"shore {i}", v, None) for i, v in enumerate(f.lake, 1))]:
                lon, lat = f.locate(*pixel, tokyo=datum == "Tokyo")
                if site:
                    nearest = site
                else:
                    # This measures the distance to a curve, not to a known point.
                    _, _, d = GEOD.inv(np.full_like(shore[0], lon), np.full_like(shore[1], lat), *shore)
                    nearest = tuple(float(c[np.argmin(d)]) for c in shore)
                error = GEOD.inv(*nearest, lon, lat)[2]
                checks.append(dict(panel=key, source_datum=datum, check=name, pixel=pixel,
                                   printed_position=[round(lon, 7), round(lat, 7)],
                                   reference=[round(v, 7) for v in nearest], residual_m=round(error, 1)))
                if datum == "Tokyo" and math.dist(f.project(lon, lat), pixel) > .02:
                    raise ValueError(f"Graticule inversion failed at {key}/{name}")
    return dict(pipeline=PIPELINE, frames={k: dict(**asdict(f), metres_per_pixel=f.scale())
                                          for k, f in FRAMES.items()}, checks=checks)
