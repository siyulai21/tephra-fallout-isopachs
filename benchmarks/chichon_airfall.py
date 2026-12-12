"""Restore Carey and Sigurdsson's 1982 El Chichón B fall from the IAVCEI site table."""
import argparse
from decimal import Decimal
from hashlib import sha256

from pyproj import Geod, Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, record
from benchmarks.japanese_caldera_airfall import publication_files

SLUG = "el-chichon-1982"
STEM = SLUG + "-carey-1986"
DEFINITION = ("El Chichón, phase beginning 4 April 1982 at 01:35 UTC (3 April local). "
              "Plinian airfall unit B of Carey and Sigurdsson, excluding A-1, C and current deposits.")
FILES = {
    "thickness.txt": "fe2eb84c1d8241fa5e332493eadd4dde6440c954e65c15e87630bb8572828089",
    "EC_vent.txt": "975ca5b5ca26ccf778f5ec947692aac6e0c614f26dff063604cdce4cb9a7853d",
    "EC_wind.txt": "fd6dc560eca2d10e4fe9a5c0e12b8517c7f98505bb39215b9c7158d29ed28cd1",
}
GEOD = Geod(ellps="WGS84")
TO_GEOGRAPHIC = Transformer.from_crs(32615, 4326, always_xy=True)
NULL_LINES = {6, 7, 8, 11, 17, 18}
REVIEW = {
    48: ("The projected position lies 922 m north of the explicit DMS location. Use the "
         "reported DMS pair throughout the series. The local thickness is unambiguous."),
    49: ("Nearest reported bed, 140 mm. The compiler assigns it to fall B. No component "
         "sum or separate flow thickness is added."),
    50: ("The largest site thickness, 200 mm, is recorded east of the vent among other "
         "thick proximal B beds. Its two position fields agree."),
    74: ("Isolated WSW entry. Longitude and projected easting agree, and Engwell et al. "
         "(2015) Fig. 5 shows this station. No independent field log fixes the locality."),
}


def source(name):
    path = SOURCE / SLUG / name
    if sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Source file changed: {name}")
    return path.read_text(encoding="ascii").splitlines()


def degrees(deg, minute, second):
    if not (0 <= int(minute) < 60 and 0 <= int(second) < 60):
        raise ValueError("Invalid angle in field coordinates")
    magnitude = abs(int(deg)) + int(minute) / 60 + int(second) / 3600
    return -magnitude if deg.startswith("-") else magnitude


def field_rows():
    lines = source("thickness.txt")
    if lines[4].split() != "Thickness(mm) Lat(N) Min Sec Easting Long(W) Min Sec Northing".split():
        raise ValueError("Unknown B fall table columns")
    rows = []
    for number, line in enumerate(lines[5:], 6):
        mm, lat_d, lat_m, lat_s, east, lon_d, lon_m, lon_s, north = line.split()
        lat = degrees(lat_d, lat_m, lat_s)
        lon = degrees(lon_d, lon_m, lon_s)
        # The supplied northings contain a 10,000,000 m offset even at 17° N.
        projected = TO_GEOGRAPHIC.transform(float(east.replace(",", "")),
                                            float(north.replace(",", "")) - 10_000_000)
        delta = GEOD.inv(lon, lat, *projected)[2]
        consistent = 921 < delta < 923 if number == 48 else delta < 0.002
        if not consistent:
            raise ValueError(f"Unreviewed discrepancy at line {number}")
        cm = format(Decimal(mm) / 10, "f")
        if (number in NULL_LINES) != (Decimal(mm) == 0) or Decimal(mm) < 0:
            raise ValueError(f"Unexpected thickness at line {number}")
        classification = "B fall, no ash observed" if number in NULL_LINES else "B fall, measured"
        row = record(f"ECB-{number:03}", f"Carey line {number}", f"{lon:.9f}", f"{lat:.9f}", cm,
                     classification, f"IAVCEI thickness.txt line {number}, Carey and Sigurdsson (1986), B fall.")
        row.update(source_line=number, source_mm=mm, lat_deg=lat_d, lat_min=lat_m, lat_sec=lat_s,
                   lon_deg=lon_d, lon_min=lon_m, lon_sec=lon_s, easting=east, northing=north,
                   projected_lon=f"{projected[0]:.9f}", projected_lat=f"{projected[1]:.9f}",
                   coordinate_difference_m=f"{delta:.4f}")
        if number in NULL_LINES:
            hold(row, "inspected_no_bed", "Zero in the B table. Engwell et al. (2015) Fig. 5 "
                 "identifies no ash observed. No recognition threshold or minimum recovery "
                 "is established for this locality. No numerical upper bound.")
        else:
            accept(row, "measurement", cm, REVIEW.get(
                number, "Local positive thickness in the B fall table supplied by Steve Carey."))
        rows.append(row)
    if len(rows) != 69 or len({(r["longitude"], r["latitude"]) for r in rows}) != 69:
        raise ValueError("Incomplete or duplicated Carey site inventory")
    return rows


def build():
    _, lat, lon = source("EC_vent.txt")[2].split()
    if not (lat.endswith("N") and lon.endswith("W")):
        raise ValueError("Check the vent hemispheres")
    vent = (-float(lon[:-1]), float(lat[:-1]))
    source("EC_wind.txt")
    data = ROOT / "data/inputs"
    return publication_files(SLUG, vent, DEFINITION, field_rows(), data / f"{STEM}-reported.csv",
                             data / f"{STEM}-fitting.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source replay disagrees with {path}")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
