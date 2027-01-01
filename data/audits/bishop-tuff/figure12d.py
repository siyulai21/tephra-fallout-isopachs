"""Replay the regional Bishop crosswalk. Optional local PDF and output PNG paths."""
import csv
import sys
from pathlib import Path

import numpy as np
from pyproj import Proj

# Fig. 12D has a curved graticule but no declared projection. Use a US Albers
# approximation in km and fit scale, rotation, shear and translation to the scan.
albers = Proj(proj="aea", lon_0=-100, lat_0=37.5, lat_1=29.5, lat_2=45.5,
              datum="WGS84", units="km")


def main():
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    pixels = np.array([[float(r["X"]), float(r["Y"]), 1] for r in rows])
    for role in ("grid", "check"):
        mask = [r["Role"] == role for r in rows]
        km = np.array([albers(float(r["Longitude"]), float(r["Latitude"]))
                       for r in rows if r["Role"] == role])
        if role == "grid":
            matrix = np.linalg.lstsq(pixels[mask], km, rcond=None)[0]
            print(matrix)
        error = np.linalg.norm(pixels[mask] @ matrix - km, axis=1)
        print(role, len(error), "km RMS, max", np.sqrt(np.mean(error**2)), error.max())
    for row, xy in zip(rows, pixels @ matrix):
        if row["Role"] == "group":
            lon, lat = albers(*xy, inverse=True)
            print(f"{lat:6.2f} {lon:7.2f}", row["Association"])
    if len(sys.argv) == 3:
        import fitz

        with fitz.open(sys.argv[1], filetype="pdf") as doc:
            page = doc[18]
            for r, (x, y, _) in zip(rows, pixels):
                color = {"group": (1, 0, 0), "check": (0, 0, 1), "grid": (0, .6, 0)}
                page.draw_circle((290 + x / 4, 143 + y / 4), 2, color=color[r["Role"]], width=.35)
            page.get_pixmap(matrix=fitz.Matrix(4, 4), clip=fitz.Rect(290, 143, 550, 421)).save(sys.argv[2])


if __name__ == "__main__":
    main()
