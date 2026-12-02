"""Register the two Campanian site maps and rebuild numbered marker sheets."""
import math
from pathlib import Path

import numpy as np
from pyproj import Geod

from benchmarks.european_airfall import ROOT, read_csv, csv_bytes

FOLDER = ROOT / "data/audits/Campanian-Ignimbrite/second-review/figures"
G = Geod(ellps="WGS84")


def distance(a, b):
    return round(abs(G.inv(*a, *b)[2]) / 1000, 3)


def register(picks, stations):
    pixels = np.array([[float(p["fig1_x"]), float(p["fig1_y"]), 1] for p in picks])
    indices = [i for i, p in enumerate(picks) if p["match"]]
    geo = np.array([stations[picks[i]["match"]] for i in indices])
    controls = pixels[indices]

    def solve(mask):
        matrix, _, rank, _ = np.linalg.lstsq(controls[mask], geo[mask], rcond=None)
        if rank != 3:
            raise ValueError("Degenerate affine calibration")
        return matrix

    matrix = solve(slice(None))
    star = [854, 1424, 1] @ matrix
    result = []
    for i, p in enumerate(picks):
        predicted = pixels[i] @ matrix
        check = loo = polar = ""
        if i in indices:
            actual = stations[p["match"]]
            check = distance(predicted, actual)
            loo = distance(pixels[i] @ solve(np.array(indices) != i), actual)
        if p.get("bearing_deg"):
            dest = G.fwd(*star, float(p["bearing_deg"]), 1000 * float(p["distance_km"]))
            polar = distance(predicted, dest[:2])
        result.append(dict(profile=p["profile"], longitude=round(predicted[0], 4),
                           latitude=round(predicted[1], 4), control=p["match"],
                           residual_km=check, leave_one_out_km=loo, polar_difference_km=polar))
    return result


def registration():
    stations = {r["id"]: (float(r["longitude"]), float(r["latitude"]))
                for r in read_csv(FOLDER.parents[1] / "localities.csv") if r["latitude"]}
    lake = read_csv(FOLDER / "lake.csv")
    out = register(read_csv(FOLDER / "profiles.csv"), stations)
    stations = {r["profile"]: (float(r["lon"]), float(r["lat"])) for r in lake if r["match"]}
    return out + register(lake, stations)


def plates():
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import get_data_path
    fontpath = Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"

    def label(draw, pos, value, size):
        draw.text(pos, value, fill="#004e78", font=ImageFont.truetype(str(fontpath), size),
                  stroke_width=3, stroke_fill="white", anchor="mm")

    for stem, files, field in [("sections", ("fig1.jpg", "fig4.png"), "profiles.csv"),
                               ("lakes", ("ohrid.png",), "lake.csv")]:
        sources = [Image.open(FOLDER / f).convert("RGB") for f in files]
        picks = read_csv(FOLDER / field)
        def xy(p, j):
            return [int(float(p[f"fig{1 if j == 0 else 4}_{axis}"])) for axis in "xy"]

        # Distribute labels above and below the map. Keep the labels off the original.
        j = len(files) - 1
        base = sources[j]
        width, h = base.size
        big = Image.new("RGB", (width, h + 100), "white")
        big.paste(base, (0, 50))
        d = ImageDraw.Draw(big)
        split = np.median([xy(p, j)[1] for p in picks])
        for top in [True, False]:
            group = sorted((p for p in picks if (xy(p,j)[1] <= split) == top), key=lambda p:xy(p,j)[0])
            for k, p in enumerate(group):
                a = int(width * (k + .5) / len(group))
                x, y = xy(p,j)
                d.line((a, 46 if top else h+54, x,y+50), fill="#0085a9", width=2)
                d.ellipse((x-9,y+41,x+9,y+59), outline="#c73d26", width=3)
                label(d,(a,23 if top else h+78),p["profile"],24 if j else 15)
        big.save(FOLDER / (stem + ".png"))
        for n in range(0, len(picks), 8):
            panel = Image.new("RGB", (1160, 232*math.ceil(min(8,len(picks)-n)/2)), "#edf2f5")
            d = ImageDraw.Draw(panel)
            for k,p in enumerate(picks[n:n+8]):
                a,b = k%2*580,k//2*232
                label(d,(a+290,b+23), p["profile"]+"  ·  "+p["name"]+"  "+p.get("printed_cm",""),18)
                for j,src in enumerate(sources):
                    x,y = xy(p,j)
                    w = 138 if j==0 and len(files)>1 else 69
                    crop = src.crop((x-w,y-w*2//3,x+w,y+w*2//3)).resize((276,184))
                    cx,cy=a+146+j*288 if len(files)>1 else a+290,b+136
                    panel.paste(crop,(cx-138,cy-92))
                    d.ellipse((cx-16,cy-16,cx+16,cy+16),outline="#c73d26",width=2)
            panel.save(FOLDER / f"{stem}-{n//8+1}.jpg",quality=90)


if __name__ == "__main__":
    rows = registration()
    (FOLDER / "registration.csv").write_bytes(csv_bytes(list(rows[0]), rows))
    plates()
