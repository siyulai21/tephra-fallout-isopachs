"""Diagnostic reading of Thompson et al. Fig. 4 against the archived control data.

Only compare the *displayed* single left scale in each panel with the source
statistics. Different scale choices by series could produce a discrepancy.
"""
import argparse
from collections import defaultdict
from itertools import groupby
import math
from pathlib import Path
from statistics import fmean, linear_regression, median, quantiles

from PIL import Image

from . import iceland_control_sources as src

PDF_SHA = "f7311045c084e5987316c288388281b5ba96d391ad4175a5f0525b98544dc2b7"
JPEG_SHA = "e78f72027e82cca2223295949c38fa7bc089128a8cae6c2a68b038b041bd6cec"
FIGURE = src.SOURCE / "boreas-figure-4.jpg"
# Pixel windows include their lower limit and exclude their upper limit.
AXES = {"A": ((91, 98, 44, 508), list(range(65, -1, -5))),
        "B": ((97, 103, 640, 1090), list(range(130, 0, -10)))}
BOXES = {"HC": ("A", (1140, 1291, 42, 510)),
         "crest": ("B", (145, 285, 635, 1090)),
         "hollow": ("B", (409, 549, 635, 1090)),
         "GC1": ("B", (662, 802, 635, 1090)),
         "GC2": ("B", (919, 1059, 635, 1090)),
         "GC3": ("B", (1179, 1319, 635, 1090))}
KEYS = ["lower_whisker", "q1", "median", "q3", "upper_whisker"]


def verify_pdf(path, write):
    import fitz

    raw = src.checked(path.read_bytes(), PDF_SHA, "Boreas PDF")
    with fitz.open(stream=raw, filetype="pdf") as article:
        if article[6].get_images()[0][:6] != (49, 0, 1383, 1611, 8, "DeviceGray"):
            raise ValueError("Unexpected native image")
        stream = src.checked(article.xref_stream_raw(49), JPEG_SHA, "Fig. 4 image")
    if write:
        FIGURE.write_bytes(stream)
    if FIGURE.read_bytes() != stream:
        raise ValueError("Stored figure has changed")


def lines(image, window):
    x0, x1, y0, y1 = window
    pixels = image.load()
    indices = [y for y in range(y0, y1) if sum(pixels[x, y] < 121 for x in range(x0, x1)) >= .65*(x1-x0)]
    return [fmean(v for _, v in group) for _, group in groupby(enumerate(indices), lambda iv: iv[1]-iv[0])]


def read_marks():
    marks, ticks, axes = {}, [], {}
    src.checked(FIGURE.read_bytes(), JPEG_SHA, "Fig. 4 source")
    with Image.open(FIGURE) as image:
        if image.mode != "L" or image.size != (1383, 1611):
            raise ValueError("Unexpected Figure 4 mode or shape")
        for panel, (area, labels) in AXES.items():
            y = lines(image, area)
            if len(labels) != len(y):
                raise ValueError("Check the tick window or JPEG decoding")
            axes[panel] = slope, intercept = linear_regression(labels, y)
            for mm, pos in zip(labels, y, strict=True):
                predicted = intercept+slope*mm
                ticks.append(dict(panel=panel, printed_mm=mm, native_y=pos, residual_px=pos-predicted,
                                  pixels_per_mm=-slope, extrapolated_y0=intercept))
        for series, (panel, area) in BOXES.items():
            y = list(reversed(lines(image, area)))
            if len(y) != (4 if series == "GC2" else 5):
                raise ValueError(f"Review box and whisker reading for {series}")
            if series == "GC2":
                y.insert(0, None)  # The bottom line coincides with or extends beyond the plot frame.
            marks[series] = y
    return ticks, axes, marks


def box(data):
    a, b, c = quantiles(data, n=4, method="inclusive")
    clean = [x for x in data if a-1.5*(c-a) <= x <= c+1.5*(c-a)]
    return [min(clean), a, b, c, max(clean)]


def comparison(series, data, axes, marks, subset):
    panel = BOXES[series][0]
    slope, intercept = axes[panel]
    rows = []
    for label, pixel, value in zip(KEYS, marks[series], box(data), strict=True):
        apparent = (pixel-intercept)/slope if pixel is not None else None
        rows.append(dict(panel=panel, series=series, subset=subset, n=len(data), marker=label, native_y=pixel,
                         apparent_mm=apparent, archive_value=value,
                         apparent_minus_archive=apparent-value if apparent is not None else None))
    present = [r for r in rows if r["apparent_mm"] is not None]
    pixel_fit = linear_regression([r["archive_value"] for r in present], [r["native_y"] for r in present])
    residual = [r["native_y"]-pixel_fit.slope*r["archive_value"]-pixel_fit.intercept for r in present]
    summary = dict(panel=panel, series=series, subset=subset, n=len(data), markers=len(present),
                   archive_median=median(data), apparent_median_mm=rows[2]["apparent_mm"],
                   common_axis_rmse=math.sqrt(fmean(r["apparent_minus_archive"]**2 for r in present)),
                   implied_pixels_per_unit=-pixel_fit.slope, implied_y_zero=pixel_fit.intercept,
                   scale_ratio=pixel_fit.slope/slope, fitted_rmse_px=math.sqrt(fmean(v*v for v in residual)))
    return rows, summary


def diagnostic():
    ticks, axes, marks = read_marks()
    data = defaultdict(list)
    for r in src.csv_rows("worksheet-values.csv"):
        if r["sheet"] == "Sheet1" and int(r["row"]) > 1:
            if r["workbook"] == "GC":
                data["crest"].append(float(r["A"]))
                data["hollow"].append(float(r["B"]))
            else:
                col = {"GC1": "B", "GC2": "C", "GC3": "A", "HC": "B"}[r["workbook"]]
                data[r["workbook"]].append(float(r[col]))
    trace, scores = [], []
    for key in BOXES:
        comparisons, summary = comparison(key, data[key], axes, marks, "all")
        trace.extend(comparisons)
        scores.append(summary)
    values = data["GC1"]
    subsets = {"5_to_15_m": values[100:300],
               "5_to_15_m_every_second_a": values[100:300:2],
               "5_to_15_m_every_second_b": values[101:300:2],
               "0_to_5_m": values[:100], "5_to_10_m": values[100:200],
               "10_to_15_m": values[200:300], "15_to_20_m": values[300:]}
    for name, sample in subsets.items():
        comparisons, summary = comparison("GC1", sample, axes, marks, name)
        trace.extend(comparisons)
        scores.append(summary)
    # Accounts for every possible contiguous slice. Inspecting the figure
    # preceded this comparison, so this is no independent choice of subset.
    windows = []
    for i in range(301):
        _, score = comparison("GC1", values[i:i+100], axes, marks, "window")
        windows.append(dict(first_row=i+2, last_row=i+101, first_cm=2.5+i*5, last_cm=497.5+i*5,
                            **score))
    return {"box-ticks": ticks, "box-marks": trace, "box-scales": scores, "gc1-window-check": windows}


def build():
    from .iceland_controls import encode
    return {name+".csv": encode(rows) for name, rows in diagnostic().items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, help="Verify the archived raw JPEG stream against the paper using PyMuPDF")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pdf:
        verify_pdf(args.pdf, not args.verify)
        print("Verified raw JPEG image against original PDF")
    else:
        from .iceland_controls import output
        output(build(), verify=args.verify)
