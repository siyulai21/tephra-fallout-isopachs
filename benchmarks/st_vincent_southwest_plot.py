"""Intervals and matched tests for twelve southwest St Vincent sites."""
from __future__ import annotations

import argparse
import csv
import io
import math

from PIL import Image, ImageDraw

from benchmarks.st_vincent_geography_plot import GEO, INK, QUAD, SUB, point, text
from benchmarks.st_vincent_southwest_design import OUT, T

PATH = OUT / "diagnosis.png"
CONTROL, ADDED = "O0D0P0", "O0D1P1"
RULE, SHADE = "#c3d0d8", "#f1f5f7"


def read(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def series(pen, x, unit, predictions):
    # Each interval is drawn on a common scale relative to that bed's observation.
    def coord(ratio):
        value = math.log10(ratio)
        if not -3 <= value <= 2.2:
            raise ValueError("Forecast outside chart area")
        return round(x+168+(value+3)*160)

    text(pen, x, 220, unit, 31, INK, True)
    text(pen, x+160, 220, "Predicted thickness divided by observed thickness", 25, SUB)
    text(pen, x, 267, "S1", 21, SUB, True)
    text(pen, x+112, 267, "cm", 21, SUB, True, "rm")
    for i in range(12):
        if i % 2 == 0:
            pen.rectangle((x-6, 291+i*54, x+1022, 344+i*54), fill=SHADE)
    for tick in (.001, .01, .1, 1, 10, 100):
        xx = coord(tick)
        pen.line((xx, 291, xx, 938), fill=INK if tick == 1 else RULE, width=3 if tick == 1 else 2)
        text(pen, xx, 267, f"{tick:g}", 22, INK if tick == 1 else SUB, tick == 1, "mm")

    for i, sample in enumerate(sorted(T)):
        y0 = 318+i*54
        text(pen, x, y0, str(sample), 23, INK, True)
        obs = set()
        for k, (key, colour) in enumerate(((CONTROL, QUAD), (ADDED, GEO))):
            row = predictions[unit+"-"+key, sample]
            observed = float(row["observed_cm"])
            obs.add(observed)
            left, mid, right = [coord(float(row[f"{f}_cm"])/observed) for f in ("lower", "bed", "upper")]
            y = y0-12+24*k
            pen.line((left, y, right, y), fill=colour, width=4)
            for xx in (left, right):
                pen.line((xx, y-6, xx, y+6), fill=colour, width=3)
            point(pen, mid, y, colour, row["covered95"] == "0", diamond=(k == 0), size=9 if k == 0 else 7)
        observed, = obs
        text(pen, x+112, y0, f"{observed:g}", 22, SUB, anchor="rm")


def table(pen, x, unit, states):
    text(pen, x, 1076, unit+" additions", 23, INK, True)
    summary = (("MALE", 430), ("Bias", 555), ("Covered", 713), ("Span", 859), ("Score", 1002))
    for label, offset in summary:
        text(pen, x+offset, 1076, label, 23, INK, True, "rm")
    keys = sorted(key for key in states if key.startswith(unit+"-O"))
    if len(keys) != 8:
        raise ValueError("Incomplete matched experiment")
    for i, key in enumerate(keys):
        y = 1126+i*45
        row = states[key]
        additions = [value for group, value in (("O", "10, 62"), ("D", "48"), ("P", "74, 75"))
                     if group+"1" in key]
        if i % 2 == 0:
            pen.rectangle((x-6, y-22, x+1022, y+22), fill=SHADE)
        colour = {CONTROL: QUAD, ADDED: GEO}.get(key[3:], INK)
        text(pen, x, y, ", ".join(additions) or "None", 23, colour, colour != INK)
        values = (f"{float(row['bed_log_abs']):.2f}", f"{float(row['bed_log_bias']):+.2f}",
                  f"{round(float(row['covered95'])*12)} / 12", f"{math.exp(float(row['width95'])):,.1f}×",
                  f"{float(row['score95']):.2f}")
        for label, (_, offset) in zip(values, summary, strict=True):
            text(pen, x+offset, y, label, 23, colour, colour != INK, "rm")


def draw():
    predictions = {(r["job"], int(r["sample"])): r for r in read("predictions")}
    states = {r["job"]: r for r in read("states") if r["targets"] == "matched"}
    canvas = Image.new("RGB", (2200, 1700), "white")
    pen = ImageDraw.Draw(canvas)
    text(pen, 46, 55, "St Vincent   /   Adding three southwest stations changes the forecast", 45, INK, True)
    text(pen, 49, 110, "The same twelve locations are held out in each unit. Each line spans the predictive "
         "95% interval for a preserved bed. Symbols mark medians.", 25, SUB)
    point(pen, 62, 162, QUAD, False, diamond=True, size=13)
    text(pen, 92, 162, "41 common training sites", 24, QUAD, True)
    point(pen, 560, 162, GEO, False, size=10)
    text(pen, 590, 162, "Same 41 plus 48, 74 and 75", 24, GEO, True)
    point(pen, 1133, 162, SUB, True, size=9)
    text(pen, 1163, 162, "Observed outside interval", 24)
    text(pen, 1643, 162, "S1 numbers and observed cm", 24, SUB)
    for x, unit in ((52, "U1"), (1131, "U2")):
        series(pen, x, unit, predictions)
        table(pen, x, unit, states)
    text(pen, 48, 1004, "All eight training sets", 34, INK, True)
    text(pen, 536, 1004, "Each row adds the listed sites to the same 41. The two coloured rows correspond "
         "to the forecasts above.", 24, SUB)
    for y in (963, 1487):
        pen.line((47, y, 2152, y), fill=RULE, width=2)
    text(pen, 49, 1535, "MALE averages the absolute log errors of the medians. Bias averages signed log "
         "errors. Negative values indicate underprediction.", 24, SUB)
    text(pen, 49, 1588, "Span is the geometric mean of upper / lower endpoints. Score averages the proper 95% "
         "interval score on the log scale. Smaller scores are better.", 24, SUB)
    text(pen, 49, 1642, "All logs are natural. These exploratory contrasts reuse measurements and training sets. "
         "The medians describe preserved beds at the held-out sites.", 24, SUB)
    stream = io.BytesIO()
    canvas.save(stream, "PNG", compress_level=9)
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        PATH.write_bytes(draw())
    elif PATH.read_bytes() != draw():
        raise ValueError("Stored matched southwest comparison differs")
