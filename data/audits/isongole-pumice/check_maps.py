"""Replay Isongole station joins. Optional private inputs generate local review cards."""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "provenance.json").read_text())
DOI = "10.1016/j.jvolgeores.2010.07.021"


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def registration(fig):
    ticks = [r for r in rows(HERE / "controls.csv") if r["figure"] == fig]
    axes = []
    for pair in ("NS", "WE"):
        train = [r for r in ticks if r["edge"] in pair and r["use"] == "fit"]
        basis = [[float(r["x"]), float(r["y"]), 1] for r in train]
        angles = [float(r["degree"]) for r in train]
        axis, _, rank, _ = np.linalg.lstsq(basis, angles, rcond=None)
        assert rank == 3
        axes.append(axis)
    np.testing.assert_allclose(axes, META["registration"]["matrices"][fig], atol=1e-12)
    for tick in ticks:
        axis = axes[int(tick["edge"] in "WE")]
        value = axis @ [float(tick["x"]), float(tick["y"]), 1]
        assert abs(value - float(tick["degree"])) < .00062
    return np.array(axes)


def check(marks, sheet):
    for name, digest in META["files"].items():
        assert hashlib.sha256((HERE.parents[1] / name).read_bytes()).hexdigest() == digest
    phases = rows(HERE.parents[1] / "inputs/isongole-pumice-phases.csv")
    unused = {r["SectionID"]: r for r in phases}
    matrices = {f: registration(f) for f in ("9c", "2b", "4")}
    origin = matrices["9c"] @ [*META["registration"]["triangle"], 1]
    np.testing.assert_array_equal(np.round(origin, 5), META["vent_lonlat"])
    for m in marks:
        site = m["SectionID"]
        row = unused.pop(site)
        raw = matrices[m["figure"]] @ [float(m["x"]), float(m["y"]), 1]
        xy = np.round(raw, 5)
        np.testing.assert_array_equal(xy, [float(m["map_lon"]), float(m["map_lat"])])
        accepted = [float(row["Lon"]), float(row["Lat"])]
        if m["supp2_row"]:
            if sheet is not None:
                i = int(m["supp2_row"]) - 1
                assert sheet.cell_value(i, 1) == site
                assert "Isongole Pumice" in sheet.col_values(5, i, i + 3)
                assert accepted == [sheet.cell_value(i, 3), sheet.cell_value(i, 2)]
            keyed = matrices["2b"] @ [float(m["x2b"]), float(m["y2b"]), 1]
            assert np.linalg.norm(keyed - xy) < .0012
        else:
            np.testing.assert_array_equal(xy, accepted)
        lower = m["accepted_cm"].startswith("+")
        assert row["Kind"] == ("lower_limit" if lower else "measurement")
        assert row["SectionCompleteness"] == ("partial" if lower else "complete")
        assert row["ThicknessCompleteness"] == ("minimum" if lower else "complete")
        assert row["Phases"] == "ALL" and row["SequenceScope"] == "cumulative_all"
        assert row["Limit_cm" if lower else "Thickness"] == m["accepted_cm"].lstrip("+")
    assert len(phases) == META["rows_fitted"] and not unused


def review(pdf, out, marks):
    import fitz
    from PIL import Image, ImageDraw

    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == META["source_sha256"][DOI]
    out.mkdir(parents=True, exist_ok=True)
    html = ['<meta charset="utf-8"><title>Isongole Pumice · station readings</title>']
    cards = {m["mark"]: [] for m in marks}
    with fitz.open(pdf) as doc:
        for fig, page, bounds, scale in [
            ("9c", 10, (0, 600, 715, 1177), 5),
            ("2b", 2, (0, 940, 1140, 1868), 4),
            ("4", 4, (0, 0, 1107, 1019), 2),
        ]:
            obj = doc[page].get_images()[0][0]
            raw = Image.open(io.BytesIO(doc.extract_image(obj)["image"])).convert("RGB")
            panel = raw.crop(bounds)
            panel.save(out / f"{fig}.png")
            plate = panel.resize(tuple(n * scale for n in panel.size), Image.Resampling.NEAREST)
            draw = ImageDraw.Draw(plate)
            html.append(f'<h2 id="f{fig}">Fig. {fig} · p. {91+page}</h2>'
                        f'<a href="{fig}.png">Unmarked panel</a><map name="m{fig}">')
            for m in marks:
                if m["figure"] == fig:
                    x, y = float(m["x"]), float(m["y"])
                elif fig == "2b" and m["supp2_row"]:
                    x, y = float(m["x2b"]), float(m["y2b"])
                else:
                    continue
                key = m["mark"]
                u, v = round((x + .5) * scale), round((y + .5 - bounds[1]) * scale)
                draw.ellipse((u-12, v-12, u+12, v+12), outline="red", width=2)
                draw.text((u, v), key, anchor="mm", fill="white", stroke_width=1, stroke_fill="black")
                html.append(f'<area shape="circle" coords="{u},{v},14" href="#s{key}">')
                left, top = round(x) - 44, round(y) - 34
                crop = raw.crop((left, top, left + 89, top + 69))
                crop.save(out / f"{fig}-{key}.png")
                crop.resize((534, 414), Image.Resampling.NEAREST).save(out / f"{fig}-{key}-6.png")
                cards[key].append(f'<p><a href="#f{fig}">Fig. {fig} ({x}, {y})</a></p>'
                                  f'<a href="{fig}-{key}.png"><img src="{fig}-{key}-6.png"></a>')
            html.append(f'</map><img src="{fig}-key.png" usemap="#m{fig}">')
            plate.save(out / f"{fig}-key.png")
    for m in marks:
        key = m["mark"]
        unit = "" if key == "14" else " cm"
        html.append(f'<h2 id="s{key}">{key} · {m["SectionID"]} · star · {m["label"]}{unit}</h2>'
                    f'<p>{m["check"]} Used {m["accepted_cm"]} cm (+ means minimum).</p>')
        html.extend(cards[key])
    (out / "index.html").write_text("\n".join(html), encoding="utf8")


if __name__ == "__main__":
    marks = rows(HERE / "marks.csv")
    if len(sys.argv) == 1:
        check(marks, None)
    else:
        import xlrd

        pdf, positions, output = map(Path, sys.argv[1:])
        assert hashlib.sha256(positions.read_bytes()).hexdigest() == META["source_sha256"][DOI + " supplement 2"]
        check(marks, xlrd.open_workbook(positions).sheet_by_index(0))
        review(pdf, output, marks)
    print(len(marks), "Isongole sections verified")
