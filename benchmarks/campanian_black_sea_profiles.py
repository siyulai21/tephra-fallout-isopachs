"""Replay measurements on the published Black Sea shard profile and the two shell depths."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

AUDIT = Path(__file__).resolve().parents[1] / "data/audits/Campanian-Ignimbrite/black-sea"
PROFILE = AUDIT / "profiles"
# Coordinates on the original 869 × 2230 embedded image, before cropping.
CROP_X, CROP_Y = 145, 1633
ZERO_X, FIVE_HUNDRED_X = 199, 545
PEAK_ROWS = range(1681, 1684)
WINDOW_ROWS = range(1668, 1698)


def read_profile():
    image = np.asarray(Image.open(PROFILE / "cullen-fig7-2-window.png").convert("L"))
    rows = []
    for y in WINDOW_ROWS:
        # Follow only the dark fine-resolution bar from its baseline. This excludes
        # detached labels/arrows and the lighter 10 cm composite behind the bar.
        line = image[y - CROP_Y, ZERO_X - CROP_X:FIVE_HUNDRED_X - CROP_X + 2]
        light = np.flatnonzero(line >= 167)
        end = ZERO_X + (int(light[0]) - 1 if len(light) else len(line) - 1)
        counts = max(0, (end - ZERO_X) * 500 / (FIVE_HUNDRED_X - ZERO_X))
        rows.append(dict(source_y_px=y, dark_end_x_px=end, clipped_peak=y in PEAK_ROWS,
                         apparent_shards_g=round(counts, 1)))
    return rows


def calculate():
    rows = read_profile()
    # Both 702–752 cm depth ticks and alignment to the identified CI peak put the
    # six nonpeak slices inside this strip. Use an envelope over plausible rows.
    shoulder = max(r["apparent_shards_g"] for r in rows if not r["clipped_peak"])
    two_pixels = 2 * 500 / (FIVE_HUNDRED_X - ZERO_X)
    # Outward to the next ten after allowing two pixels of endpoint error.
    ceiling = math.ceil((shoulder + two_pixels) / 10) * 10
    peak, thickness = 66467, 0.1
    flanks = 6 * ceiling
    # The high-resolution peak is a 1 cm sample; no wholly internal bed sample.
    alternatives = []
    for fraction in (1, 0.5, 0.1):
        for mode in ("bed-dominated", "full-peak-bin"):
            if mode == "bed-dominated":
                extra = (1 - thickness) * ceiling
                response = (peak - extra) / thickness
                upper = thickness + (flanks + extra) / (fraction * response)
            else:
                response = peak / 1.0
                upper = 1 + flanks / (fraction * response)
            alternatives.append(dict(interpretation=mode, relative_yield=fraction,
                                     upper_cm=upper, outward_cm=math.ceil(upper * 100) / 100))
    with (AUDIT / "field-shells.csv").open() as f:
        shells = list(csv.DictReader(f))
    assert [r["lab_id"] for r in shells] == ["ETH-35515", "ETH-35516"]
    over, under = (float(r["depth_cm"]) for r in shells)
    assert over < 882 < under
    return dict(peak_paper_shards_g=peak, peak_thesis_shards_g=67467, bed_cm=thickness,
                window_top_cm=719, window_base_cm=726, nominal_bin_cm=1,
                largest_nonpeak_scanline_shards_g=shoulder, shoulder_ceiling_shards_g=ceiling,
                flanks_index_upper_shard_cm_g=flanks, flanks_to_peak_index_max=flanks / peak,
                alternatives=alternatives, shell_span_cm=under-over,
                outer_shell_span_cm=(under + 0.5) - (over - 0.5))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    rows = read_profile()
    from benchmarks.sakurajima_satsuma import csv_bytes
    files = {PROFILE / "scanlines.csv": csv_bytes(list(rows[0]), rows),
             PROFILE / "bounds.json": (json.dumps(calculate(), indent=2) + "\n").encode()}
    for path, data in files.items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Source profile changed: {path}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    main()
