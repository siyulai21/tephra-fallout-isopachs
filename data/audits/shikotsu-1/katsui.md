# Shikotsu field measurements in Katsui's early surveys

[All 31 crosses](katsui-stations.csv) · [Twelve map controls](katsui-controls.csv) · [Fifteen retained packages](katsui.csv) · [Publisher links, GSI queries and SHA-256](taiki-provenance.json)

Parallel searches on 31 December 2026 UTC used 支笏降下軽石, Spfa-1, 美々 支笏, 早来 軽石, Katsui, references to the Bibi fossil forest, and the eastern lowland fault and landslide logs. CiNii Research, J-STAGE and Geological Survey of Japan records led to the field descriptions. The [1958 study](https://doi.org/10.5575/geosoc.64.379) supplies locality names and a few thicknesses. The [1959 study](https://doi.org/10.18940/kazanc.4.1_33) adds station-specific readings on a map without a tabulated station list. The 2022 GSJ GIS layer has no key linking its features to these crosses.

## Which thicknesses apply

[Katsui (1959), pp. 35–39](https://www.jstage.jst.go.jp/article/kazanc/4/1/4_KJ00000828095/_pdf#page=3) describes roughly 50 columns in the larger stratigraphic survey. Table 1 separates Spfa 1 from underlying Spfa 2 and overlying Spfl. Figure 1 gives regional examples, Photo 1 the Bibi exposure, Fig. 2 the older fall, Fig. 3 the selected fall and Fig. 4 the current. The 31 marks in Fig. 3 are the recoverable observations on that panel. Later grain and clast statistics do not give further local thicknesses.

Read the legend under Fig. 2 as directed by Fig. 3. An x marks an observed site. The first number is thickness in cm, with a trailing plus marking a lower limit. Parentheses contain a grain-size statistic in cm. Hollow circles are towns. Exclude all contour labels. The 100 at K59-23 has a cross in a break in the curve and a horizontal number without a grain value. Compare the italic 100 cm line label to the south. Treat this cross as a field point, with exclusion as a sensitivity.

The author describes a widespread blanket covering high and low terraces without destroying standing forest. The 1958 paper, pp. 381–384, contrasts the sorting and sparse lithics of the fall with the current. Record certain attribution to the source's Spfa 1 package. No finer pulse thicknesses are resolved. Retain complete local coverage as an inference for 13 unqualified, outlying stations, including the Hayakita high terrace with loam above and below. These point symbols alone cannot prove intact contacts. K59-12 in the lowlands near the current margin gives 420 cm of this package, a minimum for all airborne units. K59-21 gives an open 80 cm minimum even for the package. Keep both sections partial.

## Crosswalk with older and newer observations

* **1958, Fig. 2 and Table 1.** A at Uenae lacks a bounded Spfa thickness. B and C in the Gozensui area have open sections. D belongs to the forest locality reviewed at [S074](PHASES.md). The Bibi 4 m+ entry in the table matches K59-09. Keep the documented S060, S074 and H01-GZ exposures without further weight here. E at Hayakita is consistent with K59-10. Use the specific 285 cm symbol once, with the broader 285–320 cm table span as an alternative. Oiwake 270 cm matches K59-07. The 60 and 45 cm localities west of Kitahiroshima match the western pair K59-03 and 02 by location and thickness. The uncertain 7 m+ lakeshore summary is regional. Kawabata 230 and 古潭 100 cm credited to Urakami et al. (1933) lack an independent site tie. The latter might correspond to K59-23. Do not add them again.
* **Repeated sites.** The ledger reports distance to the nearest prior section and also checks similar readings nearby. Withhold the 240, 170 and 370 cm matches around S149, S145 and S050, uncertain nearby minima, close rounded matches in the lowland transect, two Monbetsu candidates and the three southern Erimo marks. Defer 13 and 20 for unresolved digits. Retain 15 and hold 16. Codes describe review order, independent of field numbers.
* **Close retained sites.** The 1958 table independently supports the two western readings and Hayakita. S112 and S116 each give 20 cm. The Hayakita locality has a different cover and thickness from A11. The spot position is approximate and GSI elevation there differs from the stated terrace height. K59-16 and 17 are distinct crosses about 5.8 km apart. The Tokachi profiles at the closest later stations record different thicknesses. Positional error still allows some overlap. A conservative check removes 02, 03, 10, 26 and 27 (less than 2 km from an earlier position) and the unpaired 23.
* **Independent checks.** [Shiomi Loc. 1](https://doi.org/10.4116/jaqua.34.4_309) gives the 1 m+ open bed already reviewed at S073, distinct from the 120 cm at S070. Loc. 2 concerns older units. [Mizuho](https://doi.org/10.1186/s40677-022-00223-4) overlaps I20-MZ. The Towa section and [Abira slides](https://doi.org/10.2208/jscejseee.76.4_I_741) give no new isolated in-place thickness. [Saru terraces](https://www.jstage.jst.go.jp/article/grj1925/54/8/54_8_423/_pdf) include water-reworked material and combined units. [Tokachi slope exposures](https://www.jstage.jst.go.jp/article/grj1984a/63/9/63_9_559/_pdf) combine weathered Spfa 1 and 2. None supplies a further separable bed.

The enlarged survey has 460 observations comprising 256 measurements, 135 intervals, 62 minima and seven ceilings. The phase register contains 472 readings at 464 sections including 384 inferred complete inventories.

## Registration and repeatable visual checks

Use the unrotated J-STAGE PDF, article 4_KJ00000828095, printed p. 39, leaf 7. SHA-256 is `b655d215e2dd7816d3a5495ad7801b7edaff73f5fc81ffbad4c5bcce65a2bf33`. Render at 2120 × 3000 and crop the upper-left rectangle (300,375) to (1800,1365). The ledger uses integer pixel indices centered at (0,0) in the upper left of this crop with axes right and down. Original and repeated reads are recorded in the station file. Self-checks used the 4000-pixel render cropped at (400,475), then a 7200-pixel lossless render for crowded groups. The unclear middle digit of 13 and broken last digit of 20 remain outside the survey.

No projection, modern datum or graticule is specified. A six-parameter affine fit registers the town circles and lake center to GSI public locations treated as modern WGS84 equivalents. GSI searches sometimes return a municipal center before the station. Use the named features in the control file, including Hayakita station, Hidaka for Monbetsu and Shinhidaka for Shizunai. The symbol footprint is about 10 pixels across (roughly 1.6–1.7 km). The scale bar spans about 312 pixels for 50 km. Fitted ground residual RMS is 1.38 km, maximum 2.66 at Shizunai. Leave-one-control-out maximum is 3.70 km at Muroran, followed by Hiroo at 3.67. The independent cape tip at (1243,934) misses GSI 襟裳岬 (143.249089 E, 41.924606 N) by 1.36 km. Use ±4 km as a district-scale guide, with extra caution for extrapolated 22, 24, 25, 27–31 outside the convex hull. The GSI DEM is a land check only. It cannot establish exposure or field elevation.

For example, K59-24 at (1297,300) transforms to (143.338959,42.907503). The x and y vectors in degrees per pixel are (0.001942451973, 0.000003427461) and (0.000043271473, −0.001537373916). The intercept is (140.806617541,43.364269823). Use full precision in replay.

From a scratch directory with an authorized PDF, set AUDIT to this audit directory. This creates the clean panel, numbered overlay, original-pixel neighborhoods and nearest-neighbor enlargements locally. The review files leave publisher pixels outside the repository.

```sh
pdftoppm -f 7 -l 7 -singlefile -scale-to 3000 -jpeg katsui.pdf plate
python - <<'PY'
from pathlib import Path
import csv, os
import numpy as np
from PIL import Image, ImageDraw

root = Path(os.environ["AUDIT"])
def read(name):
    with (root / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

def matrix(rows, keys):
    return np.array([[float(r[k]) for k in keys] for r in rows])

c = read("katsui-controls.csv")
m = read("katsui-stations.csv")
assert len(m) == 31 and sum(r["decision"] == "add" for r in m) == 15
p = np.c_[matrix(c, ("x", "y")), np.ones(len(c))]
t = np.linalg.lstsq(p, matrix(c, ("Lon", "Lat")), rcond=None)[0]
q = np.c_[matrix(m, ("x", "y")), np.ones(len(m))]
assert np.max(abs(q @ t - matrix(m, ("Lon", "Lat")))) < 0.00000051
panel = Image.open("plate.jpg").convert("RGB").crop((300, 375, 1800, 1365))
panel.save("clean.png")
layer = panel.copy()
pen = ImageDraw.Draw(layer)
for r in m:
    x, y = map(int, (r["x"], r["y"]))
    code = r["Candidate"]
    raw = panel.crop((x-107, y-35, x+108, y+36))
    raw.save(code + ".png")
    raw.resize((860, 284), Image.Resampling.NEAREST).save(code + "-4x.png")
    color = "#007a69" if r["decision"] == "add" else "#b43819"
    pen.ellipse((x-7, y-7, x+7, y+7), outline=color, width=2)
    pen.text((x-5, y-21), code[-2:], fill=color, stroke_width=1, stroke_fill="white")
layer.save("overlay.png")
PY
```
