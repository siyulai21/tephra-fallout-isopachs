# Lake Ohrid terrace cores and Y-5 ash

[Numbered maps](index.jpg) · [Original bay map](fig3.jpg) · [Original basin map](fig2.png) · [Station ledger](stations.csv) · [Parent survey](../README.md) · [Input provenance](../ohrid-provenance.json)

Two white dots on the bay survey map resolve the single **OH-NE** symbol used in the [earlier reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/campanian-ignimbrite-occurrence-review-reported.csv). The two cores lie about **1.1 km apart** on separate terraces. Each has its own field measurements. Remove the earlier 16–35 cm interval at 41.1108° N, 20.7973° E when using the two sections below.

| Map key and enlarged original | Core and terrace | Depth below core top | Main Y-5 bed | Latitude N | Longitude E |
|---|---|---|---|---:|---:|
| [1 · OH-Co1200](co1200.jpg) | Co1200, upper | OT0700-2 at 85.5–120.5 cm | 35 cm | 41.1056° | 20.7956° |
| [2 · OH-Co1201](co1201.jpg) | Co1201, lower | OT0701-5 at 110–126 cm | 16 cm | 41.0970° | 20.7891° |
| [3 · OH-Co1202](co1202.jpg) | Co1202, position check | OT0702-6 at 743–752 cm | 9 cm, unchanged | 41.0936° | 20.7675° |

**The first two positions are map estimates.** Retain several hundred metres of location uncertainty. Decimal places allow the calculation to be checked. The third position comes from [Vogel et al., PANGAEA 770106](https://doi.org/10.1594/PANGAEA.770106). The three numbered markers exhaust the core symbols in Lindhorst’s Figs. 2–3. White boxes numbered 1–3 in the original Fig. 3 identify steps in the lake floor. The separate sonar mosaic has its own scale.

![Two bay stations and one independent check in the Lake Ohrid basin, with the registered shoreline in green](index.jpg)

## Which thicknesses to use

[Lindhorst et al., 2010](https://bg.copernicus.org/articles/7/3531/2010/bg-7-3531-2010.pdf#page=4) report the autumn 2007 field campaign, upper and lower terraces at 32 and 60 m water depth, and overlapping UWITEC gravity and percussion piston recoveries (pp. 3534–3536, Table 3). Their Figs. 5–6 and p. 3541 identify the two main horizons from contacts and the geochemistry and morphology of the glass. [Sulpizio et al., 2010](https://bg.copernicus.org/articles/7/3273/2010/bg-7-3273-2010.pdf#page=4), pp. 3276–3278, Fig. 2 and Table 2, give the corresponding OT codes, bed descriptions and glass compositions. The correlations support the Campanian Ignimbrite at about [39.85 ka](https://doi.org/10.1038/srep45940). Those ages come from eruption attribution. The local dates in Lindhorst Tables 1–2 refer to other levels.

* **Upper terrace.** The light red, coarse to fine ash contains vesicular micropumice and glass. [Albrecht et al., pp. 3437 and 3439](https://bg.copernicus.org/articles/7/3435/2010/bg-7-3435-2010.pdf#page=3) confirm the 85.5–120.5 cm horizon. The erosional sand near 13–16 cm and younger Y-3 at 38–40 cm are separate.
* **Lower terrace.** Retain the 16 cm main bed. OT0701-1 through -4 at 78–81, 89–90, 100 and 104–106 cm also carry CI glass. The chemistry alone cannot establish four further primary falls. The grouped 78–126 cm interval in Sulpizio Table 2 spans sediment between beds. Lindhorst pp. 3542–3543 describe a higher-energy setting and material moving from the upper terrace. Secondary transport could affect the main bed too. The deeper C-20 and X-5 have separate ages.
* **Basin check.** Keep the existing 9 cm measurement and partial section flag at Co1202. Glass occurs in the overlying 10 cm of lake sediment (Sulpizio p. 3277). No mass correction follows from that host thickness. The other Ohrid and Prespa cores in the [prior locality ledger](../localities.csv) keep their own decisions.

Both new sections preserve both contacts of the visible marker. In the [phase table](../../../../inputs/campanian-ignimbrite-phases.csv) each gets one complete, undifferentiated distal reading with unknown phase attribution. A glass population does not give a Plinian or co-ignimbrite width. The [reported table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/43a4a2eb89bd00ee6dfd3ae8cb670f8911916226/data/inputs/campanian-ignimbrite-ohrid-reported.csv) and [fitting table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/43a4a2eb89bd00ee6dfd3ae8cb670f8911916226/data/inputs/campanian-ignimbrite-ohrid-fitting.csv) each use both beds once. Both come from the same lake and may share redistribution and location errors.

## Locating the two drillings

On 28 December 2026 we checked the [original locality decision](../localities.csv), Sulpizio Fig. 1 and §§2–4, Lindhorst Figs. 2–6 and Tables 1–3, Albrecht Fig. 1 and §2, and the Co1202 event record. DataCite searches for `"Co1200" AND Ohrid` and `"Co1201" AND Ohrid` returned the fossil study and no corresponding entry for Co1201. IntChron RESET exports for `Lake_Ohrid`, `Ohrid`, `Co1200` and `Co1201` returned no station rows. No table of fixes for these two holes was located. Recheck against any recovered field navigation. Only the **positions** come from figure registration.

Extract Lindhorst’s pages 3–4 (printed pp. 3533–3534) using `pdfimages -f 3 -l 4 -png -j bg-7-3531-2010.pdf lin`. The [registration file](registration.json) gives hashes and native image dimensions. Original image pixels run right and down from the upper-left corner. The first pixel centre is (0.5, 0.5).

| Core | Fig. 3 bay, 1386 × 1171 | Fig. 2 basin, 686 × 983 | Fig. 2 position, N and E |
|---|---|---|---|
| Co1200 | (541.41, 284.09) | (462.13, 313.58) | 41.1042°, 20.7930° |
| Co1201 | (448.30, 442.44) | (453.55, 334.83) | 41.0967°, 20.7891° |
| Co1202 | Outside bay panel | (406.04, 335.83) | 41.0962°, 20.7670° |

For Fig. 3 the centres average white pixels (all RGB channels >236) within 17 × 17 windows around integer column and row indices (541, 284) and (448, 442). Re-reading whole connected white marks at thresholds 215, 230 and 245 moved each centre by at most 0.33 pixels. This is a self-check. White dots span roughly 18–19 pixels, or 110 m. Fig. 2 uses green pixels (G > R + 15 and G > B + 20) in windows centred at (462, 314), (453, 335) and (405, 336). The close-ups use original crops (left, top, width, height) of (425, 208, 238, 157), (340, 359, 238, 157) and (334, 284, 143, 105), enlarged 3×, 3× and 5× respectively.

### Shoreline controls and uncertainty

Use the [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) tile N39E018 and the WGS84 rectangle 20.55–20.90° E, 40.85–41.20° N. The 4200 × 4200 native cell crop has 12,000 pixels per degree. Select class 80 connected to row 1600, column 2080 (zero-based), fill holes, smooth the float32 mask with a Gaussian of sigma 3 pixels, threshold above 0.5 and take the interior boundary by subtracting one binary erosion. Use SciPy’s default four-neighbour connectivity. The [9,682 boundary cells](shore.csv) suffice to repeat the registration without downloading the raster.

The [controls](controls.csv) trace the printed shore separately for each panel. Fit a translation, rotation and uniform scale to the nearest boundary distances. The nearest columns and rows are results of the fit. They are allowed to change during each refit. The water line might have shifted since the survey. The satellite mask affects only the map registration.

| Panel | Picks | Scale | Median / largest fitted distance | Median / largest held-out distance |
|---|---:|---:|---:|---:|
| Bay | 46 | 5.994 m/px | 18 / 98 m | 22 / 102 m |
| Basin | 58 | 39.058 m/px | 61 / 574 m | 80 / 604 m |

Each test omits one of five contiguous shoreline blocks. Removing a block moves the two bay estimates by up to 21 m. Co1201 lies about 30 pixels (180 m) outside the convex hull of the bay controls. The basin panel includes all three markers inside its control network. **These distances measure agreement with the shore.** They omit errors in plotting the cores. The two separate panel registrations differ by 268 m at Co1200 and 32 m at Co1201. Co1202 was withheld from fitting and misses its registered position by 296 m in Fig. 2. The 1 km bay scale bar gives about 1.17 km separation versus 1.10 km from registration. With scale fixed to the printed bar and the map north-up, GSHHG 2.3.7 full resolution gives a poorer bay shoreline match than WorldCover (133 m versus 56 m median distance) and shifts both estimates roughly 0.6 km east. Treat the coherent displacement of the pair as uncertain. No invented observation error enters the model.

### Replay a registration

The square-grid approximation uses east and south in metres relative to the longitude and latitude of Co1202. That point sets the arithmetic origin only. With offsets `u, v` from the first marker in each panel and stored coefficients `E, S, a, b`, use `east = E + a*u - b*v` and `south = S + b*u + a*v`. For Co1200 the offsets vanish. Fig. 3 gives `20.7675 + 2360.331204/84020 = 20.79559249° E` and `41.0936 + 1333.645688/111055 = 41.10560888° N`. The [green outline](index.jpg) uses the inverse transform on the satellite boundary.

Run this Python check in this directory with NumPy and SciPy. It uses the full shoreline for nearest-neighbour distances. The fit starts afresh for each omitted block. Use the stored full-precision centres because rounding before optimisation can change which shoreline cell is closest. The robust loss uses scales of 300, 120 and 70 m in sequence.

```python
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

meta = json.loads(Path("registration.json").read_text())
points = np.genfromtxt("controls.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
grid = np.loadtxt("shore.csv", delimiter=",", skiprows=1)
origin = np.array([20.7675, 41.0936])
metres = np.array([84020, -111055])
shore = (grid + 0.5) / [12000, -12000] + [20.55, 41.20]
tree = cKDTree((shore - origin) * metres)
for name, panel in meta["panels"].items():
    picks = points[points["panel"] == name]
    marks = np.array(panel["source_pixels_top_left"])
    pixels = np.column_stack((picks["x_px"], picks["y_px"]))

    def ground(x, fit):
        east, south, a, b = fit
        return (x - marks[0]) @ [[a, b], [-b, a]] + [east, south]

    def errors(fit):
        return tree.query(ground(pixels, fit))[0]

    for block in range(6):
        train = picks["block"] != block
        fit = panel["initial_parameters"]
        for scale in (300, 120, 70):
            fit = least_squares(lambda p: errors(p)[train], fit, loss="soft_l1",
                                x_scale="jac", f_scale=scale, max_nfev=500).x
        if block == 0:
            print(name, origin + ground(marks, fit) / metres)
            assert np.allclose(errors(fit), picks["fitted_distance_m"], atol=0.1)
        else:
            assert np.allclose(errors(fit)[~train], picks["withheld_distance_m"][~train], atol=0.1)
```

## Geographic and volume checks

From the registered vent, WGS84 geodesics place Co1200 at 560.94 km and bearing 84.69° and Co1201 at 560.38 km and 84.79°. These replace the single eastern-sector row, taking that sector to 114 observations. Each new station is the other’s nearest neighbour. The old nearest-station fields in [the historical ledger](../localities.csv) still describe the preceding edition. Co1202 now has Co1201 at 1.85 km, and Golema Pesht has Co1200 at 80.94 km.

The following refits test the **regional survey** with all other localities held fixed. The [published reconstruction](../../../../../eruptions/campanian-ignimbrite/README.md) uses the section register and its own treatment of partial exposures. For the checks, refit Steered Phase Shapes with accelerated numerics on the [221-row fitting table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/43a4a2eb89bd00ee6dfd3ae8cb670f8911916226/data/inputs/campanian-ignimbrite-ohrid-fitting.csv) or the stated variant. Sample its median at 1,440 azimuths and 385 radii. Use the segmented exponential anchored to the ranked area curve and include all patches for the 1 cm area. The outer anchor was 1.4142 cm in every run.

| Input | Rows | Bulk volume (km³) | Distal part (km³) | Area ≥1 cm (km²) |
|---|---:|---:|---:|---:|
| Two separate cores | 221 | 413.514 | 133.550 | 8,529,247 |
| [Earlier pooled interval](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv) | 220 | 415.346 | 135.767 | 8,604,855 |
| Omit lower terrace Co1201 | 220 | 415.495 | 135.022 | 8,587,332 |
| Omit upper terrace Co1200 | 220 | 414.803 | 136.372 | 8,612,085 |
| Omit both terrace sites | 219 | 416.737 | 137.918 | 8,671,158 |
| Both at Fig. 2 coordinates, rounded to four decimals | 221 | 413.512 | 133.550 | 8,529,204 |

Changing both positions together moves the estimated volume by about 0.002 km³. Omitting both observations changes it by 3.22 km³. The model responds more to using the two thicknesses than to this particular registration alternative. The checks cannot establish how much material moved downslope.

## Attribution

* Maps and extracts © K. Lindhorst, H. Vogel, S. Krastel, B. Wagner, A. Hilgers, A. Zander, T. Schwenk, M. Wessels and G. Daut (2010), [Stratigraphic analysis of lake level fluctuations in Lake Ohrid](https://doi.org/10.5194/bg-7-3531-2010), Figs. 2–3, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Original panels extracted from the journal PDF. Added station pointers, crops, annotation and shoreline overlay in the review images.
* Bed descriptions and measurements from [Sulpizio et al.](https://doi.org/10.5194/bg-7-3273-2010) and [Albrecht et al.](https://doi.org/10.5194/bg-7-3435-2010), © authors 2010, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
* Shoreline derived from [ESA WorldCover](https://doi.org/10.5281/zenodo.7254221), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). © ESA WorldCover project 2021. Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. The comparison uses [GSHHG 2.3.7](https://doi.org/10.5281/zenodo.7007502), full-resolution lake polygons from Wessel and Smith.
