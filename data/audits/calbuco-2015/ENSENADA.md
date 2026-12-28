# The Ensenada shore pit

**M-EN02 adds a 13 cm terrestrial section at Lago Llanquihue.** The two lake cores used for comparison are separate measurements. Use the authors' description of the pit relative to the nearer core to locate the observation. Its inferred position is **72.53923° W, 41.20554° S**. The conflicting Table 1 position remains a sensitivity case.

[Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/ecd19d9b042d6d702d07dd120a3fc203e53c2bfb/data/inputs/calbuco-2015-ensenada-reported.csv) · [Fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/ecd19d9b042d6d702d07dd120a3fc203e53c2bfb/data/inputs/calbuco-2015-ensenada-fitting.csv) · [Phase register](../../inputs/calbuco-2015-phases.csv) · [Hashes](ensenada-provenance.json) · [Reconstruction](../../../eruptions/calbuco-2015/README.md) · [Preceding survey](ROMERO.md)

## What was measured

[McNamara et al. (2019), *Bulletin of Volcanology* 81, 10](https://doi.org/10.1007/s00445-019-1270-4), [Bristol copy](https://research-information.bris.ac.uk/ws/files/183272212/McNamara_2019_Calbuco.pdf), printed pp. 4–7 (PDF 5–8), Figs. 1–2, [Table 1](../../sources/calbuco-2015/McNamara-T1.csv). The team dug one shallow pit on the shore during the March 2017 coring campaign. Page 5 states the **13 cm** total in both Table 1 and the land section description. The photograph and description identify all four units, numbered 0–3. Retain one complete local package `A+B+C+D` under the [unit correlation](TEPU.md#bed-measurements-and-the-disputed-pulse-boundary). The observation resolves the presence of the four beds without settling which pulse produced B.

In Fig. 2 the coloured A and B arrows are grain-size subsamples of 5 and 8 cm. The four white numbers are the stratigraphy. The separate upper 6 and lower 5 cm grain comparisons on p. 5 also describe portions of the column. None gives four individual bed thicknesses. Use the stated total once. The full sequence supports a complete section by inference. Two years of exposure may have compacted the deposit or removed fines. Page 3 assigns unit 0 to the first sub-Plinian pulse and units 1–3 to the second. Taken together they represent the two main falls of 22–23 April. No separate thickness for 30 April follows from this log. Do not add later loose ash or any density-current deposit.

## Recovering the location from field relationships

The [earlier ledger](primary/localities.csv) withheld EN02 for a location conflict. Table 1 places the pit at 41°13.418′ S, 72°31.820′ W, or −72.530333333°, −41.223633333°. That puts LQ02 **2,284 m** away on a bearing of 336°, and LQ03 **2,309 m** away. In contrast, the field description puts the cores **200 m WNW** of a shore pit. Fig. 1 distinguishes the lakeside EN02 from EN01 farther inland. The Fig. 2 caption pairs EN02 explicitly with LQ02. The mapped east–west order is LQ03, LQ02, EN02, with EN02 just south of the cores on Fig. 1. Both figures show the star on the shore. Reversing the stated offset from LQ02 satisfies the locality description and avoids using any measured thickness to place the site.

| Position | Ground check | Distance to LQ02 | Distance to LQ03 | Distance to vent |
|---|---|---:|---:|---:|
| Printed EN02 | Trees inland, nearest permanent-water pixel centre about 197–200 m away | 2,284 m | 2,309 m | 13.91 km |
| Inferred EN02 | Trees, nearest permanent-water centre 5–27 m away | 200 m | 262 m | 15.32 km |
| KAL-12 | Separate land section north of the pit in Fig. 1 | 374 m | 436 m | 15.61 km |

1. Convert LQ02 (41°12.291′ S, 72°32.486′ W) and LQ03 (41°12.293′ S, 72°32.534′ W) as degrees plus decimal minutes. Both plot in water and are 67.2 m apart against about 50 m on p. 6. Treat the printed angles as WGS84. From LQ02 travel 200 m at 112.5° (ESE). Round to five decimals to preserve the calculation. The back bearings to LQ02 and LQ03 are 292.5° and 286.1°. Applying the same offset to LQ03 or to the midpoint instead places the pit in water in both classification years. Retain the single terrestrial interpretation anchored by the caption's paired core.
2. The [2020 and 2021 WorldCover windows](WATER.md) are independent of those field directions. In zero-based row, column order the inferred position is (72, 91) in the fifth window, LQ02. Both editions give tree cover (10). The nearest class 80 centres are (72, 90) in 2020 and (74, 88) in 2021. Compare the first window's (64, 64) for the printed EN02 and its nearest class 80 cells (45, 76) and (44, 74). These checks concern the modern shoreline. Water levels can change. The numerical precision of the calculation cannot establish metre-scale field accuracy.
3. The paper also calls KAL-12 about 400 m closer to the vent. Its [independently confirmed position](TEPU.md#segura-acevedo-anexo-2) lies 294 m northeast of the inferred pit, actually **293 m farther** from the catalogue vent. At the tabulated EN02 it would be 1.70 km farther. This conflict remains. Fig. 1 and the two core ties support the shoreline over either relative vent distance. Preserve the printed site as an alternative 2.14 km from the adopted position. Also test omitting EN02, which recovers the preceding fit.

The [station table](../../sources/calbuco-2015/McNamara-T1.csv) contains four land points and eight cores. The other three land records match Segura. Six cores still contribute, while LPT07 and LPT08 remain disturbed inlet deposits. EN01 lacks an amount, and the [KAL-26 comparison](TEPU.md#segura-acevedo-anexo-2) is already accounted for. No station inherits a nearby bed. The closest previous site, R-C2, is 182 m away with 13 cm from a different survey. The near tie to two lake cores of the same thickness makes local dependence possible. No record identifies those cores or R-C2 with the 2017 terrestrial pit.

### Check the position locally

Use the published text and [archived controls](../../sources/calbuco-2015/lakes/lake-grids.json) without measuring a map symbol. Only the table and field offset supply the numerical position.

```python
import numpy as np
from pyproj import Geod

g = Geod(ellps="WGS84")
cores = [(-72-32.486/60, -41-12.291/60), (-72-32.534/60, -41-12.293/60)]
z = np.load("data/sources/calbuco-2015/lakes/lake-windows.npz")
for start in [*cores, np.mean(cores, axis=0)]:
    x, y, _ = g.fwd(*start, 112.5, 200)
    col = int((x + 75) * 12000) - 29502 + 64
    row = int((-39 - y) * 12000) - 26458 + 64
    print(x, y, row, col, [int(z[k][4, row, col]) for k in ("water2020", "water2021")])
```

## Other routes checked on 27 December 2026 UTC

* The [earlier field survey](ROMERO.md) and [search record](SEARCH_AND_GAPS.md) remain the starting inventory. Rechecked [Romero et al. (2016)](https://doi.org/10.1016/j.jvolgeores.2016.02.027), pp. 18–21, against the archived C labels. The caption and text still conflict at Collón Cura. B–D at Paso Samoré and probable D at Ralún do not uniquely identify CB20 among the three pass stations or confirm the archived identity of CB42. No phase split or additional thickness follows.
* CONICET Digital queries included `Calbuco 2015 tefra`, `Calbuco La Angostura`, `Calbuco cenizas abril 2015`, `erupción Calbuco sedimentos`, `Calbuco Neuquén` and `Calbuco suelos`. The [Lago Toncek core](https://hdl.handle.net/11336/302800) ends in 2014. [The port follow-up](https://hdl.handle.net/11336/243052) and [clean-up paper](https://hdl.handle.net/11336/120806) overlap the existing review. Crossref searches included `Calbuco 2015 espesor ceniza 30 abril espesor Puerto Montt Puerto Varas` and `Calbuco 2015 deposit thickness sample tephra`. The University of Concepción catalogue yielded a regional hazards study, without a new station table.
* DataCite `Calbuco 2015` led to [Hayes et al. (2019), GNS Science Report 2019/04](https://doi.org/10.21420/02YC-VX66). Its public abstract identifies the 30 April plume and a Los Lagos impact survey in late 2016. It gives no separate thickness. The full report and the [San Martín ash analysis](https://doi.org/10.13140/RG.2.2.10935.62884) and [Calbuco volcanology and ecosystems study](https://doi.org/10.13140/RG.2.2.27443.02086) could not be verified from the repository or author routes checked. Seek a dated site observation for 30 April and the original EN02 waypoint. No proxy follows from the plume direction.

The register now contains 348 phase readings at 270 sections, 261 complete and nine partial. The survey uses 201 measurements, 54 intervals, eight minima and seven ceilings. The [30 archive records](primary/archive-sites.json) are unchanged. Contains data supplied by UKRI.

## Effect on the reconstruction

The [primary volume](../../../eruptions/calbuco-2015/README.md) rises from 0.3118 to 0.3122 km³. Geographic measured log loss changes from 1.373 to 1.370 and outer-band loss changes by less than 0.001. EN02 maps at 14.87 cm against 13 cm observed. The sensitivity runs yield 0.31174 km³ without EN02, 0.31208 at the inferred shore position and 0.31161 at the printed location (72.530333333° W, 41.223633333° S). The local field relationships carry the position decision.

Sensitivity runs refit Steered Phase Shapes with 1,440 angles, 385 radii and the segmented volume estimator. Their common grid differs from the publication grid.
