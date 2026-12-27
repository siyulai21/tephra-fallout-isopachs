# Monte Burney MB2 in the 2004 fjord cores

## Reconstruction before adding Isla Escarpada · 26 December 2026

The [2004 core revision](https://github.com/siyulai21/tephra-fallout-isopachs/blob/590fb20d95999a4e0a41b55f4feb67c7b1cc71e3/data/inputs/monte-burney-mb2-reported.csv) had 31 stations. See the [current survey](README.md#isla-escarpada) for the additional bed. Angular Reach with regional flanks gives a median-map bulk volume of **8.023 km³**, compared with [6.684 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e4827944417b22aa250871d175fcd3b98713c28c/eruptions/monte-burney-mb2/results/angular-reach+regional-flanks/report.json) on the previous survey. [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/monte-burney-mb2/results/angular-reach+regional-flanks/deposit.png) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/monte-burney-mb2/results/angular-reach+regional-flanks/report.json)

The median at Isla Parlamento is 7.30 cm against 14 cm logged. The 2 cm curve sweeps southeast. The 265° gap limits interpretation of the outer reach. The two new bearings allow a quadrant check for the first time in this comparison. Geographic measured coverage falls from 90.8% to 83.3%. Both fjord sites enter geographic block 0. SKY1 moves from 0 to 1 and PU from 1 to 2. Block 1 covers only three of its six measurements. Outer loss improves on the same eight sites.

To test possible duplication at Bahía Arévalo, refit using the same model and compare independent whole-Earth integrations of the median (two scrambles of 4,096 points). The full sample gives 8.026 km³. Omitting BA1 gives 8.136, omitting BA04 gives 8.251, and omitting BA04 and PAR04 together gives 6.687. These exploratory integrals have slightly different quadrature from the published grid. Both one-record omissions leave the change from the previous edition positive. The separate site decision rests on marker depths and positions.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Membership unchanged.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.485 (27) | 83.3% | 0.324 (1) | — | 2.048 (3) |
| Quadrants | 2.293 (27) | 100.0% | 0.342 (1) | — | 2.764 (3) |
| Outer distance band | 1.241 (8) | 100.0% | — | — | — |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.329 (25) | 90.8% | 0.177 (1) | — | 1.886 (3) |
| Outer distance band | 1.288 (8) | 100.0% | — | — | — |

[Steinke, Baeza, Stein and Kilian (2005)](https://hdl.handle.net/10013/epic.22948),
*Sediment characteristics of a fjord transect across the Southern Andes
at 53°S*, [conference poster](https://epic.awi.de/id/eprint/12529/1/Ste2005e.pdf),
Figs. 3, 5a–b and 7, locate two cores west of the main Skyring survey.
[Baeza Urrea (2005)](https://freidok.uni-freiburg.de/data/2415), pp. 166
and 187, reports the corresponding core intervals, citing Steinke’s
work in progress. The figures place the named Burney horizons at
about 315 and 445 cm. The 4254 cal yr BP poster markers and Baeza’s
4281 ± 86 cal yr BP beds represent MB2 in these logs.

| ID | Core and survey | Printed position | Recovery and water depth | Ash contacts | Bed |
| --- | --- | --- | --- | --- | --- |
| BA04 | Bahía Arévalo, March 2004, Fig. 5b | 52°41.589′ S, 73°23.600′ W | 0–990 cm in 5 m | 312–318 cm, p. 166 | 6 cm |
| PAR04 | Isla Parlamento, September 2004, Fig. 7 | 52°47.358′ S, 73°40.254′ W | 0–490 cm in 15 m | 438–452 cm, p. 187 | 14 cm |

The marker bands coincide with distinct magnetic susceptibility peaks.
Use the reported contact differences, independently of the peaks’
widths or the intervening reflections on the adjacent acoustic surveys.
Both records include sediment above and below the named bed and no
reported gap across it. Infer complete local coverage and keep one
undifferentiated distal measurement per core. The original fine-scale
eruptive sequence remains unresolved. Focusing and redistribution
remain possible in the bays. No correction for either is applied.

## Locations and possible duplicate records

Use the printed degrees and decimal minutes, assuming WGS84. No
station datum is specified. The sites are 21.58 km apart. Geodesics
from the catalogue vent place BA04 at 40.41 km toward 179.4° and
PAR04 at 54.31 km toward 199.7°. Keep the given fixes even where the
general shoreline mask classifies them as land.

* **Parlamento.** The poster labels the marine core west of the Gran
  Campo Nevado and northeast of Tamar. Baeza’s “37 km north–west”
  on p. 187 conflicts with this map. The Fig. 6 Tamar position gives
  13.44 km northeast to PAR04. Baeza’s own TA-1 at 582362, 4138221
  (p. 186, interpreted as UTM 18S) gives 14.13 km northeast. The
  [registered](registration.json) PALM1 mark in [Kilian et al. (2013)](https://doi.org/10.4067/S0718-686X2013000200001)
  Fig. 2 lies 1.40 km from the core, comparable to the map symbol
  width. Use Fig. 7 once. Do not add a second PALM1 or assign this
  thickness to the acoustic reflector at Tamar.
* **Bahía Arévalo.** Fig. 5a labels the sonar traverse from
  52°41.3′ S, 73°23.4′ W to 52°41.7′ S, 73°24.1′ W. The printed
  core latitude and longitude fall within those bounds. Baeza puts
  the core northwest of Isla Zañartu, consistent in direction. The
  older compiled BA1 mark in Kilian et al. (2013) plots **7.79 km
  east** of the Fig. 5b fix, near the outlet of Lago Muñoz Gamero.
  The 2013 Fig. 4 column shows about 4.2 m depth to the ash in 6 m
  water and labels the core 905 cm, while p. 15 says 9.8 m. That
  internal discrepancy makes length alone unreliable for matching.
  The position, water depth, marker depth and reported >10 cm
  thickness differ from the 2004 core. Keep BA1 as a separate
  minimum pending a shared expedition identifier. Do not overwrite
  the mapped BA1 or turn the two readings into a range. Omitting
  BA1 or BA04 separately tests possible duplication.
* **Other profiles.** Fig. 4 repeats the Skyring sequence. Figures
  6 and 8b supply no equivalent quantified MB2 log at Tamar or
  Parker. The thin acoustic reflector described at Zañartu on
  p. 166 cannot determine a fallout thickness.

## Reproducible shoreline check

Use [ESA WorldCover 2020](https://doi.org/10.5281/zenodo.5571936) v100
and [2021](https://doi.org/10.5281/zenodo.7254221) v200, tile S54W075.
For longitude λ and latitude φ take zero-based column
`floor((λ + 75) × 12000)` and row `floor((−51 − φ) × 12000)`.
At an exact longitude cell edge use the eastern cell. Inspect a
41 × 41 cell window around each central cell. Counts give class
80 (permanent water) cells among 1,681. A check on the geography
cannot establish substrate conditions in 2004 or the exact borehole.

| Position | Row, column | Class 2020 / 2021 | Water cells 2020 / 2021 |
| --- | --- | --- | --- |
| BA04 | 20317, 19280 | 80 / 80 | 795 / 641 |
| PAR04 | 21471, 15949 | 80 / 80 | 867 / 647 |
| BA1 map | 20360, 20661 | 10 / 10 | 310 / 264 |
| PALM1 map | 21621, 15970 | 80 / 80 | 1469 / 1424 |

BA04 lies at the land–water fringe. In 2021 the next cell west is
grassland. BA1 falls on tree cover about 0.13 km from classified
water, a fraction of the size of the station symbol. No point was
moved to a shoreline. © ESA WorldCover project 2020 and 2021, CC BY
4.0. Contains modified Copernicus Sentinel data processed by the ESA
WorldCover consortium.

The search followed Baeza’s references to Steinke under both the
German and English titles through the Deutsche Nationalbibliothek
and AWI ePIC records. The poster resolves positions that the
descriptive bearings alone could not. Steinke’s original coordinates
and log labels take precedence over regional locations.

| Edition | SHA-256 |
| --- | --- |
| ST05, AWI Ste2005e.pdf | 0e0823f0147cbbfc14229e7c6dd97e19b5212592e6baa80a13b7fcacdae83599 |
| B05, [original fingerprint](skyring-provenance.json) | d60cc5be06d387afcfadea9e33683dcb135f1e1e7d03dcd532bd46119f46e142 |
