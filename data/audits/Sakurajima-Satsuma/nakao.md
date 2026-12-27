# Sakurajima P14 and the buried soils of southern Kyushu

## Current reconstruction · 26 December 2026

The [revised survey](../../../eruptions/sakurajima-satsuma/README.md) has 76 stations. Angular Reach with regional flanks gives a median-map bulk volume of **7.877 km³**, compared with [7.931 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/sakurajima-satsuma/results/angular-reach+regional-flanks/report.json) on the previous survey. [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/sakurajima-satsuma/results/angular-reach+regional-flanks/deposit.png) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/sakurajima-satsuma/results/angular-reach+regional-flanks/report.json)

Nakao is the only change to the numerical survey. Comparing the two editions isolates the effect of omitting the soil thickness. The 8 cm outline still misses four stations. The median at trench 8 is 14.67 cm against 35 cm logged. At 天神段 it is 26.05 cm against 25 cm. The southern offshore arc between islands has little direct support. Geographic measured loss decreases while outer measured loss increases slightly. Both sample counts fall by one.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Removed `GSJ-1A-30`.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.015 (61) | 98.6% | 1.636 (6) | 0.291 (2) | 2.439 (7) |
| Quadrants | 1.046 (61) | 96.7% | 1.909 (6) | 0.514 (2) | 2.334 (7) |
| Outer distance band | 1.126 (16) | 100.0% | 0.309 (1) | — | 2.971 (2) |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.054 (62) | 98.7% | 1.686 (6) | 0.209 (2) | 2.515 (7) |
| Quadrants | 1.046 (62) | 96.7% | 1.909 (6) | 0.516 (2) | 2.331 (7) |
| Outer distance band | 1.100 (17) | 100.0% | 0.309 (1) | — | 2.971 (2) |

## What the 30 cm at Nakao measures

[Kagoshima report 99 (2006), 中尾遺跡・四方高迫遺跡 2](https://doi.org/10.24484/sitereports.22753), pp. 14 and 17 (PDF pp. 26 and 29), describes the material behind W31 in [GSJ Open-File Report 737](../../sources/sakurajima-satsuma/gsj-737.xlsx). The accompanying GSJ note for 1A-30 cites p. 14.

* Layer VIII is a blackish brown soil about **30 cm** thick. Satsuma ejecta occur locally as scattered pumice. In squares 50–51 L, the excavators separate two parts of VIII and describe granules in the darker lower part. They give no continuous primary ash layer, grain inventory, thickness of the lower part or measure of loss.
* Remove `GSJ-1A-30` from the P14 register and its single-field survey. Retain the observation of scattered pumice at the [original site](selection.csv) (130.905859° E, 31.319834° N). There is no way to bound original fallout from the host thickness alone. The archive preserves the [previous register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/sakurajima-satsuma-pre-nakao-phases.csv).
* The later section on p. 131 describes a distinct IX at 四方高迫. Its layer number cannot supply a thickness for VIII at Nakao. The K-Ah VIa and VIb package at p. 14 is about **20–60 cm across the investigation area**. The authors specify the spatial scope above the column. Neither that range nor the schematic column gives a measured value specific to M–N 41. Seek a scale and paired contacts on the individual wall records.
* A nearby comparison at 榎木原, [Kagoshima report 44 (1987)](https://doi.org/10.24484/sitereports.23009), pp. 23–24, also describes scattered Satsuma pumice in soil (13) and post-depositional movement. GSJ W30 reads 18 cm from the schematic column. Keep the exclusion. The continuous deposit is described only nearby, without a location. The K-Ah discussion distinguishes basal pumice and ash from missing flow material but lacks a separate measured fall thickness.

## Separate horizons in two excavations

Use the D/E coordinates of the GSJ workbook as site proxies. No trench-level precision is implied. The same excavation can constrain eruptions separated by thousands of years. Do not combine their measurements.

| Excavation | P14 | Kikai–Akahoya | Other evidence |
|---|---|---|---|
| [天神段遺跡２, report 6 (2016)](https://doi.org/10.24484/sitereports.22418), part 2, pp. 267–270, Table 1. GSJ row 21 | Retain 25 cm of yellow-white VIII between VII and IX. Dispersed pumice higher in VII includes younger Sakurajima material. | Add 10 cm of Vc between Vb and VI. The tephra study explicitly identifies Vc as K-Ah fallout. | The same table gives 3 cm for the grey-white II below topsoil and above IIIa. At N-18, sample 1 supports An-ei P2 by stratigraphy and orthopyroxene. The authors report a lower glass refractive index and discuss hydration. Scattered clasts at E-5 (pp. 289–290, 294) give no second thickness. |
| [栫遺跡, report 78 (2004)](https://doi.org/10.24484/sitereports.64899), p. 11, trench 8. GSJ row 36 | Retain 35 cm of Satsuma ash between 40 cm of blackish brown soil and 25 cm of sandy soil. | Add the discrete 20 cm between an overlying **secondary** 20 cm accumulation and 30 cm of light brown soil. | The wider primary ash range on p. 14, Fig. 5, is 10–30 cm. Use only the trench reading. |

Both [K-Ah beds](../../inputs/kikai-akahoya-phases.csv) have enclosing horizons. The complete local markers lack an individual pulse assignment. Neither measures opening Unit A separately. The [P2 log](../../inputs/sakurajima-anei-phases.csv) likewise identifies an eruption without resolving its pulses. The positions of 天神段 and the previously included 野方前段 B site differ by about 0.59 km. Each has its own logged sequence.

The search followed 桜島薩摩, 薩摩火山灰, 安永, アカホヤ, Sz-S and K-Ah through GSJ site notes and the accessible Nara site reports. Some parts of the series returned HTTP 429. No new offshore section emerged from these excavation records. Reopen individual wall scales and the missing parts of 城ヶ尾 and 仁田尾 when accessible. The [previous audit](uenohara.md) covers the F-6 relocation, B-16 exclusion, Uenohara and other GSJ profiles.

| Site report and part | SHA-256 of the primary PDF |
|---|---|
| 22753, 1 | `51c332bef3d18476d4fb733d1510f90ced2b52d627aa16eb40ed5e0da6473426` |
| 23009, 1 | `40d25a5733c72f94779fb5b2f99efcb44962b0e1e7819cbfda145a07d903e13a` |
| 22418, 2 | `86feb6c2e87bfb04f21392126b87999e636ad3e6eeccf58928141b6697742fe5` |
| 64899, 1 | `76072a6fccdebaa7066cc0f5385497c2bde46fe12ae76dde0ca4abf9be794826` |
