# Aso-4 at Umagaeshi, Iwate

**JMA-V12 adds a 20 cm bed at 39.832250° N, 141.040833° E.** The hole is 10.38 km from the nearest existing station, ASO-LEGACY-043. The [field record](umagaeshi.csv) retains the local thickness without assigning an eruptive pulse. The [earlier LM8 and Nojiri decisions](nojiri.md) stand.

## Reading the core

Itō & Doi, 岩手山のボーリングコア, in the March 2011 [JMA core report](https://www.data.jma.go.jp/vois/data/tokyo/STOCK/kaisetsu/CCPVE/CCPVE07.html), [pp. 111–112](https://www.data.jma.go.jp/vois/data/tokyo/STOCK/kaisetsu/CCPVE/CORE/core_05.pdf#page=17), identify fine pale yellow-grey Aso-4 ash by the refractive indices of glass, hypersthene and hornblende. The [first column, p. 114](https://www.data.jma.go.jp/vois/data/tokyo/STOCK/kaisetsu/CCPVE/CORE/core_05.pdf#page=20), sample JMA-V12-7-1, gives 18.00–18.20 m. Weathered ash above and silt below delimit the preserved bed. The interval with poor recovery higher up does not intersect either boundary. Treat this section as locally complete. Refractive indices support the eruption tie but do not identify 4X or another specific fall.

The chapter and [station register](https://www.data.jma.go.jp/vois/data/tokyo/STOCK/kaisetsu/CCPVE/CORE/core_09.pdf#page=9) identify 岩手山馬返し, 608.2 m, 39°49′56.1″ N, 141°02′27.0″ E. Use degrees + minutes/60 + seconds/3600 and assume the modern Japanese datum is interchangeable with WGS84 at field scale. A CiNii search on 28 December 2026 for 岩手山 馬返し and the Aso-4 marker did not establish a second independent contact measurement here. The [receipt](umagaeshi-provenance.json) records report hashes.

## Why the volume moved

The [whole-section reconstruction](../../../../eruptions/aso-4/README.md) fits **4.03 cm** at the hole, well below the observed 20 cm. With the same Steered Phase Shapes settings, dropping V12 restores 627.03 km³. With V12 the estimate is 530.49 km³. Of the 96.54 km³ decrease, 80.34 km³ comes from the extrapolated tail (350.85 to 270.51 km³). The outer slope against square root of area steepens from 0.000697 to 0.000811 per km. The initial field alone gives 542.74 km³ before the log amount adjustment of −0.02283. Measured spatial-block error worsens from 1.076 to 1.101 while outer-quarter error improves from 1.047 to 1.017.

Refit the phase register with `evidence.reconstruct` and the published scenario, changing only the V12 thickness to 18, 19, 21 or 22 cm. Results span 530.486–530.494 km³. The shift depends on including the location and refitting the field, with little sensitivity to small contact errors. For a separate check, the source survey at 1,440 bearings and 385 radii with the segmented tail gives 631.63 km³, 628.41 without V12 and 628.44 treating it as a ceiling. The source survey includes three partial ceilings excluded from the section model. The two fits show how poorly the offshore extent is constrained.
