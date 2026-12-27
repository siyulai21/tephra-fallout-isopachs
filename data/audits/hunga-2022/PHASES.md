# Hunga, 15 January 2022 · stage and contact evidence

**Current primary survey** · [62 sites and holdout scores](../../../eruptions/hunga-2022/README.md) · [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/hunga-2022/results/angular-reach+regional-flanks/deposit.png)

The section survey now supplies the catalogue fit. Earlier comparisons below retain their original targets and methods.

**The recovered station table changes the Nomuka-iki constraint.** Use ≥1.5 cm of preserved ash at HT117_tot in the expanded field. The earlier ≥4 cm value depends on an unresolved bulk reading across coral sand. The [signed 59-position reconstruction](README.md) preserves the earlier selection for comparison.

[66 observations at 64 sections](../../inputs/hunga-2022-phases.csv) · [62 reported positions](../../inputs/hunga-2022-expanded-reported.csv) · [Fitting input](../../inputs/hunga-2022-expanded-fitting.csv) · [Map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/40203191a713f92ce585822ab29791720e17dcb7/eruptions/hunga-2022/results/expanded-transport-trend.png)

## Station reconciliation on 24 December 2026

We revisited the [84 original decisions](localities.csv) with [Kelly et al. (2024), Supplemental Table 1](https://doi.org/10.1007/s00445-024-01744-6) and [Wu et al. (2026), pp. 3–4](https://doi.org/10.1016/j.epsl.2026.120041). [Wu Appendix B](https://ars.els-cdn.com/content/image/1-s2.0-S0012821X26002244-mmc2.xlsx) now supplies the missing crosswalk. Use Table S1 column C for stage, D and E for latitude and longitude, and I–K for setting, stratigraphy and comments. Workbook SHA-256 values are `17c7be236b688f4248a9dd699eeb0c4d6ec5e8e364140e5377af4bc3982adb66` (Kelly) and `75110fe472c47456cf852dbfc336e744de6603b3d1ce1ab1f785e193ac42a8b6` (Wu).

* **HT117_tot.** Kelly row 66 gives 4 cm in I and 4.5 cm in T. Wu rows 18–20 place HT117A, B and C at that exact position above the coral sand left after tsunami scour. Each field note reports about 1 cm. Use the paper's 0.5–1 cm per bed for S6, S7 and S8. Preserve three intervals on one partial section and use their lower endpoints once in the expanded survey. Neither the sand thickness nor any washed-away ash can be recovered by subtraction.
* **HT87A, Teekiu.** Row 13 describes sheltered basal ash. The text names this sample and gives 0.5–1 cm for S4. **HT32, Utukehe.** Row 15 K gives 0.5–1 cm of S5 on a tile floor between tsunami beds. Use this local reading over the general millimetre description. The coincident HT33A subsample lacks a separate thickness. **HT35, Tsunami Rock.** Row 17 K places patches of 1–2 cm of S6 on washed brown sand. These three additions give minima of 0.5, 0.5 and 1 cm for the sequence.
* **HT128/129.** Wu rows 14 and 33 at the same Tonumea coordinates support S4 below and upper ash above tsunami material. Keep Kelly row 72's 3–4 cm interval once. The allocation to particular upper stages remains ambiguous. HT55, Wu row 37, retains one bulk reading for S3–9.
* **Other stages.** S1 and S2 include rafted material from earlier activity. Scattered S3 lapilli do not supply a separate bed thickness. At HT118 (row 21) the S9 ash is described only as a few millimetres at a different site. Do not append it to HT117. S10 comprises submarine bombs.
* **Whole local deposits.** Kelly I and T identify totals at HT30, HT36, HT44, HT83a, HT89b and HT116a. T–U describe HT60 on an abandoned floor. HT104 shows possible washout and HT99 gives a numerical floor. The [section audit](README.md#local-section-coverage) adds 49 inferred whole sections and one further partial section. The totals are 56 complete and eight partial.

## Marine caps

Wu p. 4 and Table S1 rows 29 and 31 describe RV Araon **BC01 and BC07**. The mixed beds are less than 3 cm thick, with fall on top of transported material. Each gives an upper bound on the surviving cap alone. Retain both as partial sections at the authors' rounded coordinates. Neither ceiling bounds the entire sequence, so both stay outside the expanded fit. BC06 and GC03 stop within current deposits and cannot supply quantitative fall thicknesses.

The [earlier TM-6 assessment](README.md) still applies. Chaknova et al. (2025), Table 1, Fig. 6 and §§3.2.1 and 4.2.2 constrain only the inclined central cap to 0.5–2 cm. The fallout interpretation remains provisional. All fitted sites still lie in a narrow range of distances. Neither contact evidence nor extra records on Tongatapu constrain the inner plume.

## Volume and prediction checks

[Reproduce](../../README.md) with `hunga-2022`. The transport-trend median-map integral rises from 2.10822 to **2.25944 km³**. The pointwise quartile maps integrate to 1.26374 and 4.30436 km³. These are separate surfaces, with no joint volume interval. Only two displayed levels meet the map criteria. There is insufficient contour support for exponential, power or Weibull volume estimates.

Measured geographic log loss rises from 0.2783 to 0.2872 for 51 readings. Nominal 95% coverage rises from 97.92% to 100%. The one-sided score on withheld minima falls from 2.1605 (three floors) to 0.6829 (six). Fitting at the thresholds still makes the field sensitive to preservation. Measured quadrant loss falls from 1.1335 to 1.0596 and distal loss rises from 0.0933 to 0.3187 (14 to 15 readings). Coverage is 100% on both. The samples and splits change between surveys. More sheltered sites on the same island do little to constrain the long offshore extrapolation.

The gap-thinning comparison has the same three integrals and the same limit on contour support at this precision. Measured geographic loss rises from 0.2966 to 0.3672. Expanded quadrant and distal losses are 1.1908 and 0.3319. All three splits have 100% coverage. The geographic minimum score is 0.7606. Use `--model angular-reach+gap-thinning` in a fresh directory.
