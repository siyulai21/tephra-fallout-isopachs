# Three section traces from a building-impact study

[Return to the field audit](README.md) · [Measured pixels and crosswalk](biass-sections.json) · [Model and raster samples](biass-support.json) · [Reader](../../../benchmarks/tajogaite_corazoncillo.py)

[Biass et al. (2024)](https://doi.org/10.1007/s00445-023-01700-w), Figs 1c and 3a, report cumulative thickness curves at LP5, LP68 and LP75. These plotted section totals were recovered after the 282-location survey and its model inputs were fixed. The original [locality ledger](localities.csv) and [archive probes](archive-sites.json) record the evidence from the Bonadonna map and specimen workbook. For these three sites the following readings supersede the earlier assessment of available **numerical** evidence. They remain outside the fit.

## What is plotted

![Biass et al. 2024 Fig. 3a, observed section traces and interpolated neighbourhood loading](figures/biass-fig3a.png)

Biass, Reyes-Hardy, Gregg, Di Maio, Dominguez et al., *Bulletin of Volcanology* 86, 10 (2024), [doi:10.1007/s00445-023-01700-w](https://doi.org/10.1007/s00445-023-01700-w), © The Author(s), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Native Fig. 3 cropped to its top panel. The shared date axis is on panel c of the original figure. Precipitation is from AEMET (2023), as credited in the paper.

Read the green, pink and ochre curves against the black centimetre axis. The heavy black line is an interpolation for Corazoncillo, reaching about 67 cm. The other lower curves represent hypothetical cleaning efficiencies. The blue marks use a separate precipitation scale. The three upper curves are explicitly labelled observed. The change points connect stratigraphic stages. Intervening straight lines should not be read as surveys conducted daily. The endpoints estimate the thickness represented in this published reconstruction. The original field sheets, dates of all revisits and any adjustments used to draw the traces are unavailable.

| Label | Trace endpoint cm | Last coloured pixels cm | Primary median and pointwise 95% interval cm | Archived IDW cm | IDW omitting inferred DSM samples cm |
|---|---:|---:|---|---:|---:|
| LP5 | ≈73.7 | 73.10–73.97 | 17.4 (6.7–45.0) | 122.3 | 66.7 |
| LP68 | ≈69.5 | 68.77–69.78 | 18.4 (7.0–48.4) | 187.6 | 67.7 |
| LP75 | ≈58.9 | 58.38–59.25 | 16.6 (6.4–43.4) | 158.3 | 62.2 |

For the **pixel check**, index pixel centres from zero in the PDF's original 1,299 × 1,917 RGB image. Extract the first 600 rows. Locate five axis tick centroids in columns 156–164, using darkness as weight. The fitted vertical conversion is 0.1443 cm/px. For each trace use a ±9 px corridor around its last straight segment. Green minus red, red minus green and green minus blue isolate LP5, LP68 and LP75 respectively. Use only positive colour differences.

Fit a straight line to colour-weighted centre heights through column 901 with three starts at columns 857, 868 and 881. Estimate the final column from integrated colour after each start divided by mean colour per complete column. This assumes a straight stroke with a square-cut end. All three endpoints are in columns 907–908. The maximum centre residual is <0.05 px. As a looser graphical check, project pixel edges for colour differences >40 in columns 905–908. The three ink ranges above result. Neither the small residuals nor those ranges give a confidence interval on the measured section thickness. Round to about 74, 70 and 59 cm for substantive interpretation.

## Position, substrate and alternative readings

Numeric checks use the [specimen records](grain-size-records.csv), [map registration](outcrop-registration.csv), [INSPIRE building screen](buildings.csv), [flow checks](placement.csv) and [Biass Online Resource 1](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-023-01700-w/MediaObjects/445_2023_1700_MOESM1_ESM.pdf). The 2021 and 2024 PNOA WMS images of the neighbourhood are identified in the [retrieval ledger](literature.csv). Their historical years convey the mosaic edition. They need not match an individual field date. The earlier LP surveys and building studies share authors and geography.

Register the three red-orange circles in Fig. 1c using the 250 m bar, north up, with translation tied to LP5 and LP68 in UTM 28N. Their inter-site distance implies 1.594 m/px. Taking a 157 px bar yields a predicted LP75 position within 1.2 m of the independently registered Fig. 1 inset from Bonadonna et al. (2022). Varying bar length between 155 and 159 px gives 1.2–3.6 m disagreement, versus 18.5–24.2 m to nearby LP17. The comparison supports the label. It does not guarantee independence of the cartography or metre-accurate field positioning.

- **LP5.** Workbook rows 112–116 give LU1–LU3, MU1 and LU. There is no full-sequence grain-size row there. The traced total goes beyond those layers. LP5 lies outside the final flow by 165 m, within developed land. Its waypoint is 6.2 m outside the nearest modern mapped building. The orthophoto places the point near a garden and buildings. A ground section is plausible. The thickness also fits between LP34 at 64 cm, 337 m away, and S004 at 80 cm, 285 m away. These checks do not identify the substrate, a possible revisit or effects of ash clearance. This is the best of the three candidates for a future numerical addition with explicit graphical uncertainty.
- **LP68.** Workbook rows 131–136 include LU, MU, UU, TOT and separate layers. The site lies 60 m within final MONIT63. The DSLP-8 survey point is only 4.3 m away. The 18 May 2022 sheet on p. 14 describes two flat concrete roofs of a solar-panel complex, almost buried and surrounded by lava, preserving **50–60 cm**. This is below the 69.5 cm trace. The waypoint, roof comparison and earlier section could be related without referring to the same surface. The modern building screen gives >50 m to a building here. It cannot rule out structures isolated or destroyed by lava.
- **LP75.** The DSLP-6 point is 3.9 m away and the earlier LP17 point 22 m away. LP75 is 102 m within final MONIT63 and near a complex of small buildings engulfed by lava. The DSLP-6 sheet, p. 10, 17 May 2022, records **58 cm** on the roof of structure II. This is close to the plotted value. A literal sum of the component notes gives **61–62 cm**. Layers H 8.5, G 1 + 3.5, E+F 3.5, D 2–3, C fine 2.5, C coarse 6, B 12 including its top, A 22. The source does not resolve the discrepancy. The same property has evidence of collapse and interaction with lava. Do not average the figures, add the log to the curve or treat the proximity as proof of a shared exposure.

A further section in **Fig. 10**, exposed by road clearing near the entrance of DSLP18 in May 2023, had about **60 cm** of LU and MU beneath about 1.3 m of lava. Compare the interpolated ~55 cm for that time. The text describes parallel contacts, a welded upper 1–2 cm and wavy finer layers. The authors could not measure pre-flow thickness at this point. This is interesting counterevidence to a universal large compaction correction but cannot determine a correction factor. The recorded 2022 property coordinate on supplement p. 33 is an approximate locator only. It is not the road exposure coordinate. The ~60 cm section excludes the later UU. It has no assigned principal lower limit.

## What the disagreement can test

The three probes were among the original 218 non-fitting locations. The [signed posterior](SENSITIVITY.md) gives direct pointwise primary-field quantiles at their original locations. All traces exceed the 97.5th percentile of that latent field. A field bed includes local effects such as trapping, disturbance, slope, reworking and possible substrate concentration. The comparison cannot test 95% predictive coverage of measured beds. The strong directional discrepancy warrants checking the [other proximal sites](wrapped-profiles.csv).

In the [Shatto interpolation](RASTER.md), containing pixels at the same points are high. Minimum and maximum values across 11 × 11 cells, 22 m square, are 120.6–124.1, 184.5–190.8 and 154.9–161.7 cm. The nearest input is 286–453 m away. The source calculation uses 7, 9 and 8 of the inferred elevation-difference observations among 15 neighbours. Their weight fractions are 0.252, 0.505 and 0.379. Multiplying weights by depths gives contributions of 69.6, 151.1 and 115.9 cm. Removing those observations and reselecting all neighbours yields the final column of the table above.

These three exposed positions lie within 325 m of one another. They are a post-hoc geographic comparison sharing field and publication lineage, possible roof effects and strongly overlapping interpolation neighbourhoods. Their closer agreement with the recalculated interpolation warrants an independent, matched-site comparison. It does not demonstrate that elevation change is wholly unrelated to fallout or that one interpolator gives a better island-wide or offshore total. Identifying the original dates, surfaces and unrounded totals would materially improve this test.

## Reproduction

The first command checks the archived panel, derived measurements, support distances and source interpolation. The second also verifies the PDF hashes, the full-resolution map check and historical imagery. The last adds a direct read of the verified wrapped probes and native raster with GDAL, using the [source cache](../../sources/tajogaite-2021/README.md).

~~~sh
cache=results/tajogaite-sources
packet=eruptions/tajogaite-2021/results/wrapped-angular-covariance
python -m benchmarks.tajogaite_corazoncillo --verify
python -m benchmarks.tajogaite_corazoncillo --cache "$cache" --download --verify
python -m benchmarks.tajogaite_corazoncillo --cache "$cache" --folder "$packet" --verify
~~~

## Buried section at DSLP-7

The 31 December 2026 recheck of [Biass et al. (2024), Online Resource 1](https://doi.org/10.1007/s00445-023-01700-w) covered all 21 property sheets from DSLP-2 through DSLP-21/2 (PDF pp. 2–44). The PDF matched the [archived hash](biass-sections.json) for impactsM1.pdf. Page 12 places DSLP-7 at 28.609616° N, 17.896451° W on 17 May 2022. The uncleaned section under pāhoehoe has 6.5 cm below local D and 18 cm above it. D is incomplete and the upper assignment to G is tentative. Both intervals belong to the same section. Preserve each measured depth and use **≥24.5 cm** for the sequence. Omit D and any later fallout. No correlation with DSLP-6 roof letters or regional LU, MU or UU is required.

The coordinate locates a property. The footprint and photographs on pp. 12–13 show buildings and lava without identifying the precise exposure or a soil contact. The stratification and explicit absence of cleaning support retained primary fall. The floor assumes no local concentration by runoff, building geometry or displacement. Compaction, loss and burial can reduce the preserved thickness. Compare omission of this property if the surface assumption fails. The closest earlier survey position is S331, about 272 m away (10 cm). The older P1 locality about 334 m away yielded lava specimens. Neither can establish a common section. DSLP-18 is about 1.38 km east and has its own road exposure. T277 on p. 12 refers to a damage assessment and supplies no second thickness.

The p. 10 DSLP-6 roof and p. 14 DSLP-8 roof range retain the decisions above. At DSLP-12 the 130 cm on p. 21 is clearance between roof and lava. The other sheets supply no additional quantified airfall column. The main article Fig. 3a explicitly distinguishes the observed LP5, LP68 and LP75 curves from interpolation and clean-up scenarios. Their end points represent the authors’ reconstruction to 13 December, with no evidence of separate daily measurements.
