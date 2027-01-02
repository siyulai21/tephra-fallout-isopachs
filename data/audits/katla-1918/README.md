# Katla 1918 · airfall over ice and soil

[Evidence and contacts](FIELD.md) · [Station checks](stations.csv) · [Profile register](profiles.csv) · [Section readings](../../inputs/katla-1918-phases.csv) · [Source fingerprints](provenance.json) · [Comparison design](design.json)

**What does one mapped thickness mean here?** It estimates the local bulk layer left by the explosive sequence of 12 October to 4 November 1918. Ice flow moved some beds more than 10 km. The eight ice records refer to their estimated deposition sites. On land most measurements describe the buried, compacted layer. Four dated observations supply lower bounds on the full eruption. Fresh depths, century-old soils and restored ice cannot be put on a uniform density or preservation basis from these sources.

![Katla survey positions, six paired ice marks and black bed thicknesses read in the four thesis groups.](stations.png)

The 268 sections occupy 252 locations. Of these, 262 record the complete local layer. The six partial sections comprise four timed observations, a patchy bed and an isolated log. The [reported totals](../../inputs/katla-1918-reported.csv) comprise 239 measurements, six ranges, six minima and 17 conditional ceilings. [The bed review](FIELD.md#bed-review--2-january-2027-utc) covers every section.

The [new observations](FIELD.md#timed-records-and-gæsavatn) add late fallout at Akureyri and Húsavík and a [buried layer at Seljaland](FIELD.md#located-soil-surveys). The northern estimates share a footprint calibration. No day has enough independent positions for a phase map. The sector between the ice cap and the northern towns still has little control.

[Current reconstruction and holdouts](../../../eruptions/katla-1918/README.md) · [Earlier sensitivity cases](sensitivity.csv) · [Comparison protocol](FIELD.md#comparisons-fixed-before-publication)

## Original 265-section comparison

The estimates and checks below refer to the preceding input at `7f8277d81a48d2cd480dce751d9620314485231c`. The [design](design.json) pins that phase register. Its fitting CSV SHA-256 was `be266619029a9f529f87628104045c2241c944bff765960c5c3e6488026a7df7` and the section digest was `ce00428590c60469a80225cea0906a9419b777d7aeb66bf41c98b731e0dc4a8a`.

**The previous conditional bulk estimate was 0.7773 km³.** The whole-section Single reconstruction includes 0.6918 km³ within the 0.595 cm join and 0.0855 km³ (11.0%) in the exponential tail. The [published reconstruction](https://doi.org/10.33799/jokull2021.71.021) gives 0.95 ± 0.25 km³, about half on ice. The methods share some critical ice evidence. Agreement within that interval therefore provides limited corroboration. No correction to dense rock equivalent or fresh volume is implied.

**The perimeter is poorly supported.** The 0.5 cm contour encloses 244 of 265 sections (92.1%). The 1 and 2 cm contours enclose 198 and 36. All 12 levels through 1024 cm form closed loops around the mapped vent and at least one observation. Only CAN supports the two innermost levels. The 1 cm maximum extends about 65 km almost due north. Four Sléttjökull sites constrain the first 14–16 km of that direction. The rest is mostly extrapolation. The historical reports document shifting winds and wide distal fallout. The single smooth lobe cannot resolve that history.

**Southward reach is too short.** The mapped layer gives 1.82 cm at Gæsavatn against 6–8 cm and 0.69 cm at Vík against at least 2 cm. It also falls below the partial beds at RS37 and Gígjökull 903I. It exceeds six of the 17 upper limits, all in the Sol series. The ice estimates disagree in opposite directions at KO (461 cm fitted against 230) and SO (33 against 120). Neither registration uncertainty alone nor the choice of one modern soil survey explains this pattern. The coarse spatial coverage, changing dispersal and differences in preservation limit interpretation.

The spatial-block mean absolute log error on measured beds is **0.620** (239/239), compared with **0.386** in the outer quarter (56/56). On the same sets before segmentation the errors are 0.538 and 0.363. Block log distances for four minima, five ranges and 17 ceilings are respectively 1.143, 2.151 and 0.050. The outer-quarter constraints all score zero distance, with only one minimum, two ranges and eleven ceilings. A satisfied inequality still leaves the true thickness unresolved.

### Sensitivity to the field evidence

Of 90 alternatives, 13 trigger the predeclared screening criteria, including five with more than a 20% change in volume. These are stress tests of support and preservation, with no model selection. The ranges below are not confidence intervals.

| Change | Volume (km³) | Interpretation |
| --- | ---: | --- |
| Remove all ice / remove only CAN | 0.380 / 0.505 | The proximal pile and glacier field carry much of the volume. Without ice the tail alone accounts for 0.215 km³. |
| Remove CAN, KO, SO and KO19 / remove the four northern ice sites | 0.251 / 0.956 | Removing proximal maxima and removing the northern controls move the integral in opposite directions. |
| All ice as minima / KO and SO alone as raw minima | 1.413 / 0.762 | Making every ice thickness one-sided permits much greater thickness. Restoring only half the KO and SO correction gives 0.659 km³. |
| CAN at 15 / 35 m | 0.668 / 0.823 | The photograph bounds a local pile. Its precise location relative to several vents remains uncertain. |
| Remove Reykjavík | 0.922 | The 1 cm reach grows to 83 km. A single far-west loading affects the extrapolated region. |
| Remove all archive profiles / retain only one log per coordinate | 0.819 / 0.782 | Soil sampling strongly affects local predictions, with a smaller effect on total volume. |
| Swap Hnausar and Núpsheiði / use the second ice registration | 0.778 / 0.785 | These cartographic alternatives matter less than the status of the ice thicknesses. |

The three Atlas relief scales, section labels, bounds and download citations were checked against the source tables. The gridded predictions agree with the tabulated fitted values within 0.025% at all sections. The operational display retains the extended-perimeter warning.

## Preservation and sampling in 2019

[Sources and rights](../../sources/katla-1918/README.md) · [Site summaries](sites.csv) · [Sections](sections.csv) · [Paired readings](readings.csv) · [Variation](variation.csv) · [Sampling contrasts](sampling.csv) · [Location checks](markers.csv) · [Search record](SEARCH.md)

**One exposure gives a poor guide to spatial variability in this survey.** At Snæbýlisheiði the average within-section standard deviation of preserved Katla tephra thickness is 5.57 mm. Across the 210 individual readings, the corresponding pooled standard deviation is 21.69 mm. Differences among the 21 section means account for **88%** of the observed variance. With 20 readings drawn from this finite survey, distributing them over 20 sections instead of two reduces the root mean square error of the site mean from 14.02 to 1.97 mm.

The original **preservation and sampling audit** addresses variation within the six sites. Only the six published station means enter the wider reconstruction above. The observations come from accessible, vegetated sections in a limited sector of the deposit, a century after the eruption. Their relation to initial thickness is uncertain. The six sites cannot establish a whole-eruption volume. The geographic and temporal coverage of the wider historical survey remains a high priority for source recovery.

## What each row represents

The 12 October to 4 November 1918 eruption produced multiple fallout axes and a layer now buried in Icelandic soils and preserved in glacier ice. [Thompson et al. (2023)](https://doi.org/10.1016/j.catena.2023.107025) surveyed the K1918 layer at six sites in Skaftártunga, South Iceland, in June and August 2019. They selected sections with a continuous layer and distinct boundaries. Exposures occurred along eroding soil margins, where vegetation and erosion history can affect burial. Sections within sites were 2–186 m apart. A typical section contributed ten measurements of the layer and ten of the overlying soil at roughly 10 cm intervals. Tephra thickness was recorded to the nearest mm. The site coordinates apply to the survey locations. There are no individual GPS coordinates in the thickness supplement.

| ID | Site | Sections | Reported mean layer (mm) | Mapped reference (mm) | Printed difference (mm) | Difference of displayed means (mm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| K19-01 | Hellnaska | 12 | 19.3 | 20 | −1 | −0.7 |
| K19-02 | Fremri-Tólfahringar | 12 | 28.1 | 30 | −2 | −1.9 |
| K19-03 | Núpsheiði | 12 | 17.1 | 50 | −33 | −32.9 |
| K19-04 | Krókur | 12 | 30.4 | 50 | −20 | −19.6 |
| K19-05 | Hnausar | 12 | 38.8 | 30 | +8 | +8.8 |
| K19-06 | Snæbýlisheiði | 21 | 34.9 | 50 | −16 | −15.1 |

The [transcription](../../sources/katla-1918/tables.csv) joins Tables 1–4 **by name**. There are 810 tephra and 810 soil measurements in the published design. Only 210 tephra–soil pairs could be verified row by row in [supplement 2](../../sources/katla-1918/k1918-mmc2.csv.gz). Sections A through U each have ten readings, with labels 1–5 appearing twice. The ledger distinguishes those runs only by their order. The field meaning of the repeated numbering is unspecified. It preserves both cells in each pair, the original line and the printed index.

The supplement has no site-name column. Snæbýlisheiði is the unique 21-section site. It is also the only one with 21 grain-size samples, consistent with the A–U identifiers in [supplement 1](../../sources/katla-1918/k1918-mmc1.csv.gz). The mean layer and soil thicknesses, variation summaries and soil range independently match the article. All 42 displayed section means and all 21 annual soil accumulation estimates agree with the 210 pairs under the paper’s 101-year convention. Five other sites have published summary statistics and plots but no resolved section-by-section table here. Do not substitute 600 independent readings at five coordinates, count soil depths as tephra, or add the grain-size bins.

## What the dispersion represents

Thompson et al. describe calculating descriptive statistics by section (§2.4). Their reported standard deviations and coefficients of variation (CV) for Snæbýlisheiði reproduce to the printed precision using the **mean of section population standard deviations** and that value divided by the overall mean. Use of `n−1` instead of `n` would give mean within-section standard deviations of 5.87 and 12.75 mm. The numerical match identifies a compatible calculation for this one site. It does not determine the authors’ exact software procedure at the other sites.

| Quantity | K1918 thickness | Overlying soil |
| --- | ---: | ---: |
| Observed range (mm) | 7–101 | 100–515 |
| Mean (mm) | 34.86 | 183.27 |
| Range of 21 section means (mm) | 10.4–82.3 | 111.2–496.9 |
| Mean section population SD (mm) | 5.57 | 12.10 |
| Corresponding CV (%) | 15.97 | 6.60 |
| Pooled population SD (mm) | 21.69 | 87.77 |
| Pooled CV (%) | 62.22 | 47.89 |
| Within sections, mean population variance (mm²) | 56.59 | 258.05 |
| Between sections, population variance of means (mm²) | 413.92 | 7445.26 |
| Between-section share (%) | 87.97 | 96.65 |

Each section has the same number of observations. The pooled population variance equals the mean of the within-section **variances** plus the population variance of the section means. Squaring the mean section SD would give a different answer. The 88% share describes these observed sections, with no correction for finite-sample noise in each mean. It cannot be interpreted as a fraction of initial fallout variance, an error bar on the eruption or a universal correlation parameter.

## Sampling the observed sections

[Sampling calculations](sampling.csv) describe a finite population experiment on the supplied readings. Draw `s` of the `M = 21` sections uniformly without replacement, then `k` of the `n = 10` readings uniformly without replacement within each selected section, independently between sections. Estimate the published survey’s complete finite mean by averaging the selected values. Let `B` be the sample variance of the 21 means and `W` the mean of the 21 sample variances within sections. Both use sample divisors (`M−1` or `n−1`). The exact variance of this unbiased estimate is

```text
Var(mean) = (1/s − 1/M) B + (1/k − 1/n) W/s
```

The first term is the variance of the mean of the selected full-section means. The second averages the conditional subsampling variance. The square root gives RMSE relative to the measured finite mean. A separate column computes simple random sampling from the pooled 210 values, ignoring section labels. The [tests](../../../tests/test_iceland_katla.py) enumerate every such two-stage sample in a smaller population to check the calculation.

| Total readings | Concentrated design | RMSE (mm) | More sections | RMSE (mm) | Pooled simple random draw (mm) |
| ---: | --- | ---: | --- | ---: | ---: |
| 20 | 2 × 10 | 14.02 | 20 × 1 | 1.97 | 4.62 |
| 40 | 4 × 10 | 9.38 | 20 × 2 | 1.51 | 3.09 |
| 80 | 8 × 10 | 5.80 | 20 × 4 | 1.23 | 1.91 |
| 120 | 12 × 10 | 3.94 | 20 × 6 | 1.12 | 1.30 |

The more distributed designs nearly exhaust the 21 known sections. Their numerical advantage depends on that finite target. The original selection of locations was purposive. These calculations do not price travel, identify the mean across the surrounding landscape, measure spatial independence or establish how many sections suffice at a new eruption. They show why the number of readings alone is a poor account of sampling effort.

## Which site is where

[Native source region](../../sources/katla-1918/figure-1-sites.png) · [Label and control ledger](../../sources/katla-1918/figure-1.csv) · [Registration](registration.csv) · [Marker residuals](markers.csv) · [Name distances](place-names.csv) · [All site distances](distances.csv)

![Site region of Thompson et al. (2023) Fig. 1. The map labels the northern circle Hnausar and the southern circle Núpsheiði, opposite the order in Table 1.](../../sources/katla-1918/figure-1-sites.png)

*Study area from Fig. 1 of Thompson et al. (2023), © the authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original pixels cropped to the six sites. Red isopachs adapted by the authors from Larsen et al. (2021), relief from Porter et al. (2018), ArcticDEM. [Source geometry, credits and complete figure](../../sources/katla-1918/README.md).*

The article’s Figure 1 places **Hnausar north of Núpsheiði**. Table 1 places Núpsheiði 2.36 km from Hnausar, nearly due north. The text on p. 9 calls Núpsheiði–Krókur the closest pair at about 2.1 km, supporting the figure’s labeling. Table 1 gives 3.78 km for that pair and 2.04 km from Hnausar to Krókur, the closest pair under the tabulated names. Its farthest pair, Hellnaska–Snæbýlisheiði at 22.32 km, agrees with the paper. The earlier thesis repeats the table and map conflict. That is one survey lineage.

Two checks give the following evidence.

| Check | Núpsheiði | Hnausar |
| --- | ---: | ---: |
| Figure circle to same-name Table 1 coordinate | 2492 m | 2241 m |
| Figure circle to other Table 1 coordinate | 178 m | 119 m |
| Table 1 coordinate to corresponding IS 50V name geometry | 85 m | 279 m |
| Other coordinate to that IS 50V name geometry | 2439 m | 2597 m |

1. Use the other four field sites as controls. In the [native RGB image](../../sources/katla-1918/README.md), take the centroid of pixels with every channel greater than 248 in the 37 × 37 window around each visual pick. White circle interiors give 857–902 pixels each. Assume WGS84 for Table 1, whose datum is unspecified, and project to ISN93 / Lambert 1993. Fit an equal-weight similarity `E+iN = a(x−iy) + b`. The [coefficients](registration.csv) give about 30.02 m per pixel and 1.29° rotation. For example the marker labeled Núpsheiði is at (1431.010, 367.494) pixels, which maps to about (520699, 366567) m. Table 1 places Hnausar at (520822, 366695) m. The control residuals are 173–299 m in-sample and 233–925 m when each control is predicted from the other three. Across all four leave-one-control-out registrations the two disputed markers are each within 317 m of the opposite name’s coordinates and over 2 km from their own. Marker radii alone are roughly 0.6 km. These distances diagnose a label transposition at map scale. They are too imprecise to refine the printed coordinates.
2. Compare each Table 1 location with the [Náttúrufræðistofnun IS 50V geographic names](../../sources/katla-1918/README.md#independent-place-names). The feature for Hnausar is a named hill point and that for Núpsheiði a line naming a heath. These independent names support Table 1. Distances are to the nearest point of each recorded name geometry. A geographic name is not a survey monument. For Hellnaska, the two nearby Hellnasker features are possible geographic context only. Their spelling differs.

Preserve Table 1 as the best supported association of **names** with coordinates, record the conflict on both sites and join the other tables by printed name. This does not resolve which labels the field notebooks or calculations actually used. Recovering the original logs or survey GIS project could change the assignment. No station thickness or position has been digitized from the isopachs.

## What the “initial” reference can support

Thompson et al. §§2.2 and 3.3 derive the initial thicknesses in Table 4 from the isopachs in [Larsen et al. (2021)](https://doi.org/10.33799/jokull2021.71.001). **Larsen et al. explicitly describe Fig. 7 as the compacted layer in soil and ice.** [Gudmundsson et al. (2021)](https://doi.org/10.33799/jokull2021.71.021) explain the measured and reconstructed support. Larsen et al. Table 1 contrasts district reports of 65–100 mm on the surface at Skaftártunga in 1918 with 5–60 mm measured in soil from 1970 onward. Those district ranges cannot be assigned to individual 2019 stations. Compaction, exposure, local accumulation, erosion, variable contemporary measurements and interpolation all complicate a modern-to-map ratio. The later papers’ approximate 20% compaction assumption does not independently calibrate individual sites.

The ratios in [sites.csv](sites.csv) therefore compare a modern mean to a mapped reference. The +8 and −16 printed differences are also retained alongside direct subtraction (+8.8 and −15.1 mm). A ratio above one does not by itself demonstrate net physical gain. No fresh-thickness correction or atmospheric comparison uses these denominators.

For an additional reading check, p. 5 prints a Spearman rank statistic as `r₂: 0.40 [53154]`. If the bracketed quantity denotes Spearman’s `S` in the convention `S = n(n²−1)(1−ρ)/6`, then `n = 81` gives `ρ = 0.3998`. The value is consistent with a rank correlation. It should not be read as 40% of variance explained. Recalculating that association would require all section-level pairs and the applied site denominators, including a resolution of the location conflict. The available 21-section subset cannot verify the 81-section result.

## Reproduce

[Source instructions and pinned hashes](../../sources/katla-1918/README.md#reproduction) · [Analysis](../../../benchmarks/iceland_katla.py) · [Regression tests](../../../tests/test_iceland_katla.py)

```sh
python -m benchmarks.iceland_katla --verify
python -m pytest -q tests/test_iceland_katla.py
```
