# Mount St. Helens eruption

**Eruption age** 18 May 1980 · **Mapped fallout** Blast-cloud, sustained column and co-ignimbrite fallout. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=321050&vtab=Eruptions)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 206 | 180 | 20 | 0 | 6 |

The 1980 survey combines local depths and some thickness equivalents inferred from loading. The revision adds 26 sites from [USGS Professional Paper 1250](https://doi.org/10.3133/pp1250), including the first section within 10 km. We screened 294 records and checked 561 map symbols for station links. A section through just one airborne component supplies a minimum for the combined fall. The six ranges bracket readings of illustrated stacks. The audit separates fallout from the material emplaced directly by the blast, flows and mudflows.

[Reported CSV](../../data/inputs/mount-st-helens-1980-reinspection-reported.csv) · [Fitting CSV](../../data/inputs/mount-st-helens-1980-reinspection-fitting.csv) · [Field audit](../../data/audits/mount-st-helens-1980/reinspection/README.md) · [Sources](../../data/sources/mount-st-helens-1980/reinspection/README.md) · [Observation atlas and site index](observations/README.md) · [Marked logs](../../data/audits/mount-st-helens-1980/reinspection/VISUAL-CHECK.md)

## Volumes and geographic prediction

**The survey revision removes a large unsupported peak at the vent. The new map still misses thick airborne beds on the dispersal axis and the distant maximum near Ritzville.** Use the integral to describe this fitted field. Recovering the initial bulk fallout volume remains an open problem.

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Measured negative log score ↓ | [Mean 95% coverage across blocks (measured beds)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.579** | 0.452–0.752 | 0.444–0.943 | 2.500 | 72.7% |

The median and quartile maps integrate over Earth. Coherent whole-deposit draws give the conditional interval. Both depend on what was preserved when each locality was measured. The interval omits uncertainties about phase assignment, location, compaction and the choice of statistical model.

**Partial sections matter.** Fitting the 20 minima as lower bounds in a [development test](../../comparisons/wrapped-angular-covariance/partial-exposure/README.md) raises the median integral by quadrature from 0.57981 to 0.69764 km³ (+20.3%). The 3–30 km band accounts for 0.1141 km³ of the 0.1178 km³ increase. On the [same 51 measured beds](../../comparisons/wrapped-angular-covariance/partial-exposure/exchange/README.md), including trace station JD21 in training reverses the log score ranking of the two treatments. We retain the [published convention](../../docs/methods/reported-minimum-fitting.md) of fitting minima at face value.

The [profile influence study](../../comparisons/wrapped-angular-covariance/field-identity/helens/README.md) isolates two sources of the change. The nearest illustrated section alone reduces the median-map integral from 3.820 to 0.654 km³ by quadrature. The 20 partial sections together give 0.585 km³ without that log. When all additions are present, the regional map still predicts only 4.83 cm at the nearest section, where the illustration shows 17.7–18.0 cm.

The last two columns give equal weight to each geographic fold, using only the 180 measurements. Pooling sites gives 129 of 180 inside the predictive intervals. The fit report also scores the 20 minima as points and the six intervals as events, giving 2.709 across event types and 70.4% coverage among all fitted points. Scoring minima separately as exceedances gives a mean negative log score of 1.725. In the distal test only **18 of 52** measurements fall in their 95% predictive intervals. At 48 of 52 sites the median bed prediction is below half the measured thickness.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv) · [Survey extent](../../comparisons/survey-extent.md)

**A different result on the outer survey.** With the farthest quarter of stations withheld, the direct map underestimated 50 of 52 measurements. The [spatial exponential comparison](../../comparisons/distal-tails/README.md) raised predictions at all 52 and reduced error at those 50. Large misses remain. The reduced survey gives a slightly larger volume under the exponential, while the complete survey gives a smaller one.

**Experimental distal correction.** With [narrow transport](../../docs/methods/angular-reach.md#mount-st-helens-18-may-1980), the wrapped model, Angular Reach and sparse flank each cover 40 of those 52 beds in nominal 95% prediction intervals, up from 18. The all-site wrapped regional median at JD11 rises from 0.46 to 1.89 cm against a 7 cm bed. In [Angular Reach](../../docs/methods/angular-reach.md#keeping-distal-changes-out-of-empty-sectors) the 1 cm contour keeps its original 9.8 km southwest radius while reaching 411 km toward Ritzville. Sharp bends and 60% coverage in withheld quadrants keep this option out of the maps and estimates below.

## Isopachs at three scales

![Median thickness isopachs of Mount St. Helens eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm contour encloses 78 of 206 sites (37.9%). The display floor prevents 90% coverage. The upper panel frames that contour. The survey extends eastward to Montana, far beyond the panel. The 4 cm innermost contour encloses the vent and one illustrated section, A1 in Fig. 359. There the regional median is 4.83 cm against an illustrated 17.7–18.0 cm. Nine existing records 10–25 km from the vent within 10° of bearing 058° have a median of 14.0 cm. The fitted regional medians at those sites have a median of just 3.01 cm. These are in-sample checks.

[Contour support](results/wrapped-angular-covariance/support.json.gz) · [Physical comparisons and Ritzville transect](../../data/audits/mount-st-helens-1980/reinspection/VOLUME-CHECK.md)

**Geological review. Defer interpreting the affected feature.** The 4 cm loop barely extends 3 km east and encloses one illustrated interval, leaving the 20 cm CAREY1 bed and 14–18 cm transect outside. The 1–2 cm arcs exit northeast, but the tiny 4 cm loop misses both eastern transects with 4.3–7.7 cm beds 34–50 km east. The 1 cm line ends 158 km east before the off-panel Ritzville maximum, and all 30 measurements of at least 4 cm lie outside the tiny 4 cm loop. Test the eastern transects and the off-panel 7 cm JD11 bed separately, keeping partial sections distinct from measurements.

### Direction and field support

The largest gap between station bearings spans 181.9° clockwise from 133.1°. It accounts for **0.015 km³ (2.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 172 km | 66.0° | 37/89 | 2/15 | 2 | 0 |
| 2 | 82.7 km | 61.5° | 13/52 | 5/7 | 2 | 0 |
| 4 | 3.23 km | 79.5° | 30/30 | — | 0 | 1 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mount St. Helens eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.579 |
| Multi-segment exponential | 0.562 |
| Power law | 5.04 |
| Weibull | 0.535 |

The survey-majority screen retains 22 contour ranks. The power law assigns 4.60 km³ beyond the outer fitted rank. Its tail diverges on an infinite plane and depends strongly on the finite Earth cutoff. All three extrapolations share the fitted thickness field. Their agreement or disagreement cannot independently verify the vent peak or the distal deposit.

[Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

## Sensitivity to field decisions

Of the change from 3.804 to 0.579 km³ between published grids, **75% comes from the first 3 km**. The earlier fit had no site inside 10 km and reached 333 m at the vent. It predicted about 39 m at A1. The revised fit underestimates the same section. The old and revised posterior intervals describe different conditioned models.

The matched refits below use one engine and direct numerical integration of the median field. This accounts for the small differences from the gridded totals. Thickness at CAREY1, measured at 20 cm, is particularly sensitive to fitting partial beds at their minima.

| Survey choice | Sites | Median integral (km³) | Median at A1 (cm) | Median at CAREY1 (cm) |
|---|---:|---:|---:|---:|
| Revised survey | 206 | 0.580 | 4.83 | 2.60 |
| Earlier edition | 180 | 3.820 | 3,926 | 38.37 |
| Earlier edition plus six illustrated ranges | 186 | 0.654 | 38.07 | 19.79 |
| Omit the Montana traverse | 173 | 0.495 | 5.49 | 4.14 |
| Omit the June ASW transect | 181 | 0.546 | 12.03 | 3.17 |
| Omit Morton and Mossyrock | 204 | 0.573 | 4.38 | 2.42 |

[All eleven matched refits](../../data/audits/mount-st-helens-1980/reinspection/SENSITIVITY.md) · [Wood traverse linkage test](../../data/audits/mount-st-helens-1980/reinspection/wood/README.md) · [Montana loadings](../../data/audits/mount-st-helens-1980/reinspection/loading/README.md) · [Survey dates](../../data/audits/mount-st-helens-1980/reinspection/TIMING.md) · [Previous 180-site edition and packet](https://github.com/siyulai21/tephra-fallout-isopachs/tree/dc63116f248062a16c2d2e50f12a6cb13efd79ff/eruptions/mount-st-helens-1980)
