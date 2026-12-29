# Cross-eruption results

[Primary volumes](principal-volumes.csv) use the [whole-section SPS fit](../docs/methods/section-evidence.md). Read `principal_volume_km3` with the `section_*` fields. The `joint_km3` alternative can be a named subtotal. Check its [components](joint-volumes.csv) and [held-out errors](joint-scores.csv). The original accepted survey has its own `survey_volume_km3`, `mapped_fallout`, grid, tail, quartiles, coverage and site count. Those diagnostics apply only to the source survey.

[Contour naturalness across 38 eruptions](../docs/methods/contour-naturalness.md) compares shifts in direction, recurring indentations, detached highs and thin pockets. See the [settling correction](../src/empirical_isopach/models/README.md#controlling-unsupported-plume-growth) and [regional overlap experiment](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) for the effects on held-out predictions.

[Single-field Steered Phase Shapes](../docs/methods/steered-single-field.md) supplies the [primary estimates](principal-volumes.csv). Each row contains the named fallout, the anchored segmented exponential estimate and four alternatives, measured prediction scores and coverage, extrapolation, [bend counts](../docs/ADDING_METHOD.md#quantifying-contour-shape) and field review. [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) · [Eruption catalogue](../eruptions/README.md)

[Joint SPS](../docs/methods/joint-sps.md) gives [component, subtotal and summed volumes](joint-volumes.csv) with [paired prediction errors and coverage](joint-scores.csv). Only rows marked `additive=True` enter a sum. For an inferred excess, compare `complete_sections_for_reach` with `positive_locations`. The former counts logs used to constrain the footprint and the latter counts distinct locations that seeded it. See [how the fit uses complete sections](../docs/methods/joint-sps.md#how-complete-sections-constrain-the-footprint) for `reach_decision`. A fitted excess has no unique stratigraphic interpretation.

The primary catalogue has 84 cases and 8,021 observations. [Compare the maps and prediction scores](../docs/methods/steered-single-field.md#prediction-and-geological-review). The field audits below retain the sensitivity tests for their original models.

The latest field review adds 12 observations. Six [Tokachi sections](../data/audits/toya/tokachi.md) constrain Tōya and Shikotsu. Three [Oregon profiles](../data/audits/Mazama/OREGON-SOILS.md) supply conditional Mazama ceilings. [Nomuka-iki](../data/audits/hunga-2022/PHASES.md) preserves a late ash remnant. The [Brazo Rincón core](../data/audits/cordon-caulle-2011/RINCON.md) records two separate eruptions. The 1 cm Cordón Caulle bed lies well below the local median. At [Calbuco](../data/audits/calbuco-2015/TEPU.md), preserving the measured beds allows two interpretations of the pulse boundary without changing site totals.

An earlier survey added 12 sites and removed one disputed record. The [Kamikita transect](../data/audits/toya/aomori-terraces.md) includes four Rokkasho profiles with scaled contact ranges. [Skyring](../data/audits/monte-burney-mb2/README.md) records two distinct eruptions in one core. [Seven further Toba recoveries](../data/audits/YTT/drill-holes.md) enter the phase register without increasing regional sample size.

The previous 13-site net increase included three [Sea of Okhotsk cores](../data/audits/kurile-lake-ko/README.md#sea-of-okhotsk-transect) and six [Cordón Caulle sites](../data/audits/cordon-caulle-2011/README.md#six-additional-sections-beyond-the-pistolesi-survey). Removing the three Argentine meadow sections in an exploratory refit reduces the latter volume from 2.53 to 1.72 km³. The [Paisley shelter](../data/audits/Mazama/PHASES.md#paisley-cave-2) that had been assigned to Connley is excluded from Mazama.

An earlier survey added 45 [Calbuco sections](../data/audits/calbuco-2015/TEPU.md), five [Lake Biwa AT beds](../data/audits/aira-osumi/PHASES.md#five-aira-tn-beds-in-the-2007-lake-biwa-cores), five [Taupō beds](../data/audits/taupo-232/PHASES.md#offshore-sensitivity) and three [Mount St. Helens minima](../data/audits/mount-st-helens-1980/preserved-beds.md#preserved-18-may-ash-south-of-ritzville). The Taupō estimate is sensitive to marine accumulation. Its median volume rises from 8.42 to 44.00 km³ and just 3/11 measured outer beds fall inside the 95% prediction intervals.

[Nine Ulleung Basin cores](../data/audits/aira-osumi/PHASES.md#ulleung-basin-piston-cores) extended Aira from the 197 sites in the historical comparison below to 206 before the Biwa additions. The median map volume changed from 279.950 to 277.346 km³. The measured distal loss fell from 5.372 to 4.261 on a changed test set, while geographic loss rose from 2.384 to 2.550.

## Primary survey revisions

The 18 surveys in [#358](https://github.com/siyulai21/tephra-fallout-isopachs/issues/358) and [Calbuco](../data/audits/calbuco-2015/TEPU.md) now supply the primary maps. Each pair goes from the [previous primary catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/blob/40203191a713f92ce585822ab29791720e17dcb7/comparisons/principal-volumes.csv) to the revised one. Both use Angular Reach with gap and flank thinning. Survey scope and test samples changed. Aira now includes later airborne ash and Taupō spans Y1–Y5. Their increases in bulk volume reflect the broader targets.

Loss is the mean negative log predictive density for withheld measured beds, with equal weight for populated folds. Lower values indicate better predictions on that sample. Each case links to coverage, bounds, minimum scores and geological cautions. The revised surveys at Aniakchak, Askja and El Chichón each have only one measured bed. Hudson’s previous fit has no quadrant score.

| Eruption | Sites | Median map (km³) | Geographic loss | Quadrant loss | Distal loss |
|---|---:|---:|---:|---:|---:|
| [Aira](../eruptions/aira-osumi/README.md) | 178 → 197 | 30.919 → 279.95 | 1.173 → 2.384 | 1.216 → 2.011 | 1.210 → 5.372 |
| [Aniakchak](../eruptions/aniakchak-1931-t1/README.md) | 37 → 58 | 0.048704 → 0.29734 | 1.917 → 1.741 | 2.660 → 1.514 | 1.750 → 1.811 |
| [Askja](../eruptions/askja-1875/README.md) | 136 → 208 | 0.36536 → 0.37034 | 1.440 → 1.414 | 2.711 → 1.834 | 0.974 → 1.417 |
| [Aso-4](../eruptions/aso-4/README.md) | 116 → 118 | 570.43 → 570.08 | 1.405 → 1.365 | 1.852 → 1.853 | 2.466 → 2.369 |
| [Millennium Eruption](../eruptions/b-tm/README.md) | 150 → 152 | 38.774 → 41.601 | 1.304 → 1.308 | 1.587 → 1.463 | 1.035 → 1.097 |
| [Calbuco](../eruptions/calbuco-2015/README.md) | 205 → 211 | 0.4199 → 0.39429 | 1.513 → 1.548 | 2.014 → 2.067 | 1.968 → 1.945 |
| [Cordón Caulle](../eruptions/cordon-caulle-2011/README.md) | 76 → 86 | 0.52417 → 1.7848 | 1.562 → 1.262 | 4.872 → 2.394 | 3.168 → 2.460 |
| [El Chichón](../eruptions/el-chichon-1982/README.md) | 63 → 118 | 0.28145 → 0.36249 | 1.130 → 1.782 | 2.034 → 1.983 | 1.134 → 2.628 |
| [Fuji](../eruptions/fuji-1707/README.md) | 69 → 140 | 0.24345 → 0.38185 | 1.131 → 2.026 | 2.117 → 1.927 | 1.256 → 2.012 |
| [Hudson](../eruptions/hudson-1991/README.md) | 123 → 127 | 3.5037 → 5.3109 | 0.864 → 0.721 | — → 3.295 | 0.725 → 0.808 |
| [Hunga](../eruptions/hunga-2022/README.md) | 59 → 62 | 2.1082 → 2.2594 | 0.530 → 0.601 | 2.026 → 1.887 | -0.060 → 0.330 |
| [Mazama](../eruptions/mazama/README.md) | 304 → 312 | 101.87 → 99.58 | 1.936 → 1.974 | 2.334 → 2.358 | 1.574 → 1.582 |
| [Novarupta](../eruptions/novarupta-1912/README.md) | 72 → 78 | 18.481 → 18.301 | 1.557 → 1.462 | 1.954 → 2.134 | 1.597 → 1.599 |
| [Pinatubo](../eruptions/pinatubo-1991-layer-c/README.md) | 235 → 335 | 5.4865 → 6.1278 | 0.664 → 1.528 | 0.653 → 1.605 | 2.682 → 3.890 |
| [Sakurajima Bunmei](../eruptions/sakurajima-bunmei/README.md) | 113 → 114 | 0.54965 → 0.54961 | 1.534 → 1.536 | 1.928 → 1.933 | 1.144 → 1.144 |
| [Sakurajima Satsuma](../eruptions/sakurajima-satsuma/README.md) | 57 → 77 | 7.9303 → 7.9087 | 1.064 → 1.063 | 1.193 → 1.040 | 1.250 → 1.119 |
| [Shikotsu](../eruptions/shikotsu-1/README.md) | 292 → 292 | 154.53 → 154.71 | 1.288 → 1.292 | 1.711 → 1.714 | 1.624 → 1.631 |
| [Tajogaite](../eruptions/tajogaite-2021/README.md) | 282 → 285 | 0.068712 → 0.068965 | 1.094 → 1.089 | 1.215 → 1.221 | 1.444 → 1.431 |
| [Taupō](../eruptions/taupo-232/README.md) | 147 → 257 | 0.089598 → 8.4158 | 1.259 → 2.085 | 1.890 → 2.178 | 1.308 → 4.770 |

## Other field surveys

[Mentolat MEN1](../eruptions/mentolat-men1/README.md) adds 17 records in Chile and Argentina. The [field audit](../data/audits/mentolat-men1/README.md) compares the older Coyhaique lake assignments with revised ages and tests how uncertain correlations affect volume and reach.

[Hudson Ho](../eruptions/hudson-ho/README.md) adds nine late-glacial lake sections. The [field audit](../data/audits/hudson-ho/README.md) tests repeated cores, conflicting contact depths and the effect of the single distant correlation at Lago Shaman.

[Monte Burney MB2](../eruptions/monte-burney-mb2/README.md) adds 23 measurements, two ranges and two minima. The [field audit](../data/audits/monte-burney-mb2/README.md) examines the influence of lake and marine records, contested positions and incomplete documentation. The 2 cm line contracts from 320 to 154 km due south while the southeastern tip remains close to 466 km.

[Reclús R1](../eruptions/reclus-r1/README.md) adds 25 measurements, four intervals and one minimum in southern Patagonia. The [section ledger](../data/audits/reclus-r1/ledger.csv) separates preservation evidence from phase attribution. All sites occupy one quadrant. Flank thinning reduces the median integral from 16.59 to 12.31 km³, with about 85% still outside the site hull.

[Salak](../eruptions/salak-orange-tuff/README.md) adds 69 thickness readings, 29 minima and four ceilings from the Orange Tuff. The [field audit](../data/audits/salak-orange-tuff/README.md) checks how uncertain sites and the vent choice affect the volume.

[Firiplaka](../eruptions/milos-firiplaka/README.md) adds 13 measured beds and one core-catcher minimum. Flank thinning reduces the median integral from 2.67 to 2.10 km³. Ash in a candidate Trident core is only 3 mm thick. The [sensitivity analysis](../data/audits/milos-firiplaka/README.md) tests how the contours change when that correlation is omitted.

[Sunset Crater](../eruptions/sunset-crater-1085/README.md) adds eight measured profiles and 89 minima. The median map integrates to 0.699 km³. Only one of the nine sites with at least 128 cm lies inside the 128 cm contour. [The field audit](../data/audits/sunset-crater-1085/README.md#sensitivity-and-holdouts) covers preservation, survey reach and the effect of two conflicting table positions.

[Santa María](../eruptions/santa-maria-1902/README.md) adds 35 depths, 32 minima, two ranges and four ceilings. The median map integrates to 6.778 km³, including [6.272 km³ within the 1 mm contour](../data/audits/santa-maria-1902/README.md#comparison-with-historical-estimates). [Omitting the Mexican observatory returns](../data/audits/santa-maria-1902/README.md#sensitivity-and-holdouts) reduced the earlier diagnostic estimate by 64%.

[Kelud](../eruptions/kelud-2014/README.md) adds 119 measurements, four minima, 11 ranges and 14 upper limits. Its [nine westernmost sites](../data/audits/kelud-2014/README.md#sensitivity-and-holdouts) strongly constrain the thin distal deposit.

[Sii Aks](../eruptions/sii-aks-1700/README.md) has 89 measured depths, 25 minima and four ranges. Omitting the two outermost northeast pits raises its [diagnostic volume](../data/audits/sii-aks-1700/README.md#sensitivity-to-the-field-evidence) more than fourfold.

[Cerro Negro](../eruptions/cerro-negro-1995/README.md) has only partial sections. Its withheld scores measure how well predictions meet those minima. [Sensitivity to the June observation](../data/audits/cerro-negro-1995/README.md#sensitivity-to-the-field-evidence) matters for the northern extrapolation.

At [Kīlauea](../eruptions/kilauea-1924/README.md) the median integral stays at 0.01696 km³. The map misses all seven minima and [91% of the volume lies outside the station hull](../data/audits/kilauea-1924/README.md#volume-and-withheld-predictions).

At [Al Madinah](../eruptions/al-madinah-1256/README.md) the median integral stays at 0.007554 km³. Omitting the [14 thinnest sites](../data/audits/al-madinah-1256/README.md#sensitivity-to-field-decisions) raises the diagnostic estimate by 81%.

At [Corbetti](../eruptions/corbetti-wkyp/README.md), the median integral decreases from 4.583 to 4.579 km³. The [field checks](../data/audits/corbetti-wkyp/README.md#volume-and-withheld-predictions) show how the distal beds affect that estimate.

[Oldoinyo Lengai](../eruptions/oldoinyo-lengai-2007/README.md) adds 146 sites with 66.2% quadrant coverage and 80.6% of the median volume beyond the farthest station. [Mount Spurr 1992](../eruptions/spurr-1992/README.md) adds 61 minima to the 38 historical surveys. Its geographic and distal exceedance losses are 1.745 and 2.206, compared with 1.661 and 2.204 for transport trend. The [comparison on the same splits](../data/audits/spurr-1992/README.md#volume-and-held-out-minima) is separate from the historical 320 tests. Spurr has no measured annual totals for coverage.

[Geological review at all three scales](../eruptions/README.md) pairs each plate with geographic predictions. [Vesuvius 1631](../eruptions/vesuvius-1631/README.md#primary-reconstruction) shows why a high coverage score can coexist with a poorly supported dispersal direction.

[Angular Reach + smooth narrow](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/smooth-narrow.csv) was the second choice in the earlier comparison. Against this comparator, the [earlier transport trend](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/transport-trend.csv) improves measured distal loss from 1.707 to 1.583 and nominal 95% coverage from 83.9% to 88.1%. Mean quadrant loss worsens from 1.877 to 1.882. Neither fit shows inward turns ≥45° on the standard comparison levels at the 2% scale. Four such bends remain across three sub-centimetre levels. These 38 surveys informed development.

### Effect on bulk volume

Compare the [results at the transition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/comparisons/principal-volumes.csv) with the [previous wrapped estimates](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55adcc1ec0fcb57a1445500af38f1a65ea4ac657/comparisons/principal-volumes.csv) on the 4,698 observations shared by both editions. In 14 of 38 cases the median map integral changes by more than 10%. The largest relative shifts are [Tajogaite](../eruptions/tajogaite-2021/README.md) from 0.141 to 0.0687 km³, [Vesuvius 1631](../eruptions/vesuvius-1631/README.md) from 1.111 to 0.680 km³ and [Mount St. Helens](../eruptions/mount-st-helens-1980/README.md) from 0.579 to 0.794 km³. A coastal sampling limit at Tajogaite, a wide angular gap at Vesuvius and the thin distal lobe at St. Helens make the volumes sensitive to the inferred footprint. All integrals include fallout beyond the displayed contours.

## Earlier experiments and wrapped archive

The statistics and controls below describe the earlier wrapped field. See the [archive guide](../docs/methods/model-retirement.md#reproduce-or-retrieve-an-older-result) for the original tables and verification procedure.

[Log-radius Gaussian process](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) reduces average measured loss in all three designs on [320 matched holdouts](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/log-radius-gp.csv). It recovers a secondary lobe at Mount St. Helens but puts about 80% of the Vesuvius median volume into the unsampled sector and creates an offshore patch at Tajogaite. Keep it experimental.

[Localized transport](../docs/methods/angular-reach.md#localized-transport-for-the-wrapped-family) improves Angular Reach on the same 320 holdouts. Measured distal loss drops from 1.783 for published wrapped to 1.594. [Revised narrow transport for Angular Reach](../docs/methods/angular-reach.md#results-across-38-surveys) retains 40/52 distal St. Helens beds at nominal 95% coverage. The number of levels with inward turns ≥45° falls from 92 to zero across 233 levels, but mean distal loss rises from 1.547 to 1.707 against early narrow. Keep localized transport and early narrow experimental.

[Original Angular Reach](../docs/methods/angular-reach.md#original-angular-reach) tested shorter regional distance scales across large gaps on [320 paired holdouts](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/angular-reach.csv). Keep it experimental. Geographic measured loss rises from 1.357 to 1.362 and quadrant loss from 1.827 to 1.877. The southern Vesuvius 4 cm radius shortens by 14 km but the 16 cm contour loses its last station.

The [sparse flank experiment](#sparse-flank-experiment) tests how far gaps between stations can explain fast thinning. [Wrapped versus advective settling](#wrapped-versus-advective-settling) compares two families on identical holdouts and checks their contour geometry for every eruption.

## Catalogue results

The wrapped archive covers **38 eruptions and 4,698 accepted observations**. The geographic tests include 3,275 records scored as measurements and 821 reported minima. For the measurement group, the mean negative log score is 1.357 and nominal 95% intervals cover 91.7%. Each populated fold and then each eruption receives equal weight. Minima are scored separately as exceedances. 37 of 38 fits pass their map-integration, volume-draw and geographic-fold checks. [Volume and validation table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55adcc1ec0fcb57a1445500af38f1a65ea4ac657/comparisons/principal-volumes.csv)

**[Enco’s conditional interval](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/eruptions/mocho-enco/README.md#volumes-and-geographic-prediction) is unstable.** Its upper endpoint changed by 26.2% on the last refinement. The largest difference between the two integration rules for individual draws was 1.84%. The separate integrals of the pointwise median and quartile maps passed. When comparing cases, use the mapped component named on each page. Several reconstructions cover only a single fall bed.

**[St Vincent’s power law](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/eruptions/soufriere-st-vincent-2021/README.md#thicknessarea-extrapolations) diverges on an infinite plane.** The Earth-limited value of 27.1 km³ is unsuitable as an estimate. The median map integrates to 0.0301 km³ and the outer contour depends strongly on partial sections.

[Geographic coverage](coverage.md) distinguishes 95% intervals evaluated on records scored as measurements from those evaluated at every fitted point. Equal block and equal row weights put the measured result on opposite sides of 95% in three of the 38 surveys.

[Survey extent](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55adcc1ec0fcb57a1445500af38f1a65ea4ac657/comparisons/README.md#catalogue-results) partitions each median-map volume by the convex hull and the distance to the farthest observation. The [thin fallout comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55adcc1ec0fcb57a1445500af38f1a65ea4ac657/comparisons/README.md#catalogue-results) splits the material in beds below 1 cm across the same regions. An [exponential continuation](novarupta-1912/EXPONENTIAL.md) gives less thin fallout in 33 of 34 comparable targets. The hull can span large gaps. Geographic holdouts test prediction away from the training sites.

A [test at distant stations](distal-tails/README.md) keeps the map’s spatial ordering and changes its outer thinning curve. On the 33 surveys with both forecasts, direct map predictions were closer to measured beds in 22, the exponential in three and the difference was small in eight. The stations alone cannot establish the better volume estimate.

The [La Palma study](../eruptions/tajogaite-2021/README.md) illustrates why local bed predictions and whole-Earth volume need separate evaluation. Geographic intervals cover 260 of 262 measurements. The primary median still falls below all 14 readings within 1 km and assigns 86.5% of the integrated volume to the region beyond the farthest fitted site. At [Calbuco](../eruptions/calbuco-2015/README.md) three points remain for training when the main lobe is withheld.

## Reading published contour areas

At [Veiðivötn](../data/audits/veidivotn-1477/RESULTS.md) the reconstructed area at 1 cm exceeds the published area by a third. At 10 cm it falls to less than a third of the published area. Integrating just the thickness increments between 2 and 1,000 cm gives 2.36 km³, below the 3.88 km³ minimum implied by the published contours. This comparison needs no extrapolation beyond these contour levels.

The [January 2020 Taal comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d317c468ea8a4a73135f3886cc95ff0c9b1e2857/comparisons/taal-2020/README.md) checks a published map against its fitted curve. The outer contour encloses about 8,600 km², close to the sum of seven entries. The plot uses the last entry alone, about 3,865 km². See how that choice and the thickness assumed inside the first contour affect three volume estimates. Taal remains outside the fitted catalogue.

## Where predictions fail

These investigations keep the [29-eruption edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) fixed so changes to the catalogue do not change the comparisons.

- **A missing layer matters differently at each end of a sequence.** At [37 complete Pollena sections](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-pollena-components/README.md), the median sum is 1.15 times the main bed but 7.5 times the late ash. Hiding one or the other changes which rule best predicts the sum. Loss of material at genuinely incomplete sections may follow another process.
- **A derivative at the vent can mislead.** In all 29 [historical regional fields](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-vent/README.md), the limiting probability of some increase among 16 rays exceeds 55.8%. At Askja the same event at 100 m has probability below 5 × 10⁻²³. Only one survey has an observation within 1 km. [Adjacent bearings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-vent-pairs/README.md) resolve 28 of 32 formerly ambiguous comparisons at probability one half. Four remain open.
- **The visible layer and the scoring population both matter.** A [complementary layer model](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-pollena-fractions/README.md) improved total-thickness forecasts over a threshold rule in all 12 main-layer comparisons at Pollena. For late ash with minima in training, giving eight nearby profiles one group weight reversed all six comparisons.
- **Survey geometry limits precision.** Across those 29 surveys, the median of the within-survey lower limits on the [95% interval factor](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-precision/README.md) under each stored model is 3.18 at recorded sites and 14.65 at the vent. A large ratio can arise even when both endpoints describe negligible thickness.
- **Individual probabilities can conceal dependence.** At three historical surveys the [direct two-site check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-joint/README.md) bounds changes in 210 joint exceedance probabilities below 0.15070 percentage points. This compares a stored field with the full posterior under the same model.
- **The ranking depends on what is left out and how it is scored.** In the original 29 surveys the wrapped bed forecasts beat geometric inverse-distance weighting on 24 geographic tests. The geometric control has smaller average error when quadrants are held out. The arithmetic ranking on those quadrants [reverses when beds receive equal weight](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/balance/README.md). [Paired predictions and local controls](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/README.md) include separate results for revised Mount St. Helens, Calbuco and La Palma.
- **Distal beds were often thicker than predicted.** At 267 measurements beyond every training radius, nominal 95% intervals covered 77.9%. Inside the training hull they covered 93.8%. Three eruptions account for 40 of the 55 distant observations above their upper limit. [Distances, coverage and influence checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/extrapolation/README.md)
- **The test design affects what a score means.** The [same 696 outer beds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/field/README.md) can have nearer neighbours after an entire outer band is withheld than after geographic blocks are withheld. Reweighting [shared survey locations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/overlap/README.md) changes the sign of some average log-score differences.
- **Stable numerical estimates can be physically implausible.** The [volume-tail audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-tail/README.md) finds impossible deposits in Enco simulations. A [continuous-area calculation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/continuous-volume/README.md) also finds an Earth-volume exceedance probability of at least 0.241% at Enco and 1.39 per million at Pollena. The problem persists in both cases before model components are discarded.
- **Transport can dominate the far tail.** At Enco the [continuous interpolation bounds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-interpolation/README.md) separate all three treatments at one million km³. [Adding volume over disjoint sectors](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-sector-sums/README.md) also separates them at 10,000 km³. At 100 km³ the original model has at least 1.1197 times the probability under tapered advection. How either alternative compares with 2.5% at 100 km³ remains open.
- **The historical Enco 95th percentiles straddle 100 km³.** The [original model](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-convex-volume/README.md) puts over 5% of its probability above this threshold and the planar-normalized model under 4.24%. Even the [closest pairing of predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-convex-volume/COUPLINGS.md) leaves at least 0.86519% differing by a factor over 100 in that direction.
- **The original Enco model’s 97.5th percentile lies between 100 and 10,000 km³.** [Two numerical bounds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-projection/README.md) settle the upper comparison. Returning [any three individual bounds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-projection/ROBUSTNESS.md) to their previous values retains the decision. The probability of impossibly large volumes remains material.
- **The first screen can miss correlated evidence.** In [eight checks on four surveys](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/screen/README.md), the joint probability discarded stayed below ten parts per million. In one synthetic test with 32 limits at a single site, the same rule discarded 61%. The usual diagnostic measures the product of marginal probabilities.
- **Giving volume its own prior reduces the probability of impossible extremes at Enco.** In an [independent-volume experiment](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/volume-prior/README.md), six variants put at most 0.132% above Earth volume at Enco, below the original 0.241% floor. The upper percentiles varied too much across streams in 25 of 27 pilot comparisons and seven [replications](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/volume-prior/replication/README.md). With the original shape and independent reference volume, the estimate at 100 km³ is still unresolved.
- **A detection limit does not erase the value of distant stations.** In [three paired synthetic surveys](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/README.md) adding two outer rings reduced the probability of missing a broad lobe by 34.89–41.33 percentage points with the independent reference volume prior. That result assumes every reading below 2 mm was reported as an upper limit.
- **Changes in means can greatly exceed changes in probability.** At Huilo [planar normalization](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-overlap/README.md) divides the mean volume by over 1,421 while changing the probability of any common event by less than 0.975 percentage points. [Attainable changes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-residual/README.md) show why probability limits alone can leave the upper tail open. [Conditional means](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-moment-transfer/README.md) narrow Enco’s original probability of exceeding 10,000 km³ to 1.991%–3.595%, still spanning 2.5%.
- **Selection alone changes Huilo’s expected volume.** With the same observation law, [the mean under all component labels](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-huilo/README.md) exceeds 26,121 km³. Restricting to labels occupied by the archived draws gives less than 19.96 km³. The [full model’s 99th percentile](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-convex-events/README.md) is at most 100 km³. Fields above one million km³ contribute more than 99% of the mean at Huilo. At Satsuma the selection comparison remains open. These calculations diagnose the model’s behaviour.
- **Low probability can have a large effect on the expectation.** At [Pirehueico](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-tilt/pirehueico.md), the two selection steps discard about 0.00685% of the posterior probability. Those components alone contribute at least 175,900 km³ to the model's expected volume, an extreme extrapolation in directions far from the surveyed sites.
- **Extreme volumes are possible before fitting.** In the historical 29 survey geometries the [original transport prior](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-radial-prior/README.md) assigns at least 1/192 probability to a volume larger than Earth. Reducing the variation around that transport trend in the tested ways leaves the bound intact.
- **Expected volumes and upper percentiles tell different stories.** For the full conditional distributions at [Enco and Pirehueico](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-tilt/README.md) and [Pollena](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-pollena/README.md), the original model has the largest expected volume, followed by planar normalization and then tapered advection. Rare enormous predictions can dominate these means. [Tighter probability bounds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-rearrangement/README.md) still leave open whether either revision puts Enco’s 97.5th percentile below 100 km³.
- **The high end of the volume range is sensitive to simulation.** In the [31-survey replay](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/monte-carlo/README.md#replay-of-the-31-survey-catalogue), all saved samples reproduced their reported quantiles. Fresh draws from the stored posteriors changed two endpoint orderings within overlapping numerical ranges. Keep the [29-survey historical comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/monte-carlo/README.md) separate.
- **Small contour differences need a resolution check.** On analytic footprints, [equal rotations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/resolution/README.md) give unequal computed overlap on sparse grids. The follow-up compares alternative grids with predeclared criteria on separate shapes.

## How to read the scores

The original packet columns `geographic_negative_log_score` and `geographic_point_coverage95` retain the fitting convention, including minima as points. The `geographic_measured_*` columns use records classified as point measurements, including some thicknesses derived from mass loading. The `geographic_minimum_*` columns evaluate reported minima as one-sided evidence. Scores for point densities and probabilities of bounds are on different scales. An empty score means that the survey contains no records in that group. [Validation by field evidence](field-validation.csv) · [Scoring rules](../docs/methods/reported-minimum-fitting.md#holdout-reporting-by-field-evidence)

The isopach atlas gives the count of records inside the outer contour and identifies cases where the 1 cm floor encloses fewer than 90%. Thickness–area extrapolations can assign substantial volume beyond the observed range. In the published synthetic tests, the conditional intervals contain 9 of 14 known volumes. [Map conventions](../docs/OUTPUTS.md) · [Volume calculation](../docs/methods/wrapped-volume.md) · [Known-volume tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/known-volume.csv)

### Does one eruption change the comparison?

**Omitting Pinatubo now reverses only the upper-limit result.** Compare both forecasts on the same 1,188 outer observations. Positive differences in mean negative log score favour geographic blocks.

| Field evidence | Targets | Eruptions | Distal minus geographic (nats) | Without Pinatubo |
| --- | ---: | ---: | ---: | ---: |
| Measured bed | 886 | 38 | +0.14051 | +0.09794 |
| Reported minimum | 76 | 17 | +0.13961 | +0.03495 |
| Upper limit | 109 | 16 | −0.01242 | +0.05541 |
| Interval | 117 | 23 | +0.33767 | +0.08177 |

The [Tambora replacement](../eruptions/tambora/README.md) supplies 12 measured outer beds. Their mean difference is +2.58620 nats, about a quarter of the summed gap across the catalogue. Giving each eruption equal weight gives +0.20020 nats. Weighting each of the 97 nonempty combinations of eruption and both folds equally gives +0.15903.

Omitting Aira also reverses the upper-limit result. No other single omission reverses a sign. The four Tambora minima average +1.54558. Before replacement, the minimum difference without Pinatubo was [−0.05263](https://github.com/siyulai21/tephra-fallout-isopachs/blob/94afb26e94bf48daa4464db318cc2af074f64b4a/comparisons/README.md#does-one-eruption-change-the-comparison). These tests score the probability of exceeding a reported subtotal. They do not measure the amount of missing fallout.

Holding out an angular quadrant scores **0.42867 nats worse** than geographic blocks on 3,153 shared measured beds. That sign survives every single-eruption omission. On the 500 targets where the quadrant fit retained more training records, its score is 0.13340 nats better. These designs change which sites can inform predictions. They cannot isolate a distance effect or establish volume accuracy.

[Reproduce the comparison and test the effect of uncertain depths](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive)

## Proximal direction

The [matched comparison on 17 eruptions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/local-direction/README.md) shows where a dense inner survey resolves a local direction. It includes the 12–14 cm Pinatubo contours, the Minoan inner sector tests, the 23 new An-ei localities and the checks on the distal volume tail.

## Field evidence and sensitivity

[Aniakchak’s opening fall](../data/audits/aniakchak-1931/reconstruction/README.md) shows how a few near-source measurements affect distant extrapolation. Removing six incomplete sections raises the median-map integral by 94%. About 70% of the increase lies beyond the farthest original station. The [ash assignments](../data/audits/aniakchak-1931/ash/FIELD.md) also affect the main bearing.

[When do separate phases constrain the whole deposit?](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/README.md) A synthetic comparison with known thinning shapes shows how a second phase reading can fix total volume, and how a wrong label can still fit every reading. The [field proposal](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/FIELD.md) distinguishes this example from predictions for real eruptions.

| Eruption | What the study tests |
|---|---|
| Novarupta | [Layer and marine tests](../data/audits/novarupta-1912/RESULTS.md) show a near-vent prediction failure. The [published layers](novarupta-1912/README.md) allow at most about 10.5% of the volume in beds below 1 cm on a common basis. The map gives 32.3%, with a discrepancy even inside the farthest site radius. |
| Aira and Shikotsu | How alternative field readings, distal cores and geographic coverage affect their respective fits. [Aira field decisions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/eruptions/aira-osumi/README.md#sensitivity-to-field-decisions) · [Shikotsu field decisions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/eruptions/shikotsu-1/README.md#sensitivity-to-field-decisions) |
| Aso-4 | Moving Hole 795A to its archived position and withholding the Shatsky or northern Okinawa Trough bed. [Core positions and omission tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/aso-occurrences/README.md) |
| Tōya and Aso-4 | How a continuous bed, a patch-bearing sample, a peat-hosted ceiling and two independent beds change local thickness and contour reach. [Five core records and matched refits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/core-reinspection/README.md) |
| Fuji Hōei 1707 | [Matched predictions](../data/audits/fuji-hoei-revision/opening-study/README.md) separate the source revision from moving the vent. In the [93-site version](../data/audits/fuji-hoei-revision/opening-profiles/README.md), 58% of the median-map volume lies closer than the nearest opening-bed station. |
| Campanian Ignimbrite | How Mediterranean core correlations, eastern field evidence and weaker site bounds affect the 220-observation fit. [Occurrence review](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-occurrences/README.md) |
| Minoan | The influence of the near-vent survey, disputed marine readings and site-specific bounds. [Field-interpretation study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/minoan-occurrences/README.md) |

### Earlier Campanian editions

The 201-observation Black Sea study tests the BSC_721 bed and the ceiling at 24-GC3. The 200-observation northern-flank study varies six archive bounds. An earlier Adriatic study tests a central core, and the transport study compares two continuations across thirteen surveys. Each study retains its matched inputs and predictions. [Black Sea](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-black-sea/README.md) · [Northern bounds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-northern-bounds/README.md) · [Adriatic constraint](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Transport comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-flank/README.md)

Earlier catalogue editions remain available at their publication revisions. [Thirteen-eruption release](https://github.com/siyulai21/tephra-fallout-isopachs/blob/cab7c540/comparisons/README.md) · [Source-separated catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebe33d34d535d3bd768241a335cc8c00321a2c85/eruptions) · [Wrapped development revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7708ecae30f743a011a2cf5d2050f4c16df753eb)

## Wrapped versus advective settling

This archival comparison used the original plume. For the current experimental estimator see [controlling unsupported plume growth](../src/empirical_isopach/models/README.md#controlling-unsupported-plume-growth).

**Keep wrapped as the default. Reject the single plume for reconstruction.** In this [frozen development comparison](../src/empirical_isopach/models/README.md#frozen-comparison-for-directive-268), the plume lost on measured geographic prediction in 34 of 37 eruptions. It also failed geological review. Neither model resolves the unsupported southern extension at Vesuvius. No published inputs, contours or volumes change.

[All paired folds](model-holdouts.csv) · [Reproduce scores and maps](../src/empirical_isopach/models/README.md#run-a-comparison) · [Input editions](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a3471f13/data)

Both models were trained afresh on the same buffered complements of 4,583 records. All 312 pairs matched the archived split IDs. The 10,202 test predictions per model reuse observations across designs. Average within each fold, then over eligible folds within each eruption, then equally across eruptions. The first four scores are negative log predictive densities in natural-log cm or negative log event probabilities, lower is better. Coverage refers only to measurements. Fit minima at threshold and score withheld minima as exceedances.

| Holdout | Model | Measured | Minimum | Upper | Range | 50% coverage | 95% coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| Geographic | Wrapped | 1.369 | 1.672 | 0.919 | 2.785 | 50.5% | 91.3% |
| Geographic | Plume | 1.999 | 2.304 | 0.825 | 4.285 | 37.5% | 79.4% |
| Quadrants | Wrapped | 1.835 | 1.421 | 0.648 | 2.903 | 43.4% | 89.0% |
| Quadrants | Plume | 2.387 | 1.778 | 1.217 | 4.373 | 29.9% | 75.3% |
| Distal | Wrapped | 1.742 | 2.325 | 0.690 | 2.566 | 45.2% | 84.7% |
| Distal | Plume | 2.275 | 2.440 | 0.350 | 3.377 | 32.2% | 80.5% |

Of 148 geographic, 127 quadrant and 37 distal folds, six quadrant folds have no measurements. Hudson has no usable quadrant split. Eligible eruption counts in score-column order are 37/30/21/28, 36/30/21/27 and 37/15/16/22. The median paired geographic loss increase was 0.404. The plume improved at Mount St. Helens (−0.518), YTT (−0.281) and barely at Taupō (−0.004). Upper-limit scores improved in two designs. The plume won 10/36 quadrant and 9/37 distal measured comparisons.

All 306 measured fold scores for wrapped reproduce archived predictions within 10⁻⁸. All wrapped folds passed numerical checks. Ten plume fits reached the 2,000 km effective height ceiling (Aso-4 six, YTT three, Campanian one), as did the full Aso-4 fit. All failures remain in the scores. The plume uses approximate local uncertainty. Neither the ceiling nor convergence establishes physical feasibility.

### What a missing sector means

**Aira follow-up after visual inspection.** The plume extends 4 cm due west to 59 km versus 31 km wrapped. At Eguchihama, [G025](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Aira_Osumi_fit.csv) is 2 cm. Wrapped maps 2.9 cm and the plume 34.9 cm. At the five measurements within 45° of west the median plume prediction divided by observation is 4.26 across fitted sites, 7.96 when geographically withheld and 12.83 when withheld by quadrant. Wrapped gives 1.15, 1.73 and 0.56. These are descriptive ratios of paired site values. The models were frozen before this check.

**[Vesuvius 1631](../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout).** Main transport turned from ESE to ENE. Late ash also reached north. West is plausibly upwind for the main fall, south could be crosswind, and ash was reported in Naples. The 214° gap cannot establish an ash-free sector. The workbook's 502 sites lacking primary readings have no reliable detection thresholds. The plume extrapolates an impossible grid peak of about 5 billion cm some 910 km south, 902 km from the nearest fitted site. Even wrapped misses 16 of 17 readings ≥16 cm.

**[Tajogaite](../data/audits/tajogaite-2021/README.md#duplicate-doubtful-and-zero-readings).** At 10–20 km in 45° sectors, both north and west have no fitted row. The western sector is water and the northern sector land on the modern [IGN shoreline](../data/audits/tajogaite-2021/POSITION.md). North has 88 field reports of no bed, west none. A threshold for original fallout is unknown. The new review command tabulates these differences without making a wind classification.

### All-site geological review

Four readers examined the paired plates separately from scoring. We checked all 229 eruption-level combinations on both grids at full, intermediate and proximal scales, including inner loops in the wider deposit. The plume never reaches 46 levels across 20 cases. Its single direction often gives smooth but overly rounded outlines, lost turns or a displaced inner loop. Wrapped can also create unsupported vent rings and distal protrusions. No repeated oscillations or systematic contour breaks at shorelines stood out. These are in-sample map checks. A miss means a measured bed at least as thick as the contour lies outside, unless a minimum or range is specified.

| Eruption | Main contrast from wrapped to plume, thickness in cm |
|---|---|
| Aira | The 4 cm tip swings from 105° to 94.5° and extends 248→468 km. At 64 cm the plume encloses 27 thinner readings versus three. |
| Aniakchak T1 | The 8 cm oval excludes the vent and 16 cm disappears despite ten measurements ≥16. |
| Askja | Rounded outlines replace the narrow eastern tongue. The shifted 64 cm loop misses 11/16 versus 4/16. |
| Aso-4 | The plume loses the turn from SSE to ENE and all 8–64 cm loops. Its 1 cm outline reaches 4,290 km SE. |
| B-Tm | The 64 cm loop shifts east, missing all six qualifying measurements and 13 minima. Wrapped also misses five and seven. |
| Calbuco | The 1 cm lobe broadens NE. The plume loses 16 cm despite 18 thick beds. Wrapped's 64 encloses only two thinner measurements. |
| Campanian | The eastern neck and SW shoulder disappear. Wrapped's 64 already misses all 14 qualifying measurements. |
| Cordón Caulle | The rounder SE lobe at 2 encloses 13 thinner readings versus six. It gains one thick bed. |
| El Chichón | The 1 cm lobe shifts from a doubtful SW extension to ESE. The plume loses 4 cm despite 16 qualifying measurements. |
| Fuji | Eastern 1 cm reach shrinks 104→50 km, short of an eastern station. The vent-centred 32 and 64 cm loops vanish. |
| Hudson | A narrower 8 cm fan misses 44/53 versus 31/53. Both miss the Laguna de los Flamencos cluster. |
| Hunga | No stations within about 57 km. The rounder 2 cm loop cuts across Tongatapu, missing nine versus none. |
| Ilopango | The outer fan turns south and 64–128 vanish. El Carmen's 120–190 maps to 132→54. |
| Kikai | The 128 cm loop loses its connection to the vent and excludes three nearby minima ≥200. The 2 cm tip extends 210→312 km. |
| Laacher See | Nearly circular contours replace the NE lobe. At 32 cm the plume conflicts with nine bounds or ranges versus one. |
| Mazama | The plume encloses all qualifying 64 measurements but loses 128–1,024 and flattens thick rim minima. |
| Minoan | The 32 cm reach expands 28→119 km yet still misses 9/11 measurements. The 64 cm loop moves east of the vent. |
| Enco | The 8 cm tip extends 56→148 km into a 263° sampling gap. Observations end at 23 km. |
| Huilo | The 512 cm loop moves off vent. Both 256 cm contours miss three ESE beds of 300–330. |
| Neltume | The broader 128 cm loop encloses 18/19 versus 12/19, but also an 8 cm bed. The 256 cm oval shifts north. |
| Pirehueico | Both point east. The displaced 128 cm loop misses 5/6 versus 1/6. |
| Mount St. Helens | A displaced 4 cm oval captures 25/30 versus none for the tiny wrapped vent ring, with four bound or range conflicts. |
| Novarupta | The plume smooths out the SW indentation and loses 128–1,024. At S6 a 637 cm bed maps to 665→117 cm. |
| Pinatubo C | The 8 cm reach expands offshore 79→133 km, crossing ranges ending at 6.2 and 6.5. |
| Reventador | The broader 1 cm oval excludes the vent. Misses fall 11→4 but it encloses two readings ≤0.3. |
| An-ei | Wrapped jumps from 45 km at 4 to 199 km at 2. The plume cuts 2 to 51 km and loses 128. |
| Bunmei | The 256 cm loop gains six thick measurements but also four thinner ones. The inner-to-outer turn disappears. |
| Satsuma | The 32 cm axis swings from SSE to SSW over sparse water. Misses rise 7→12 of 15. |
| Shikotsu | The 8 cm reach contracts 1,060→372 km and swings SE, missing marine core S189 at 28. |
| Tajogaite | Rounder 32 cm contours recover 31/42 versus 3/42 but still miss SW minimum R18. |
| Tambora | Broad WSW rings spread south offshore. The 64 cm loop vanishes despite 120 and 90 cm beds ESE. |
| Taupō | The 1 cm loop fills the western gap, reducing misses 12→6 but enclosing 21 thinner measurements versus five. |
| Tōya | The larger displaced 32 cm loop captures one of six thick beds versus none, still missing 80 cm NW. |
| Veiðivötn | Straight NE ovals lose the proximal turn and 32–256. Neither point-source geometry resolves the fissure. |
| Vesuvius 1631 | The nearly parallel 16 and 4 cm arcs close 3,732 and 3,826 km south. Wrapped reaches 10–59 km SE. Both fail. |
| Pollena | The 8 cm tip contracts 64→39 km and misses Ariano at 12. The 128 cm loop detaches from the vent. |
| YTT | Rounder 4 cm contours cut misses 26→9 of 54 but expand into the eastern gap. No 32–256 cm loops remain. |

The clearest next test is whether a displaced maximum can be constrained using phase-specific transport and search evidence, then recover concealed downwind sites without projecting large peaks into data gaps. These surveyed examples remain development cases.

## Sparse flank experiment

**Keep the new method experimental.** Sparse sectors with thin beds are informative. Treating every broad gap as a reason for faster thinning can also erase a real lobe. The [frozen candidate and controls](../src/empirical_isopach/models/sparse-flank.md) fail both the predictive and visual criteria. These 37 familiar surveys are development evidence. Keep the signed reconstructions, including the failure warning at Vesuvius.

The model measures angular gaps across **all distances** in each training set. It lowers the prior median smoothly into the gaps and gives thin or thick observations room to change that prediction. It adds no artificial stations. A missing bearing, a short transect and a searched absence have different meanings.

[Run the comparison](../src/empirical_isopach/models/README.md#run-a-comparison) · [All holdouts](model-holdouts.csv) · [Input editions](https://github.com/siyulai21/tephra-fallout-isopachs/tree/d6544b9b/data)

### Prediction at withheld stations

Compare `sparse-flank` with `wrapped-angular-covariance` on the same 312 buffered splits as above. Both passed the numerical checks on every fold. All input and ordered split hashes matched. Average losses first over records, then eligible folds within an eruption, then eruptions. Lower negative log scores are better. The last two columns give central interval coverage for measured beds.

| Holdout | Model | Measured | Minimum | Upper | Range | 50% coverage | 95% coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| Geographic | Wrapped | 1.3686 | 1.672 | 0.919 | 2.785 | 50.5% | 91.3% |
| Geographic | Sparse flank | 1.3691 | 1.587 | 0.867 | 2.769 | 51.0% | 90.8% |
| Quadrants | Wrapped | 1.8352 | 1.421 | 0.648 | 2.903 | 43.4% | 89.0% |
| Quadrants | Sparse flank | 1.8373 | 1.503 | 0.460 | 3.024 | 46.4% | 89.3% |
| Distal | Wrapped | 1.7418 | 2.325 | 0.690 | 2.566 | 45.2% | 84.7% |
| Distal | Sparse flank | 1.6962 | 2.214 | 0.598 | 2.456 | 46.4% | 84.9% |

Measured geographic loss fell in 18/37 eruptions. The largest gain was Mount St. Helens (−0.197) and the largest loss Aniakchak (+0.218). Quadrant prediction improved in 14/36. Distal prediction improved in 17, worsened in 19 and tied at Tajogaite. Removing Reventador changes the mean distal difference from −0.0455 to +0.0138. These small mean changes mask large local discrepancies.

**What if a few sections survive?** In an exploratory [distance-matched comparison](../src/empirical_isopach/models/sparse-flank.md#does-sparse-coverage-coincide-with-thin-beds), 53 of 63 measured locations in sparsely sampled 90° sectors had at most half the typical thickness elsewhere at similar distance, versus 449 of 1,702 other locations. The thin fraction was higher in 13 of 18 paired eruptions. The complete surveys defined the groups after the experiment. The geographic fits used only training rows. Neither Tajogaite nor Vesuvius 1631 contributes a sparse measured site to this subset. Vesuvius has no observation inside the gap.

Restricting geographic scores to all 63 locations in their original 23 folds gives 1.980→1.833, improving in 11/18 eruptions. Both methods overpredict 16 of the 53 thin beds by at least a factor of two using held-out bed medians. With all sites in the fit, the candidate maps 36 of these 53 beds more closely in log thickness. Their mean absolute log error falls from 0.475 to 0.443. At Aira, Eguchihama (2 cm) maps to 2.92→2.99 cm with all sites. With its geographic block withheld, predictions rise to 13.8→20.8 cm. The candidate barely changes western 4 cm reach (31.0→31.2 km).

**Tajogaite tests the shoreline distinction.** The largest bearing gap is 13.28° with all 282 records and remains 13.28° after withholding the outer quarter. Both fits revert to wrapped. The full posterior predictions at all stations match exactly and the distal score stays at 1.5674. In contrast, withholding geographic blocks creates gaps of 19–93° and withholding quadrants creates gaps of 94–97°. All eight measured scores get worse. Angular coverage must be measured again after splitting. A gap created by the experiment can mislead the model.

### Vesuvius 1631

The [field evidence](../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout) supports an eastern main fall, with late fallout also to the north. The 214° gap includes both likely crosswind and upwind ground. Neither side is a measured zero.

| Contour | Longest bearing clockwise from north | Longest reach, km | Measured beds and minima missed |
|---|---:|---:|---:|
| 4 cm | 133.5°→96° | 59.4→52.6 | 0→0 of 61 |
| 8 cm | 127.5°→93° | 32.5→33.4 | 3→16 of 41 |
| 16 cm | 124.5°→93° | 10.1→18.8 | 16→8 of 17 |

At 4 cm the eastern reach increases 50→52 km, while south contracts 54→22 and west 35→21. Omitting T97, T11bis and Monticchio one at a time still gives east/south reaches of 53/24, 51/21 and 46/22 km. Yet the candidate misses eight measurements and eight minima at 8 cm, including many northern sections. The median mapped thickness across the 23 sites named for Nola drops from 8.53 to 5.88 cm. Measured geographic loss improves 1.055→1.016 while minimum loss rises 0.862→0.865 and measured quadrant loss rises 1.265→1.275.

**Volume sensitivity only.** Grid volume in the gap falls 0.711→0.390 km³ (64.0→43.7%). The candidate's Earth integrals of the lower quartile, median and upper quartile maps are 0.389, 0.893 and 2.399 km³. Refinement changes each by less than 0.0003%. The coherent 95% interval still spans 0.323–155 km³ and 15 of 131,072 simulations exceed a million km³. Numerical convergence gives no assurance of physical plausibility. Use the accelerated fit with `RegionalField.from_fit`, `Deposit(reg, None, reg.coherent())` and default `integrate` and `joint_volumes` budgets to reproduce this check.

Applying the [thickness–area procedure](../docs/methods/wrapped-volume.md) to both median grids gives 1.111→0.893 km³ by direct integration, 0.790→0.468 exponential, 650→162 power and 0.786→0.446 Weibull. Both require the fallback based on site brackets alone. The selected band changes from five ranks (6.73–13.45 cm) to eight (5.66–19.03 cm). The differences include changes in contours and rank selection. No volume replacement is justified.

### Sparse flank geological review

Five readers examined paired maps separately from the scores. We checked all 222 combinations of eruption and displayed level on the two grids at full, intermediate and proximal scales, then searched the grids for detached peaks beyond the display limits. In-sample misses among 8,721 measured bed–level comparisons fell 1,269→1,247. Thinner measurements inside fell 691→663, missed minima rose 279→284 of 3,066, and upper or range conflicts fell 168→167. These counts reuse observations across nested levels.

The prior can favour faster thinning while the fitted field expands. After refitting, median grid volume in the widest unsampled sector grew by over 10% in nine eruptions and fell by over 10% in eight. At Taupō it almost doubled (0.0113→0.0214 km³). The added variance also acts in sampled directions. Total grid volume ratios ranged from 0.59 at Reventador to 1.28 at Hunga. The principal thickness–area screens selected a band for 36 cases in each model, failing at Hunga in both. These are sensitivities to survey geometry and model assumptions.

| Eruption | Main contrast from wrapped to sparse flank, thickness in cm |
|---|---|
| Aira | The 4 cm tip stays at 105° and 247–248 km, yet stations within 20° end at 62 km. Overprediction persists west at Eguchihama. |
| Aniakchak T1 | The eastern 16 cm bend gains N03‑43 (48) and excludes N03‑14 (5.5). Two T1 non-detections remain inside 4 without calibrated limits. |
| Askja | The 16 cm tip grows 30→33 km, gaining both 19 and 12 cm beds. ASK-D-113 (18 at 36.5 km) stays outside. |
| Aso-4 | The 8 cm tip turns 94.5→106.5° toward KH76-2-7 (15). The 1 cm reach due south contracts 1,371→1,177 km, still largely extrapolated. |
| B-Tm | Both bend from SE to east. Due east, 8 cm retreats 215→188 km. S67-J17 (9 at 89.5°) falls just outside. |
| Calbuco | The unsupported vent peak jumps 207→331. The NE 1 cm tip grows 77→79 km, still missing three 2 cm beds at 96–107 km beyond the frame. |
| Campanian | The 8 cm reach grows 1,204→1,243 km and takes in BAK1 (≤4). The apparent 128 cm reversal is a near tie between western and eastern tips. |
| Cordón Caulle | The 16 cm lobe gains SE beds of 28.5 and 31. It also expands due east from 6.5 to 10.9 km without nearby support. |
| El Chichón | At 1 cm the longest direction switches as SW reach contracts 57→51 km and eastern reach stays near 55. Only 46/63 records lie inside. |
| Fuji | The eastern 4 cm line gains HO-A-052/053. The vent peak rises 213→220 metres. Only the nearest site (60 cm at 1.87 km) lies inside 64 cm. |
| Hudson | The northern 4 cm reach grows 28→50 km. The nearest site is 36 km SE. The 302° gap's share of median volume rises 50.5→63.1%. |
| Hunga | The new SE notch at 2 cm loses ten Tongatapu beds of 2–2.5. Beyond the plotted levels a detached 4 cm patch peaks 36 km from the nearest site. |
| Ilopango | The outer SE turn leaves the round 128 cm loop almost unchanged. Both miss 18/21 qualifying minima including HS83-02 (≥600). |
| Kikai | The 32 cm loop gains six NE beds of 38–53. The 2 cm reach contracts 210→203 km, still beyond the farthest site at 144 km. |
| Laacher See | The 256 cm loop gains Gönnersdorf (345). The 1 cm tip still extends too far east, enclosing three ceilings of 0.5 while missing 3 farther north. |
| Mazama | The 1,024 cm reach shrinks 4.1→3.4 km, losing two rim minima of 1,200 and 2,000. No station remains inside. The last supported level is 512. |
| Minoan | Both turn from 109.5° at 128 cm to 84° at 2 cm. At about 44 km both reverse the contrast, mapping ≥37 WNW to 5.9 and 1 south to 11. |
| Enco | The 64 cm tip turns 124.5→112.5°, gaining SD6-178 (110) and losing SD6-181 (70). The unsupported 8 cm reach due south shrinks 31→23 km. |
| Huilo | The ESE 256 cm tip extends 11.1→12.8 km and still misses three 300–330 cm sections. Nearby 100 and 230 cm beds complicate widening. |
| Neltume | The 128 and 256 cm loops detach north toward 500–800 cm sections. The peak moves 16.7 km from the vent. No section tests the first 6.8 km. |
| Pirehueico | All tips stay at 93°. The 279° gap gains 0.062 km³ despite the lower vent peak. The 64 cm line still misses 80 and 75 cm readings east at 50–56 km. |
| Mount St. Helens | The 1 cm tip grows ENE 172→194 km. Both 4 cm bullseyes miss all 30 qualifying measurements. Only 101/206 sites fit in the full frame. |
| Novarupta | The ESE 8 cm tip extends 194→207 km, gaining Sharatin (16). Both 16 cm contours miss 14/31 qualifying measurements including Kodiak town (25.4). |
| Pinatubo C | Both turn from 238.5° at 8 cm to 259.5° at 1 cm. Peaks near 16 fall short of 33 SW and 32 SE. Both miss an offshore range of 3.1–3.4 at 1 cm. |
| Reventador | The detached 1 cm contour starts 18 km WSW and recovers three more beds. The western survey begins near 50 km. Vent thickness falls 55.6→0.58. |
| An-ei | The 2 cm tip jumps from 199 to 464 km ENE. A ray at 58.5° crosses the line three times at 42, 85 and 332 km. Tanabe (3) still maps below 2. |
| Bunmei | The 32 cm reach increases 16.9→18.9 km. A turn in the 128 cm core excludes both Loc.3 (250) and Loc.14 (≥250) just north. |
| Satsuma | The 32 cm tip turns 169.5→162° and shortens 33→29 km, gaining Loc.52. Farther south GSJ-1C-07 (≥15) still maps below 9. |
| Shikotsu | Both extend 8 cm about 1,060 km ESE. Beyond the plotted levels the isolated 512 cm patch loses both enclosed beds (843 and 685). |
| Tajogaite | The same 1 cm lobe continues SW offshore. The 32 cm core still misses both 190 NE and 182 WSW. |
| Tambora | The 32 cm tip turns 270→259.5° and extends 199→236 km, gaining a 45 cm section but still enclosing beds of 12 and 20 to its north. |
| Taupō | A new western shoulder at 1–4 cm spreads over the lake. The 8 cm reach shrinks 6.2→2.6 km and loses RNC-007 (8.4). |
| Tōya | The 16 cm tip turns 177→183° and grows 196→207 km, recovering Nakasato (20). Both map BT1 (1) and T013–014 (30 each) near 20 to the east. |
| Veiðivötn | The 4 cm tip turns 66→79.5° and gains Kálfafell (4). Both map close NE sites (8–12 and 0.6–1.5) near 3.3. |
| Vesuvius 1631 | The 4–16 cm tips turn east, but the 8 cm line cuts through Nola. A NW shoulder still reaches 17 km with little support. |
| Pollena | A northern indentation cuts through Nola. At 16 cm the count of missed beds and minima rises 4→11, including Nola_Spiezia (≥20). |
| YTT | The 256 cm loop turns from 331.5° to 346.5° with one proximal site in frame. The 4 cm line extends NW 2,290→2,364 km, still missing 24/54 measurements. |

The next test should distinguish a thin flank supported by measurements or documented searches from a gap with unknown search effort. Hold out actual thin sections, hide a known downwind lobe and truncate transects at a coast. Require recovery of all three without sacrificing the proximal structure.
