# How much of the 1477 basaltic fall can the sites constrain?

**Publish the [43-site reconstruction](../../../eruptions/veidivotn-1477/README.md) provisionally.** The inferred footprint is broad at 1 cm and small at 10 cm compared with Payet–Clerc et al. (2026). This contrast holds in all 19 analyses at the stated source. Even without choosing how to extrapolate either map beyond the published levels, there is too little thick fallout in our fit to match those contours. Both the survey coverage and the spatial model could contribute.

[Field decisions](README.md) · [Initial question](DESIGN.md) · [Additional stations](EXTENSION.md) · [Correction after first results](CORRECTIONS.md) · [Exploratory band test](BANDS.md) · [Refits](sensitivity.csv) · [Station predictions](site-checks.csv) · [Area comparison](bands.csv)

![At Askja, nearby thick and discontinuous beds disagree with both fitted fields. The median map falls below the published lower bound in seven thickness bands.](comparison.png)

## What the extra field sites change

The 35-section control predicts less ash than all four southern profiles. The medians are 2.77–3.06 cm, with observations from 4 to 10 cm. Adding all eight stations raises these medians to 3.96–4.14 cm. The model still misses much of the thickness at Kvísker. At Daðastaðaleiti the median falls from 2.17 to 1.69 cm, within the 2 cm limit.

At 29-08-06 and C117 the 35-section medians are 5.14 and 5.23 cm. The observed ranges are 8–12 and 0.6–1.5 cm only 2.87 km apart. The enlarged fit puts 3.62 and 3.71 cm there. X101 has at most 0.7 cm of discontinuous ash. Even after fitting that limit the median is 3.94 cm. The plotted intervals show the middle half of the latent field at each site. A local bed can differ from that field. Patchy preservation is a plausible explanation, as are differences in correlation, terrain and dispersal that a smooth field cannot resolve.

Relative to the survey alone, adding the eight observations increases the direct median integral from 6.73 to 7.57 km³ (+12.5%). The new sites are informative even where they disagree. Keep both discontinuous horizons as evidence of preserved thickness, with [the alternative excluding them](sensitivity.csv) alongside. Removing them raises the 10 cm area from 4,044 to 6,965 km² (+72.2%) but **reduces** volume by 7.1%. An individual contour can give the wrong direction for a volume change.

## Where the volume differs

The [median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/deposit.json) integrates to 7.5745 km³. Of that, 3.43 km³ lies beyond the farthest site and 4.42 km³ lies outside the hull. These regions overlap. The [direct integration](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/earth-integrals.json) gives 7.5734 km³, including 3.26 km³ beyond 300 km. Neither the grid nor direct integration adds observations there.

The authors’ [isopachs and volume calculation](https://doi.org/10.1007/s00445-026-01966-w) also use older surveys. Their exponential, power law and Weibull estimates are 10.4, 11.3 and 14.79 km³. They discard the last and retain **10.8 ± 0.5 km³ bulk**. Their 4.3 ± 0.2 km³ dense-rock equivalent is a different quantity. Our own [curve fits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) range from 4.36 to 46.7 km³. The two largest fits share a divergent power-law limit. Decline to pool any of these estimates. The published contours share observations with us and cannot validate our model independently.

The refined median areas at 1 and 10 cm are 117,640 and 4,036 km² against [Table S.3](../../sources/veidivotn-1477/isopachs.csv) areas of 87,566 and 12,965 km². Even the smallest computed 1 cm area among the 19 runs on both principal rules exceeds 89,570 km². The largest 10 cm area is under 7,123 km². These directions also hold in the earlier edition. They are conditional on the printed areas, whose delineation uncertainty is unknown.

For two nested levels, the volume represented by their thickness difference must lie between the two contour areas times that difference, with units converted to km³. Apply this to the model by counting, for example, at most 4 cm above a 6 cm base in the 6–10 cm band. This counts the full 4 cm at every location with at least 10 cm. It gives 0.235 km³ where nesting alone requires 0.519–0.878 km³ on the published map.

| Thickness increment | Median field, refined (km³) | From published areas (km³) | Interpretation |
|---|---:|---:|---|
| First 0.5 cm | 3.535 | Open at zero | Includes a base under every thicker deposit |
| 0.5–1 cm | 0.821 | 0.438–0.674 | Larger than the upper bound |
| 1–2 cm | 0.763 | 0.560–0.876 | Unresolved |
| 2–1,000 cm | 2.359 | 3.875–17.768 | Smaller in **all seven** constituent bands |
| Above 1,000 cm | 0.095 | Open at the top | No published maximum assumed |

The seven differences each clear the [5% and resolution criteria](BANDS.md). Together they imply a minimum shortfall of about 1.516 km³ at the printed areas. Even with the excess in thin ash the 0.5–1,000 cm contribution is 3.943 km³ against a minimum 4.873 km³. The outer tail alone cannot explain the difference. This result concerns the two maps. Contour uncertainty, missing stations and uncertainty about the original preserved bed remain open.

## Which field choices matter?

The [design](DESIGN.md) flags changes of at least 20% in volume or either area, a factor of two at section 6, or a change of mode. Compare the two survey-only additions to their 35-site parent and other runs to the 43-site principal. The [full table](sensitivity.csv) includes input digests and both integration rules. These thresholds describe sensitivity and carry no statistical significance.

| Alternative | Volume (km³) | Area at 10 cm (km²) | What changed materially |
|---|---:|---:|---|
| Principal | 7.57 | 4,044 | Reference |
| Section 6 as >2.5 cm | 5.74 | 4,972 | Volume −24.2%, area +22.9%, site median 713 to 46 cm |
| Section 6 as >250 cm | 7.19 | 4,099 | None, site median 435 cm |
| Survey only | 6.73 | 4,633 | None |
| Survey with >2.5 cm | 5.28 | 7,107 | Volume −21.5%, area +53.4%, site median 635 to 36 cm |
| Survey with >250 cm | 6.37 | 4,656 | None |
| Move origin 7 km southwest | 7.45 | 4,797 | Site median 713 to 232 cm |
| Omit five missing tops | 7.48 | 5,650 | Area +39.7% |
| Omit three Askja logs | 7.21 | 5,906 | Area +46.0% |
| Omit C117 and X101 | 7.03 | 6,965 | Area +72.2% |
| Omit X101 | 7.39 | 4,912 | Area +21.5% |
| Omit four soils | 6.92 | 3,158 | Area −21.9% |

The northeast shift, separate removals of 5, 15, SD or the northern limit, group removal of seven map conflicts and admission of the disputed 16-07-08 pass none of the effect thresholds. No run crosses the 1 cm area threshold or changes mode. The southwest shift raises the 10 cm area by 18.6%. Omitting section 5 reduces the section 6 median by 45.5%. Neither the uncertain unit at 6 nor the effective source should be selected by model agreement. Fitting minima at their endpoints greatly amplifies the consequence of reading 2.5 as centimetres. The [unfitted prediction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/archive-probes.json) of 713 cm cannot settle that reading.

**Correction check.** The original [19 summaries](inferred/sensitivity.csv) and [probes](inferred/site-checks.csv) used the rounded inverse origin. Comparing both editions confirmed that only the two vent columns changed in each accepted table. Archive changes were limited to C133 becoming C135 and the 02-08-08 note. The [caption origin](CORRECTIONS.md) moves the principal volume by +0.82% and the site 6 prediction from 514 to 713 cm. Across matched runs the largest absolute volume and 1 cm area shifts were 9.4% and 15.9%. Only the survey with the literal minimum crossed a threshold in this origin comparison. Its 10 cm area rose 44.4% and its site 6 median changed from 15.1 to 36.4 cm. The new origin also moves both literal alternatives across the 10 cm change threshold relative to their own controls and the survey-only literal contrast across the volume threshold. Retain the published origin on source grounds.

## Geographic prediction and interpretation

The [geographic holdouts](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/heldout.csv.gz) miss two of 21 measured beds at nominal 95%. Across blocks the counts are 1/2, 5/5, 6/6 and 7/8 inside, giving 84.4% with equal block weights or 90.5% with equal rows. The misses are the 550 cm observation at section 5 and 7 cm at section 10. The corresponding held-out bed medians are 9.05 and 1.11 cm. One of the seven disputed map readings is at 10. At section 32 the probability of exceeding 192 cm is just 0.87%. Treat minima as exceedances in evaluation. Scoring them as measured depths would answer a different question.

When the Askja group is held out, the predicted bed medians at 29-08-06, C117 and X101 are 8.07, 8.28 and 9.33 cm. The probability of the reported C117 interval is 0.44% and of the X101 upper limit just 0.016%. The nearby thick profile is credible in the same forecast. These are development checks on known evidence. Neither prediction coverage nor the 3.67–56.5 km³ conditional draw interval measures uncertainty about station selection, source interpretation or which layers survived.

**Decision.** Adopt the reconciled observations and qualifiers. Release the common model unchanged and flag the provisional volume and thin-bed failures. Keep section 6, the disturbed soil, uncertain reworked bed and two absences outside the fit. Defer phase allocation until the unit logs can be associated with the whole-section readings. Seek [earlier station registers](SEARCH.md) to test whether wider sampling explains the area deficits, and compare an extended source with the single point on fixed stations. A prediction failure alone cannot diagnose erosion.

## Reproduce

Use the [pinned environment](../../../requirements-tested.txt), CPython 3.12.14, single-thread BLAS and OpenMP, with the registered field edition at `909d0dce83ebfa7e4d2cafc01ad521d445d7a5c3` and the analysis scripts and packet in this release. Check [the sources](../../sources/veidivotn-1477/README.md). To regenerate the fit, run the following in a fresh directory under ignored results. For the direct diagnostics alone the published packet is the default.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.veidivotn
tephra-isopachs fit --model wrapped-angular-covariance veidivotn-1477 --numerics accelerated --output results/v1477/wrapped-angular-covariance
python -m benchmarks.veidivotn_sensitivity results/v1477-runs
python -m benchmarks.veidivotn_sensitivity results/v1477-runs --export
python -m benchmarks.veidivotn_bands results/v1477-bands.csv
python -m benchmarks.veidivotn_figure results/v1477-comparison.png
python -m pytest -q tests/test_veidivotn.py
~~~

To use a freshly fitted posterior, pass `--packet results/v1477/wrapped-angular-covariance` to the sensitivity run and band comparison. For the superseded origin repeat the fit and sensitivity steps at `0a5f606d3e4b2def8a0f0cdf7c3ec34a5fce8cbc` in isolation, passing its new packet and using a separate output location. The earlier code predates the band test. Resume missing contrasts with disjoint `--only` names, then export once all 19 JSON records exist. Verify the registered inputs and engine before combining results. The default local-direction option resolves to crosswind-polar for these surveys because two-direction support is insufficient. The direct scripts use the accelerated implementation throughout. Both principal fits include full holdouts and coherent draws. The 36 alternatives are median-field comparisons only.

The [refits](../../../benchmarks/veidivotn_sensitivity.py) integrate all radial crossings in log thickness against equal-area radius. All regional diagnostics passed. The two rules use 12 radial nodes per annulus with 72 angles and 20 with 144 angles. The largest changes across both editions are under 0.00033% for volume, 0.36% at 1 cm and 0.88% at 10 cm relative to the finer rule. The [band test](../../../benchmarks/veidivotn_bands.py) adds 32 × 288 with a rotated grid. Each decomposition sums to its direct integral. The map grid, direct quadrature and contour calculations use different numerical resolutions. Keep those differences separate from field sensitivity. The [figure](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/veidivotn_figure.py) uses the released station and band tables.
