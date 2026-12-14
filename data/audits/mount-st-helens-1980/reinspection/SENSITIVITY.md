# What moves the reconstruction?

[Survey audit](README.md) · [Input signatures](scenario-inputs.csv) · [All predictions and integration checks](wrapped-sensitivity.csv) · [Physical comparisons](VOLUME-CHECK.md) · [Wood linkage test](wood/README.md)

**The six illustrated beds change the integrated volume most. The treatment of partial beds strongly changes the near-source shape.** A small change in the integral can hide a large change at a critical station. None of these comparisons establishes that a given alternative resolves both the proximal and distal failures.

## Matched fits

All 11 fits passed the numerical and integration checks. This table uses direct integration of the pointwise median regional field in the sensitivity runs. The paired values **3.8202 and 0.5798 km³** differ slightly from 3.804 and 0.579 km³ in the [saved grid comparison](VOLUME-CHECK.md#where-the-volume-went). Compare runs within each method. The quartile map integrals in the source table are distinct from whole-volume quantiles calculated from joint posterior draws.

The four station columns give median primary thickness in centimetres at the same locations in each run. A1 is the station on the axial section of Fig. 359. A3 in the last station column is a separate profile on Fig. 259. The last column is the farthest 5 km sample with median thickness ≥1 cm on the ray toward TBUNKNOWN, bearing 088.277°. This one ray differs from maximum deposit reach.

| Data treatment | Sites | km³ | 359-A1 | CAREY1 | 247-2 | 259-A3 | Ray, km |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Principal | 206 | 0.5798 | 4.83 | 2.60 | 1.61 | 1.56 | 45 |
| Earlier edition | 180 | 3.8202 | 3926.17 | 38.37 | 2.39 | 1.48 | 40 |
| Omit all 20 minima | 186 | 0.6543 | 38.07 | 19.79 | 4.09 | 3.36 | 45 |
| Read graphical centers | 206 | 0.5851 | 5.83 | 3.21 | 2.00 | 1.92 | 45 |
| Project 12 sites onto profiles | 206 | 0.5801 | 4.71 | 2.55 | 1.63 | 1.59 | 45 |
| Omit 359-C7 | 205 | 0.5798 | 4.84 | 2.60 | 1.61 | 1.56 | 45 |
| Omit Wood | 191 | 0.5634 | 4.86 | 2.60 | 1.62 | 1.57 | 50 |
| Omit all TB rows | 173 | 0.4948 | 5.49 | 4.14 | 1.28 | 1.22 | 80 |
| Omit JD1 and JD21 | 204 | 0.6193 | 4.67 | 2.49 | 1.59 | 1.54 | 50 |
| Omit western towns | 204 | 0.5726 | 4.38 | 2.42 | 1.45 | 1.39 | 45 |
| Omit June ASW | 181 | 0.5456 | 12.03 | 3.17 | 1.62 | 1.53 | 20 |

## What the proximal sites can establish

Adding just the six illustrated beds to the earlier 180 sites reduces the integral from 3.8202 to 0.6543 km³. The remaining 20 minima bring it down to 0.5798. Along this particular sequence of additions, the first step accounts for **97.7%** of the decline, calculated as (3.8202 − 0.6543) / (3.8202 − 0.5798). The two steps can interact. This calculation cannot apportion causality among individual sections.

The 186-site fit brings CAREY1 to 19.79 cm against a 20 cm reading. It puts 38.07 cm at 359-A1 against an illustrated 17.7–18.0 cm. Fitting the 20 minima at their thresholds brings the predictions down to only 2.60 and 4.83 cm. The 12.8% volume increase upon omitting minima understates how different the two fields are. In both cases the two test locations contributed to the fit. Their discrepancies are descriptive checks, with no claim of independent prediction.

A concrete example illustrates why the modeling convention matters. [247-2](figures/fig-247-01.png) and [259-A3](figures/fig-259-01.png) are just [1.11 km apart](site-overlaps.csv) northwest of the vent. Their drawn caps read [3.2–4.2 cm and 0.3–0.7 cm](GEOMETRY.md). Only minima of 3.2 and 0.3 cm enter the survey. A total of 4 cm at both sites could satisfy both lower limits. Treating the thresholds as measured totals imposes a more than tenfold contrast. A near-constant regional thickness of about 1.6 cm in the principal fit undershoots the thicker cap. The sections differ in authorship, exposure and potentially the airborne material recognized. Map uncertainty cannot establish co-location. Do not infer a true tenfold change in total fallout from this pair.

Across all 20 minima, the principal regional median falls below the threshold at **8** sites, and the median including local preservation falls below it at **9**. Reproduce by selecting the lower-limit rows of [field-sites.csv](field-sites.csv) and comparing `new_primary_cm` and `new_fitted_bed_cm` separately with `threshold_cm`. These comparisons assess compatibility of median predictions with preserved amounts. They neither treat excess thickness as an error nor test interval calibration.

Reading all graphics at their centers, shifting the 12 eligible locations onto the profiles or removing 359-C7 changes the integral by less than 1% each. The profile shift retains the proposed marker matches. None of these changes tests a different phase assignment or ensures that an illustrated stack captures the original uncompacted total. Omitting the 25 ASW sites sampled in June increases 359-A1 from 4.83 to 12.03 cm while reducing the integral by 5.9%. The date, sampled sector and number of nearby observations all change together. This cannot isolate effects of later 1980 falls or ash compaction.

## What the distal sites can establish

- **Missoula.** Removing all 33 TB rows lowers the integral by 14.7%. The 1 cm reach on the fixed ray grows from 45 to 80 km. At 746 km along that same bearing, the TBUNKNOWN prediction falls from 0.0375 to 0.0000238 cm, a factor of about 1,576. The digital value is 0.1 cm. The apparent increase in ray reach coexists with a much thinner far field. This is a survey-coverage and [shared-calibration test](loading/README.md). It removes the Missoula anchor, the thicknesses derived from loading and TBUNKNOWN, an isolated site east of the traverse whose calibration history is unclear.
- **Davis.** Removing only JD1 and JD21 increases the integral by 6.8%. Their respective thicknesses, 0.03 and 0.01 mm, are positive in the digital source. Rounding them to zero or discarding them changes the information about the deposit margins. The principal regional medians at these two sites are 1.74 and 0.425 mm. The discrepancies remain large even after allowing the local term, at 0.173 and 0.057 mm.
- **Wood.** Removing all 15 positive SW rows lowers the integral by 2.8% and lowers the median at the digital SW328 and SW344 positions from 2.32 and 2.68 mm to 2.12 and 2.44 mm. The separate [Moscow position test](wood/README.md) omits just those two sites. It raises the integral by 1.54% to **0.5888 km³**, raises the two medians to 2.42 and 2.79 mm and leaves the ray reach at 45 km. The [204-site fit](wood/wood-wrapped-sensitivity.csv) passed both numerical checks. Neither the direction nor size of the response resolves the station identities.
- **Morton and Mossyrock.** In the [first edition](../wrapped-sensitivity.csv), omitting both towns reduced 3.82 to about 1.29 km³. Here it reduces 0.5798 to 0.5726 km³, just 1.2%, although Morton's primary thickness still drops from 4.53 to 3.14 mm. Later field additions altered the apparent influence of these sites. Neither comparison invalidates the town observations.

## Implications for the next experiment

Keep the prescribed threshold fit as the reference. A separate development test could treat incomplete beds as one-sided constraints, then compare projected section and deposition-phase variants under matched geographic splits. Require prediction of the axial thicknesses, proximal minimum exceedance, distal maximum, and transverse thinning. The [Ritzville soil transect](VOLUME-CHECK.md#a-separate-field-campaign-near-ritzville) has already revealed failure and is no longer a blind selection test. Preserve it as a diagnostic. Seek independent, time-resolved observations for future evaluation. The signs of nearby residuals and the four repeated USGS plates are dependent.

## Replay

Use the repository edition selecting the 206-site input. Verify the saved rows against all declared scenario inputs with the first command. The second command recomputes the fits, reusing the signed principal fit and writing the shared sensitivity table.

```sh
python -m benchmarks.wrapped_angular.survey_sensitivity mount-st-helens-1980 --verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.wrapped_angular.survey_sensitivity mount-st-helens-1980 \
  --principal eruptions/mount-st-helens-1980/results/wrapped-angular-covariance \
  --checkpoints results/helens/sensitivity
```
