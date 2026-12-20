# How far should fallout extend into a survey gap?

**Keep anchored reach experimental.** It shortens the northwest flank at Cerro Hudson without raising the vent estimate. It also cuts the Hunga volume by 6.8% where island and seabed sampling give little evidence about wind. The [released wrapped model](wrapped-angular-covariance.md) predicts measured beds better on all three holdout designs. No case, atlas, input or published volume changes.

[Model](../../src/empirical_isopach/models/wrapped_angular/anchored.py) · [Tests](../../tests/test_anchored_reach.py) · [Candidate scores](../../comparisons/anchored-reach.csv) · [Both controls](../../comparisons/angular-reach.csv)

![Four overlays with station thickness classes. Anchored reach contracts the northwest at Hudson, leaves a broad southeast fan at Vesuvius, barely shifts the southern edge at Aso-4 and contracts an offshore sector at Hunga.](anchored-reach.png)

Each panel uses one level, with the three distances in legend order. Radius along a ray and the southernmost point on the entire contour answer different questions. At Aso-4 the due-south radius shortens by about 80 km, yet the southernmost point moves just 11 km toward the vent in northing.

## A continuation that keeps the measurements in place

[Thin sections occur more often in sparse directions](../../src/empirical_isopach/models/sparse-flank.md#does-sparse-coverage-coincide-with-thin-beds). An entirely empty arc has no such comparison. Land availability, preservation and search effort are unknown to this estimator. A shoreline can make faster thinning a poor assumption. [Angular Reach](angular-reach.md) changes regional distances during fitting. This variant fits wrapped once and changes extrapolation beyond observed radii. It asks whether a proximal station should protect that direction all the way to the distal limit.

1. Use training positions including bounds in the equal-area chart after undoing the axial stretch. Remove vent positions and duplicates for this geometry only. With fewer than four distinct off-centre positions use wrapped. A direction $\phi$ is open if no bearing lies within 22.5°. Thus every contributing gap exceeds 45°. At each open direction let $H$ be the greatest station radius within 60°, or zero with none. Split arcs at all window edges. Nearly aligned bearings leave nearly the same opening.
2. For a query $(r,\theta)$ let $x=\max(r-H,0)$ and average $x^2/(x^2+H^2+12^2)$ over open directions, counting closed directions as zero. Distances are km. Use the normalized raised cosine $[1+\cos(3u)]/(2\pi/3)$ for wrapped offset $|u|=|\phi-\theta|\le\pi/3$ and zero outside. The exact integral over the constant-$H$ arcs gives $G$. The 12 km transition is the second wrapped radial band. These windows and scale are hypotheses.
3. Average $e[1-\cos(\theta-a)]/2$ over the wrapped posterior of transport eccentricity $e$ and bearing $a$ across all dilution components, using the corrected mixture weights. Call this $U$. Circular transport contributes zero. Equally weighted opposed axes still contribute half their mean eccentricity. Transport eccentricity can differ substantially from the visible outline. This plug-in estimate is shared across realizations and its uncertainty is omitted.
4. Put $D=1+UG$ and transform radial distance in the regional mean and covariance basis as in Angular Reach, $r'=Dr/\sqrt{1+(D^2-1)(r/R)^2}$ for chart rim $R$. Keep the physical local bed covariance, observation likelihood, support, scatter and integration area unchanged. The smooth kernel spreads influence up to 120° from a station. A proximal site still closes 45° at every radius. Only its influence through $H$ fades farther out.

At each station all contributing directions have $H\ge r$, so $G=0$. Training predictions, mixture weights and the conditional field at those positions stay fixed. Along a ray $D$ is nondecreasing. The radial derivative has positive numerator $D+rD'(1-r^2/R^2)$. Thus the transformation preserves radial order, the vent, the rim, peak heights and contour topology. It can move a peak and shrink a real lobe. It cannot generate a missing lobe or correct a bad central amplitude. The [Somma rim proxy](../../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout) at 1.8 km still challenges the entire Vesuvius median surface, whose peak of 22 cm falls well below the reported 110 cm minimum.

## Prediction on measured and bounded beds

We fixed the rule, contrasts and adoption criteria before fitting on the [38 familiar editions](https://github.com/siyulai21/tephra-fallout-isopachs/tree/600da09a47cb6dc519d5946307625c9cbdf429e7). These are development results. Require lower geographic measured loss than wrapped with no deterioration in directional transfer or calibration. Give [geological review](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs) equal weight. Require the Vesuvius 4 cm tip to turn to 117° or less without losing 4, 8 or 16 cm support and no material failure on concealed lobes or contour shape. **Both tests failed.**

| Withheld | Folds | Measured loss, wrapped → Angular Reach → anchored | Anchored 50% / 95% coverage | Minimum loss, wrapped → anchored | Upper | Range |
|---|---:|---:|---:|---:|---:|---:|
| Geographic | 152 | 1.3572 → 1.3625 → 1.3620 | 49.65% / 91.65% | 1.613 → 1.623 | 0.919 → 0.905 | 2.818 → 2.823 |
| Quadrant | 130 | 1.8269 → 1.8767 → 1.8567 | 43.16% / 89.01% | 1.395 → 1.424 | 0.648 → 0.612 | 2.949 → 2.967 |
| Distal | 38 | 1.7825 → 1.7521 → 1.7830 | 42.94% / 83.54% | 2.185 → 2.188 | 0.690 → 0.690 | 2.732 → 2.728 |

Smaller negative log scores are better. Score withheld measurements as densities in natural-log cm and calculate their central coverage. Fit reported minima at the stated value and score them as exceedances. Score upper limits and ranges separately as events. Average within folds, then within each eruption, then equally over eligible eruptions for each measure. The 10,461 test appearances reuse sites. Every split and input hash matched and the freshly conditioned parent reproduced all 320 frozen scores at stored precision. All numerical checks passed.

Geographic loss increased against wrapped on 26/38 surveys, most at Hunga (0.131 → 0.200). Quadrant loss increased on 28/37, most at Cordón Caulle (+0.278). Hudson has no eligible quadrant fold. The mean quadrant improvement over Angular Reach survives omission of any one eruption, though only 18/37 improve. The distal ranking against Angular Reach reverses without El Reventador. All three anchored mean measured losses remain worse than wrapped after any single eruption is removed.

## Reading the maps

We traced **223 doubling levels on 38 surveys** in the published full, intermediate and proximal frames. All 4,698 fitted positions stayed fixed. Every displayed level retained its station classifications and a single outward crossing per bearing. At 29 levels at least one ray shortened by over 1 km. The largest added inward turn on a 2% perimeter step was 0.77° on Novarupta's 2 cm line. The strongest existing bend, 30.6° on the Campanian 4 cm line, persists. No detached patches or new abrupt transitions appeared.

- **[Hudson Phase II](../../data/audits/hudson-1991/README.md).** Historical southeast transport supports a shorter northwest flank. All 123 stations lie at 111–169° and none within 35.8 km. Smooth 4–32 cm contours tighten northwest. The 4 cm tip stays at 123° and 123 km. The unsampled vent estimate stays at 16.2 m. Angular Reach raised it to 21.7 m. The northwest thinning rate remains unmeasured.
- **[Vesuvius 1631](../../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout).** The 4 cm tip turns from 133.5° to 121.5°. Southern reach at 4, 8 and 16 cm changes from 54.1, 28.8 and 8.5 km to 47.0, 26.3 and 8.3. Misses stay at 0/61, 3/41 and 16/17. T56 (25 cm) remains just inside 16 cm at 16.21 cm. The broad southeast lobe and rounded core still fit the thick eastern and northern groups poorly. Of 247 workbook entries strictly between T97 and Pila13 clockwise, 198 are northwest and none south or southwest (45° sectors). None sets a detection limit. Separate omissions of T97, T11bis and Monticchio give southern 4 cm radii of 52.0, 35.4 and 42.1 km.
- **[Aso-4](../../data/audits/Aso-4/occurrence-review/README.md).** Only two ambiguous fall or flow readings lie within 45° of south, 60 and 75 cm at 88 and 98 km. The 189–209° opening has $H=290$ km from CSH1. The southwest edges of the 1–8 cm lines retreat but the eastern fan and 64 cm core stay put. Omitting both ambiguous sites gives southern 1 cm reaches of 1,441 → 1,262 km. Omitting CSH1 alone gives 1,262 → 1,177 km. Omit CSH1 and U1429B together and the forecast median thicknesses fall from 10.2 and 14.3 cm to **5.4 and 7.9 cm** against observed 32 and 27 cm. With KH76-2-7 alone withheld, both predict 5.6 cm against 15 cm. Marine undersampling can hide thick beds.
- **[Hunga](../../eruptions/hunga-2022/README.md) and [Tajogaite](../../eruptions/tajogaite-2021/README.md).** Hunga's 58 island records and one western seabed record occupy 57–100 km. Even its rounded 1–2 cm lines contract north-northwest. Geographic loss rises while distal loss improves. Tajogaite's 13.3° largest gap leaves the entire field unchanged, including the offshore extension and tight 32 cm core. Withholding sites opens gaps in six of nine folds. Geographic loss rises from 1.0833 to 1.0844.
- **Other limits.** Mocho-Enco's 8 cm southwest radius contracts from 18.5 to 15.8 km while 52% of median volume remains in its largest gap. Mount St. Helens still misses the distal thickening and the circular 4 cm core excludes all 30 qualifying beds. The Tambora 16 cm waist, Taupō northern shoulder, Kikai 128 cm neck and Fuji's unsupported peak remain. Minoan, Ilopango, Aira, Satsuma and Pinatubo C join Tajogaite in exact fallback.

### Integrals of the median maps

| Survey | Direct km³, wrapped → anchored | Exponential | Earth-limited power | Weibull |
|---|---:|---:|---:|---:|
| Vesuvius | 1.111 → 0.933 | 0.790 → 0.679 | 650 → 519 | 0.786 → 0.641 |
| Hudson | 4.284 → 4.037 | 3.552 → 3.365 | 4.884 → 4.604 | 4.884 → 4.604 |
| Aso-4 | 605.1 → 594.1 | 545.3 → 536.2 | 1,169 → 1,145 | 860 → 868 |
| Hunga | 2.056 → 1.916 | — | — | — |

All are conditional bulk-volume diagnostics. The three [area laws](wrapped-volume.md) share the same field. Only site-bracketed ranks qualify for the first three rows (5, 17, 18 respectively). Hunga lacks an eligible band and about 1.02 km³ of its candidate integral comes from columns below 1 cm. Reject the Vesuvius power extrapolation from just 6.73–13.45 cm. Its unsampled sector alone contributes 0.537 km³ to the direct candidate estimate. For Vesuvius, 131,072 coherent candidate draws give median integrated volume 1.87 km³ and a conditional 95% interval of 0.295–3,919 km³. The numerical refinement passes, yet 158 draws exceed a million km³. This physically implausible tail rules out a reliable volume claim.

## Concealed and sparsely sampled sectors

Repeat the [Angular Reach simulation](angular-reach.md#hiding-known-fallout) with layout seeds 72437 and 72438. Use its single, circular and turning deposits, three deletion widths, retained opposite spokes, log scatter, probe grid and 11 doubling levels. Pool the following dependent inclusion counts over the two layouts. Each cell compares wrapped → Angular Reach → anchored.

| Deletion | True inclusions | Missed | Excess |
|---|---:|---:|---:|
| Main sector | 50,198 | 7,227 → 8,587 → 7,712 | 2,493 → 1,858 → 1,913 |
| Crosswise | 38,778 | 4,001 → 5,391 → 4,696 | 2,064 → 1,563 → 1,617 |
| Opposite, two retained | 30,716 | 1,688 → 1,688 → 1,783 | 3,584 → 3,582 → 3,318 |

All 180 fits passed numerical checks. Full circles with radial truncation gave identical results. In the main-sector deletions mean absolute log error, weighting the 18 trials equally, improves from 1.409 to 1.376 against wrapped despite 485 more misses. Hiding 210° around the single pulse increases misses from 959 to 1,016 and 1,420 to 1,490 respectively. Two layouts establish a failure mode. Its frequency remains unknown.

On [fixed sites](../../tests/test_angular_reach.py), changing the two northern beds at 5 and 15 km from 6 and 2 to 180 and 60 cm changes the 10 km median from 2.88 to 84.06 cm in both fits. At 50 km the candidate predicts 0.137 and 3.80 cm against wrapped 0.189 and 4.32 cm. The next test should distinguish independently documented search opportunity from offshore gaps before applying a penalty.

## Reproduction

Use the input editions above, one BLAS and OpenMP thread per process, the accelerated backend and fresh destinations. Compare the ordered row digests with the frozen tables. The catalogue comparison reused each unmodified posterior for its wrapped control by removing the coordinate transform. Running the wrapped model separately gives the same scores. The [benchmark](../../src/empirical_isopach/models/benchmark.py) recomputes the geometry and posterior from each training set alone.

```sh
tephra-isopachs benchmark --model anchored-reach --reference eruptions --output anchored.csv
tephra-isopachs review vesuvius-1631 --model anchored-reach --numerics accelerated --reference eruptions --output anchored-maps
```

The review command predicts directly. For the catalogue screening above, transform each signed median grid's radii along each of 240 bearings with `fit.continuation.reach.transform` in physical chart coordinates. Interpolate the published log10 cm radially at those positions and retain the original 193 physical radii for drawing and integration. Use the parent grid unchanged when inactive. Compare `review.support` on the union of levels and follow the [volume procedure](angular-reach.md#reproduce-the-comparison). For the interpolation check take up to 128 evenly spaced indices (round down) in the radius-major list of changed nodes per survey. For omissions repeat the fit without Vesuvius CSV rows 21, 9 or 74, or Aso-4 rows 4+6, 108, 92+108 or 36. Sample the original cardinal rays directly. Withhold the stated sites only.

Bisection of the warped radius at 46,080 active crossings agreed with resampling within 0.15%, at worst 0.60 km in absolute distance. On 3,855 checked nodes with a change above 0.000001 log10 cm and published median at least $10^{-0.5}$ cm the maximum absolute difference from direct prediction was under 0.00162 log10 cm. Two borderline station decisions differ between both interpolants and direct prediction (Taupō row 7 at 8 cm and Tajogaite row 16 at 1 cm). On the four illustrated surveys, Enco and Novarupta, we also summed direct predictions over Earth using the standard radial intervals with 12 nodes and 48 bearings offset by a quarter step. Each total differs from its resampled integral by less than 0.1%. These are numerical checks. Independent field validation remains open.
