# Does a broad gap justify a shorter dispersal distance?

**Keep angular reach experimental.** At Vesuvius in 1631 it shortens the southern 4 cm radius by 14 km and keeps the same three misses at 8 cm. It also loses the last station inside the 16 cm line. In known deposits it can erase a real hidden lobe. The [published reconstruction](../../eruptions/vesuvius-1631/README.md) remains provisional. Neither fit establishes the wind or a reliable whole-deposit volume.

[Implementation](../../src/empirical_isopach/models/wrapped_angular/reach.py) · [Paired scores](../../comparisons/angular-reach.csv) · [Tests](../../tests/test_angular_reach.py)

## What the model assumes

Sparse observations across a wide angle could follow fast thinning and poor preservation. They could also follow a lack of access. The [previous experiment](../../src/empirical_isopach/models/sparse-flank.md) penalized thickness on sparsely sampled flanks and lost a cluster near Nola. Here the prior shortens the **distance scale** for regional transport and residual covariance together. This allows the evidence to change the fitted shape. It cannot identify why a site was visited or whether someone would have detected a bed.

1. Undo the axial stretch of the equal-area chart. Sort noncentral training bearings clockwise from north and coalesce neighbours within $10^{-10}$ radians around the circle. Include bounds. Require four distinct bearings. Ignore radial extent, repeated transects on the same ray and the thickness values in this step.
2. Consider arcs between successive rays and arcs spanning one intermediate ray. For width $L>120°$ set $u=\min(1,L/120°-1)$ and $w=u^2(3-2u)$. With one interior ray at fractional position $f$, multiply $w$ by $2f(1-f)$. Its largest possible weight is half. A ray near an edge adds little to the adjacent empty arc. Several distinct nearby bearings can still break up a sparse sector.
3. For each arc with midpoint $m$, use $b(\theta)=w\exp[\log(2)(\cos(\theta-m)-1)/(1-\cos(L/3))]$ with angles converted to radians. The kernel falls to half height at $L/3$. Combine overlaps as $g=1-\prod(1-b)$. With no eligible arc or too few rays use the original wrapped fit exactly.
4. At physical chart radius $r$ in km and Earth rim $R$, replace the radius in the [regional mean and basis](../../src/empirical_isopach/models/wrapped_angular/geometry.py) by

$$
d=1+g(\theta)\frac{r^2}{r^2+3^2},\qquad
r'=\frac{d r}{\sqrt{1+(d^2-1)(r/R)^2}} .
$$

This stretches radial distance by at most a factor of two. Angular effects fade at the vent and antipode. The derivative along a ray has positive numerator $d+r(\partial d/\partial r)(1-r^2/R^2)$, preserving order. The transformed basis still defines a positive semidefinite covariance. The smooth kernels extend beyond the gap. Even a well-sampled bearing can change, and thickness can increase after refitting.

Apply the same transform in estimation and prediction. Keep local bed covariance, support calculations, likelihood, map coordinates and area elements in physical space. No Jacobian multiplies thickness. Fit minima at their reported values, score them as exceedances and retain upper limits and intervals as events. The model adds no observations. An active fit cannot be written as a released wrapped packet.

## Development design

The rule above, thresholds, transition scale and benchmark criteria were fixed before fitting. These choices are hypotheses. Use the [38 fitting editions](https://github.com/siyulai21/tephra-fallout-isopachs/tree/be82d240dc3fac77fa7a2df115c508822a85ca58) including 68-site Tambora and St Vincent. These are familiar surveys. Vesuvius motivated the test. There is no independent field validation here.

- Refit both models on each signed training complement. Require a lower geographic measured log loss without worse directional prediction or calibration. Keep numerical warnings. Give each eligible fold equal weight within each eruption, then each eligible eruption equal weight, separately by evidence type and design.
- Give [geological review](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs) equal weight. Check the union of displayed levels on matching frames at all three scales, the peak and the full grid. Require a turn toward the eastern stations at Vesuvius without losing support at 4, 8 or 16 cm. Check omission of T97, T11bis and Monticchio. Test angular against radial truncation and thin against thick anchors. Material failure on hidden lobes or in the field rules out adoption.

## Vesuvius, December 1631

![Matched Vesuvius median contours at full, intermediate and proximal scales. The lower 16 cm comparison line contains no station.](vesuvius-angular-reach.png)

The 4 and 8 cm lines turn eastward but still form a broad southeast fan. The smooth, rounded core stays near the vent. The 16 cm line is shown for comparison beyond the candidate's qualified range of 4–8 cm. T56 measures 25 cm and falls outside it. T11bis measures 14 cm against a candidate median of 6.57 cm. Both models miss T11bis, T7 and Nola Vertice 118 at 8 cm. Thin ash to the west is plausible. [Stratigraphy and historical accounts](../../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout) allow directions to change during the sequence.

| Level | Longest radius, km at bearing | East, km | South, km | West, km | Missed readings at or above level |
|---|---|---:|---:|---:|---:|
| 4 cm | 59.4 at 133.5° → 55.7 at 117° | 50.1 → 50.4 | 54.1 → 39.9 | 34.7 → 24.1 | 0 → 0 of 61 |
| 8 cm | 32.5 at 127.5° → 31.1 at 117° | 27.4 → 27.6 | 28.8 → 22.2 | 18.4 → 13.0 | 3 → 3 of 41 |
| 16 cm | 10.1 at 124.5° → 9.2 at 120° | 8.6 → 8.2 | 8.5 → 6.5 | 6.0 → 4.6 | 16 → 17 of 17 |

Arrows go from published wrapped to angular reach. The grid has 193 radii and 240 bearings. Omitting T97 (10 cm minimum), T11bis (14 cm) or the tentative Monticchio bed (1 cm) in separate candidate fits gives southern 4 cm reaches of 43.7, 31.4 and 37.9 km. Corresponding withheld bed medians are 17.9, 5.04 and 0.36 cm. With the lake withheld the eastern reach falls to 40.2 km. The inferred direction depends on individual sections.

On the 22 measured beds the geographic log loss improves slightly (1.0546 → 1.0515) and nominal 50% coverage moves from 67.9% to 62.9%. Loss rises for each of the three populated quadrants (mean 1.2645 → 1.2688) and for the eight distal measurements (1.4859 → 1.4896). Minimum loss changes from 0.862 to 0.860 geographically and from 0.967 to 0.991 by quadrant. Both fits cover every withheld measured bed at 95% in each design. High coverage coexists with poor geometry.

**Exploratory volume checks (km³).** Integrating the median grids over physical area gives 1.111 → 0.794. The unsampled 213.94° sector clockwise from T97 to Pila13 accounts for 0.711 → 0.407 (64% → 51%). Five ranks bracketed by stations at 6.73–13.45 cm give exponential 0.790 → 0.594 and Weibull 0.786 → 0.559. The Earth-limited power law gives 650 → 581. Reject that extrapolation. The narrow thickness band cannot constrain the tail.

The candidate's coherent regional draws give 2.5%, 50% and 97.5% quantiles of 0.279, 1.54 and 642 km³. Despite passing the numerical refinement test, 5 of 32,768 exceed a million km³ (published run 62). These tails are physically implausible. The median of integrated draws differs from the integral of the median map. Neither the draw interval nor the reduction in gap volume establishes accuracy.

[Terrain credits and redistribution terms](../../src/empirical_isopach/assets/relief/README.md) · [GSHHG shorelines](../../src/empirical_isopach/assets/shorelines/README.md)

## Hiding known fallout

Repeat the [known-deposit design](../../src/empirical_isopach/models/sparse-flank.md#known-deposits-and-missing-sectors) with [layout](../../benchmarks/wrapped_angular/calibration_design.py) seed 72437. Use the first five rings, 60 measured log thicknesses with the supplied scatter, the single pulse, the same pulse with zero concentration, and the sum of turning pulses. Relative to the layout rotation, centre the test sector at 0° (30° for the fork). For each width 90°, 150° and 210° remove stations centred there, 90° clockwise from there or on the opposite side. In the opposite case retain the central nominal spoke on rings two and four, including its angular jitter. Also run each complete design. Add the supplied scatter once with zero additional log standard deviation. Use accelerated numerics and latent medians (`noise=False`).

Evaluate the median at 10° intervals inside each removed sector, with four equally spaced midpoints in squared radius per annulus bounded by 0, 5, 10, 20, 40, 80, 160, 320 and 480 km. At 1 through 1,024 cm by doubling, count a miss when the true latent field reaches a level but the median does not. Excess is the converse. Each probe counts at each level. MAE is mean absolute error in natural-log cm over the probe locations. These decisions are correlated and give each annulus equal weight.

| 210° deletion | True inclusions | Misses | Excess | MAE |
|---|---:|---:|---:|---:|
| Single, main axis | 3,568 | 959 → 1,230 | 3 → 0 | 1.561 → 1.951 |
| Fork, main sector | 3,914 | 1,304 → 1,587 | 32 → 22 | 1.837 → 2.417 |
| Circular, same sector as single | 3,696 | 0 → 34 | 400 → 126 | 1.529 → 1.071 |
| Single, crosswind | 2,694 | 146 → 334 | 176 → 109 | 1.191 → 1.306 |
| Fork, crosswise | 2,817 | 1,222 → 1,402 | 47 → 34 | 3.243 → 4.083 |
| Circular, rotated | 3,696 | 3 → 208 | 189 → 44 | 1.196 → 1.023 |
| Single, opposite with two retained | 1,670 | 32 → 32 | 230 → 230 | 1.800 → 1.798 |
| Fork, opposite with two retained | 2,257 | 575 → 575 | 200 → 200 | 1.852 → 1.858 |
| Circular, opposite with two retained | 3,696 | 21 → 21 | 755 → 753 | 1.946 → 1.945 |

All 60 numerical checks passed. Full angular surveys cut off after five rings, 90° deletions and 150° opposite deletions with two retained stations all return the parent. In a 150° single-lobe deletion MAE improves from 1.104 to 1.077 while misses rise from 137 to 176. Even the circular field can gain in log accuracy while losing more contour inclusions. One noise realization supplies counterexamples, without estimating their frequency.

**Sensitivity to almost coincident bearings.** In a follow-up geometry check the two retained observations in the single 210° opposite deletion sit at 185.71° and 189.59° relative to the rotation. At 180° the model maps 100 km to 100.07 km. Put both on the nominal 180° ray at their original radii and it maps 100 km to 148.11 km. The approximation of an isolated transect by one distinct ray is fragile. These are transformed distances only. No fit was selected using this contrast.

The [fixed-location test](../../tests/test_angular_reach.py) changes only two readings at 5 and 15 km in the same sparse direction. Changing them from 6 and 2 cm to 180 and 60 cm moves the intervening median from below to above 20 cm. The likelihood can respond to a thin flank. The bearing pattern alone provides little information on which flank to shorten.

## Reading the maps

**Geological decision — decline replacement.** At Vesuvius the contours contract smoothly in the south while the innermost line still misses thick eastern sites. Tight proximal contours can hide an extreme central estimate.

Review the full, intermediate and proximal views together. Each row covers the intervening doubling levels as well as the endpoints. Distances are equal-area chart km. The [review tool](../../src/empirical_isopach/models/README.md#run-a-comparison) checks readings outside the frames and records all displayed levels, bearings, peak and station conflicts. A tip is the longest radius at that level. An empty bearing never counts as a negative observation.

| Changed survey | cm | Principal comparison and unresolved risk |
|---|---:|---|
| Vesuvius 1631 | 4–16 | Contraction in the south and west across all levels costs the only station in the rounded 16 cm core. See the paired plate above. |
| Aso-4 | 1–64 | Broad eastern lobe and rounded southern shoulder barely change. The grid maximum stays 58 km from the vent. Only three stations enter the close-up. |
| B-Tm | 1–512 | Tight western packing opens into a long eastward lobe, bending south near the vent. The 1 cm tip stays near 1,651 km. Four qualifying readings remain outside. |
| Calbuco | 1–64 | Smooth northeast fan shortens at 1 cm but still misses 15 of 70 qualifying readings. Vent peak rises from 207 to 272 cm without a 64 cm measured or minimum anchor. |
| Cordón Caulle | 1–32 | The southeast taper survives. The 1 cm tip grows 143 → 145 km. The compact inner line misses three of five. Both fits miss the outer enclosure target here and at Calbuco. |
| Fuji | 1–64 | Thin eastward tongue shortens 104 → 99 km. Tightly bunched western lines hide a vent peak of 213 → 279 **metres**. No measured bed reaches 64 cm. Reject that proximal extrapolation. |
| Hudson | 4–32 | Rounded parallel ovals contract northwest and retain the southeast tip. The vent peak rises 16 → 22 m with the nearest section 36 km away. |
| Hunga | 1–2 | Two nearly circular offshore rings scarcely reflect the thick southern cluster. Peak offset falls 12.5 → 8.0 km but the nearest site is still over 50 km from it. |
| Kikai-Akahoya | 2–128 | Pinched 128 cm bridge links the proximal and eastern clusters. Broad offshore fan and 210 km outer tip persist. |
| Pollena | 4–128 | Northeast lobe survives. The southwest return contracts and the southern edge flattens. One thick observation anchors the small 128 cm footprint. |
| Taupō | 1–8 | North–south waist and tight western spacing persist. The rounded 8 cm core spans the lake. Many eastern sites fall outside 1 cm and the enclosure target fails. |
| Veiðivötn | 1–256 | Broad northern to northeast sweep with almost unchanged inner rings. Only one qualifying reading supports the compact 256 cm end. |
| Enco | 8–64 | Northwest shoulder draws in, southeast tip shortens 56 → 53 km. Five of nine qualifying readings still fall outside the 64 cm line. |
| Huilo | 16–512 | Closely spaced western arcs widen eastward. The rounded 512 cm core has only one qualifying reading. The vent peak rises 12 → 13 m. |
| Pirehueico | 16–128 | Long eastward tongue shortens 97 → 92 km. The 128 cm line extends east from a crowded western stack, still missing one in six. |
| Mount St Helens | 1–4 | The 1 cm northeast tongue grows by 1 km yet misses 40 of 104 qualifying readings. Both small, almost circular 4 cm cores miss all 30 qualifying readings. Outer enclosure fails. |
| St Vincent | 1–16 | Smooth offshore ovals change very little at any scale. The 1 cm tip remains at 73.5° despite the loss of predictive coverage when a quadrant is hidden. |
| El Reventador | 1–2 | The westward oval lengthens. The 2 cm line gains a station and qualifies for display but still misses eight of nine. The 1 cm line fails enclosure. |
| Sakurajima Bunmei | 4–256 | Smooth turn from northeast to east-northeast. The small 256 cm ring newly encloses a station yet misses all 12 readings at or above 256 cm in both fits. |
| Sakurajima An-ei | 4–128 | The round 128 cm core misses five of eleven. Both maps widen smoothly eastward to a 45 km outer tip. |
| Neltume | 8–256 | The narrow northward plume keeps its outer tip. Slightly wider inner reach reduces misses at 256 cm from three to one of nine. Quadrant prediction deteriorates. |

Across these 21 pairs, 115 common levels per model show no radial re-entry above threshold along the sampled rays. No obvious detached patch or oscillatory edge stands out. This check can miss small features between rays. Five cases fail 90% enclosure at the 1 cm floor in both models. Count a site at each relevant level, even outside a frame. Missed measurements and minima fall 627 → 623, thinner measured beds inside rise 286 → 287 and upper-limit or interval conflicts stay at 65. These correlated, in-sample counts cannot establish predictive skill.

**Volume sensitivity.** The median absolute percentage change in grid-integrated volume is 1.04%. Changes range from −28.5% at Vesuvius to +9.3% at Fuji. Largest-gap volume decreases in 16 pairs, but at Fuji it rises 0.078 → 0.097 km³. At Enco direct volume falls 1.069 → 0.851 km³ despite worse measured prediction across all three designs. The [published warning about unstable volume draws](../../eruptions/mocho-enco/README.md#volumes-and-geographic-prediction) still applies.

Recomputing the three thickness–area laws on each map's principal ranks gives 20 pairs. Hunga has no qualifying band. Median absolute percentage changes are 0.98% for exponential, 2.65% for power and 1.23% for Weibull. Five paired bands change limits, so these differences include rank selection. At Fuji the Weibull volume rises 0.230 → 0.539 km³. None of these extrapolations supplies a new field observation or a replacement estimate. The coarsened-grid check changes direct integrals by less than 0.57% in all pairs.

**The other 17 full surveys use the original fit exactly.** Review of the 51 original panels and their signed grids covered 110 doubling levels. Absence of a change here does not establish geological adequacy.

- At Tajogaite the largest gap is only 13.3°. Shoreline truncation leaves angular coverage intact. The smooth southwest fan and small 32 cm core remain, with 41 of 44 qualifying readings outside the latter. At Aira the 4 cm fan still reaches 248 km offshore toward 105°. The 2 cm measurement 32 km west-northwest of the vent still maps to 2.92 cm. At Tambora the broad westward lobe still falls below 29 of 55 minima.
- Tight inner rings exclude many qualifying readings at Minoan (17 of 27 at 128 cm), Ilopango (18 of 21 at 128 cm), Shikotsu (42 of 69 at 256 cm) and Pinatubo C (26 of 91 at 8 cm). The rounded cores at Mazama, Askja and YTT sit inside broad fans. At YTT no observation reaches the displayed 256 cm.
- Check rigid ovals at Satsuma and Tōya, the southeast cluster outside Laacher See's main fan, the Campanian waist and southwest return, El Chichón's abrupt turn to the southwest at 1 cm, Aniakchak's long northern reach and Novarupta's northwest shoulder. Their persistence shows the limit of an angular rule when the problem is distance or proximal shape.

## Prediction across the catalogue

**Decline adoption on prediction as well.** Geographic measured loss rises in 19 of 38 eruptions and falls in 18. Quadrant loss rises in 21 of 37 eligible eruptions and falls in 14. Absolute differences below $10^{-8}$ count as ties. Hudson lacks an eligible measured quadrant score. The distal mean improves, but this reverses in an exploratory check removing El Reventador (1.680 → 1.685). There, distal measured loss drops from 5.582 to 4.245 while both fits cover just two of fourteen measured beds at 95%.

| Holdout | Folds | Measured log loss | 50% coverage | 95% coverage | Minimum loss | Upper loss | Interval loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geographic | 152 | 1.3572 → 1.3625 | 49.87 → 49.94% | 91.65 → 91.63% | 1.613 → 1.576 | 0.919 → 0.893 | 2.818 → 2.812 |
| Quadrants | 130 | 1.8269 → 1.8767 | 42.64 → 42.47% | 89.36 → 89.12% | 1.395 → 1.424 | 0.648 → 0.607 | 2.949 → 2.980 |
| Distal | 38 | 1.7825 → 1.7521 | 43.18 → 42.72% | 83.54 → 83.00% | 2.185 → 2.166 | 0.690 → 0.722 | 2.732 → 2.603 |

Loss is negative log predictive density in log cm for measurements or negative log probability for each event type. Lower is better. Coverage uses measured beds only. Eligible eruption counts for measurements, minima, upper limits and intervals are 38/32/21/29 geographically, 37/32/21/28 by quadrant and 38/17/16/23 distally. Geographic tests cover 3,275 measurements, 821 minima, 262 upper limits and 340 intervals. Holdout designs reuse sites. All 640 fit checks passed. The 303 wrapped folds on unchanged editions reproduce the [previous scores](../../comparisons/model-holdouts.csv) at stored precision.

**What activates the rule?** Recompute `AngularReach.from_training` for each training complement and its full survey at the vent latitude. Restricting the same averaging rule to activated folds gives measured losses of 1.499 → 1.504 (107 geographic), 1.838 → 1.894 (99 quadrant) and 1.818 → 1.763 (21 distal). All scores in the 93 inactive pairs match exactly.

- In 23 geographic and 38 quadrant folds the deletion itself activates the rule. Across these folds measured loss changes 1.789 → 1.790 geographically and 1.719 → 1.768 by quadrant. Those complete surveys use the unchanged parent. None of the distal deletions activates an otherwise inactive survey.
- Among surveys where the rule already applies with all sites, quadrant loss still rises 1.978 → 2.039. St Vincent's nominal 95% quadrant coverage falls 97.2% → 80.6% even though the full outlines barely move. At Mount St Helens geographic loss falls 2.500 → 2.373 but quadrant loss rises 3.012 → 3.342. Angular gaps introduced by evaluation explain only part of the problem.

## Reproduce the comparison

Use the checkout containing this page with the fitting editions above. Install the package, use one BLAS and OpenMP thread per process and choose fresh output paths. The [benchmark](../../src/empirical_isopach/models/benchmark.py) verifies the reference input and ordered split identities before refitting. The released command for a principal fit is unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tephra-isopachs benchmark --model wrapped-angular-covariance --model angular-reach \
  --reference eruptions --output reach.csv
tephra-isopachs review vesuvius-1631 --model angular-reach --numerics accelerated \
  --reference eruptions --output reach-maps
```

For each slug use `models.review.pair` for the two physical grids. Compute [contour areas](../../src/empirical_isopach/thickness_area/contours.py) with `rank_table` and refit the principal band with `fit_band`, testing `survey-majority` then `site-brackets-only`. For the Vesuvius tail check use `RegionalField.from_fit`, `Deposit(regional, None, regional.coherent())` and [joint_volumes](../../src/empirical_isopach/models/wrapped_angular/integrate.py) with standard settings. For the three influence tests omit CSV row 21, 9 or 74 respectively (header is row 1), then recompute the prior, posterior and withheld bed distribution including noise. These diagnostic refits and grids remain separate from released packets.

**Next test.** Replace the distinction between exact and nearly repeated rays with a continuous measure of survey coverage. Require evidence on thickness at comparable radii or on search opportunity before using it to shorten a flank. Retest concealed lobes, positional uncertainty and coastline truncation on new layouts. Retain unsampled sectors as uncertain until field evidence distinguishes access from rapid thinning.
