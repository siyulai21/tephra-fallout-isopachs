# Directional thinning across gaps in a fallout survey

**Keep this model experimental.** It turns the main Vesuvius 1631 lobe east. The change of direction survives when the angular adjustment is switched off. The adjustment mostly shortens the opposite flank. On 38 surveys, prediction deteriorates in all three designs against the released reconstruction. Radial monotonicity also removes a well documented secondary thickening at Mount St. Helens. Both adoption tests fail. Keep the published maps, estimates and warnings.

[Implementation](../../src/empirical_isopach/models/directional.py) · [Numerical tests](../../tests/test_directional.py) · [Paired scores](../../comparisons/directional-thinning.csv) · [Frozen wrapped scores](../../comparisons/angular-reach.csv) · [Previous GP](log-radius-gp.md)

## Which change turns Vesuvius east?

![The released 4 cm contour reaches south across the bay. Below, the directional contours extend east and pinch in along the northern flank. The intermediate and proximal panels show support lost at 8 and 32 cm.](vesuvius-directional-thinning.png)

**Diagnostic only.** The lower row follows the thick eastern sections better at 16 cm. A northwest shoulder persists near Pila13. The inward bend at 8 cm cuts through the northern stations and the new 32 cm loop contains two thinner measurements while missing all seven qualifying records. The predicted maximum of 61 cm is at the vent, 5.6 km from the nearest station. The far eastern 1 cm lake bed lies outside the frames.

Read triples throughout as released wrapped → directional with no gap adjustment (neutral) → directional with adjustment. Bearings run clockwise from north in the equal-area chart. Radii are km. Misses count measurements and reported minima at or above each threshold that fall outside that contour.

| cm | Longest ray in degrees | East radius | South radius | West radius | Misses |
|---|---|---|---|---|---|
| 4 | 133.5 → 91.5 → 91.5 | 50.1 → 42.8 → 42.9 | 54.1 → 21.9 → 11.8 | 34.7 → 24.5 → 11.0 | 0 → 0 → 0 of 61 |
| 8 | 127.5 → 93 → 93 | 27.4 → 28.6 → 28.7 | 28.8 → 16.1 → 8.7 | 18.4 → 18.2 → 8.1 | 3 → 18 → 18 of 41 |
| 16 | 124.5 → 94.5 → 94.5 | 8.6 → 18.6 → 18.7 | 8.5 → 11.3 → 6.1 | 6.0 → 12.8 → 5.7 | 16 → 5 → 5 of 17 |

Nine of the 18 misses at 8 cm are measurements. All five misses at 16 cm are minima. Geographic measured loss is 1.055 → 1.093 → 1.090, quadrant loss 1.265 → 1.216 → 1.226 and distal 95% coverage 100 → 75 → 75%. No holdout directly tests the 213.94° gap clockwise from T97 to Pila13. Its contribution to the median integral falls from 64.0 to 45.5 to 24.1%. The [field audit](../../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout) distinguishes the missing observations from inspected absences. Neither the plume history nor the wind follows uniquely from this geometry.

In exploratory refits, omitting T97, Pila13, T11bis or tentative Monticchio separately leaves southern 4 cm radii of 10.5, 10.1, 11.5 and 10.8 km with adjustment. Their withheld medians are 13.2, 7.5, 3.6 and 0.24 cm against ≥10, ≥62, 14 and 1 cm. Without Monticchio the eastern radius falls to 35.3 km. Omitting all three adjacent Nola Croce S6 rows together leaves both radii within 0.1 km. The Pila13 miss is especially consequential for the inner shoulder.

[Station sources, conversions and plotting inputs](../../data/audits/vesuvius-1631/README.md) include Di Vito et al. (2024), [Zenodo 10814860](https://doi.org/10.5281/zenodo.10814860), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Niihori et al. (2007) and d’Oliveira et al. (2026). [Terrain credits](../../src/empirical_isopach/assets/relief/README.md) · [GSHHG](../../src/empirical_isopach/assets/shorelines/README.md)

## Model and control

Can we fit turning contours while avoiding a [displaced peak in a gap](log-radius-gp.md#vesuvius-december-1631)? Undo axial stretch in the vent-centred equal-area chart. Write $r$ for radius in km, $R$ for the physical Earth rim, $\theta$ for bearing, $q=\log r-\tfrac12\log(1-r^2/R^2)$ and $d=\log 2.5$. For natural log thickness in cm use

$$
f(r,\theta)=B-2.75d\sum_{j=0}^{9}\operatorname{expit}
\left(2[q-H-jd-u_j(\theta)+g(\theta)\log F]\right).
$$

Take independent $B\sim N(\log 100,2.5^2)$ and $H\sim N(\log 8,2.1^2)$. The zero-mean Gaussian shifts have covariance $0.8^2(0.65)^{|j-k|}K(a-b)$ at steps $j,k$ and angles $a,b$, with $K(t)=\cos^{12}(t/2)$. Each step contributes part of the total decline. Shared shifts bend successive contours together. Every interior derivative with respect to $q$ is negative. Thus all attained intermediate levels enclose the vent and each ray crosses once. The common antipodal thickness is the vent thickness times $2.5^{-27.5}$. This fixed range and the imposed vent maximum are assumptions.

For each training complement, remove a 45° neighbourhood around every usable bearing from the circle. Convolve the indicator of the remaining arcs with $K$ and divide by its integral. This gives $g$ between zero and one. Use zero adjustment when there are no bearings. Integrate exactly using the six Fourier harmonics and constant, including across north. No site density weights, pseudo-observations or offshore zeroes enter. A training gap must exceed 90° to activate the rule. Duplicating bearings or changing radii alone leaves it unchanged.

Set $F=3$ for the proposal or $1$ for neutral. This multiplies prior transition scales in $\exp(q)$ by $F^{-g}$. At Vesuvius the uncovered arc runs from 170.62° to 294.57°. The shortest multiplier is 0.352 at 232.60°. Smoothing extends to the observed edges where the multiplier is 0.916. Since $g$ lies in the same Fourier span as the fitted shifts, the adjustment changes the prior. It cannot identify wind or distinguish failed preservation from an unvisited sector.

Use [reported minima as points](reported-minimum-fitting.md), Gaussian log errors and normal event probabilities for upper and interval observations. Add known log variance once. For each independent scatter in 0.25, 0.4, 0.63, 1, 1.6, minimize negative log likelihood plus half the squared norm in standard normal coordinates. Start L-BFGS-B at scales 1, 8 and 64 km with other coordinates at prior means. An initial 1,000-iteration run exhausted all starts at 0.25 for Tajogaite and stopped on a fold. Increase the budget to 4,000 iterations and 45 correction pairs for both variants. Keep the best converged mode per scatter and flag any failed start.

Select the smallest penalized objective plus $\frac12\log\det P$, where $P=I+J^\top WJ$, $J$ is the fitted Jacobian and $W$ is diagonal likelihood loss curvature. Use the local Gaussian approximation with covariance $P^{-1}$ and the prediction Jacobian. Add scatter and observation error for bed prediction only. Ignore uncertainty in scatter selection and competing modes.

**Approximation warning.** An isolated 100 cm upper bound at the vent, with zero reported error, has probability 0.5 by symmetry under every scatter. The approximate evidence gives 0.372, 0.406, 0.440, 0.468 and 0.488. At 0.25 the latent mean shifts by −0.595 log units versus −1.985 exactly. Convergence alone cannot justify confidence near isolated limits.

## Predictive test

Freeze the model, neutral control, simulation and adoption criteria before fitting. Use the [38 survey editions at dad5e2f4](https://github.com/siyulai21/tephra-fallout-isopachs/tree/dad5e2f4c773d716503a0e91da8c8b3ea2269581). Refit each variant on each training complement. Pair with the frozen wrapped and log-radius GP tables by input and ordered split hashes, eruption, design, fold, sizes and evidence counts. All 320 sets of folds match. Every numerical check on those folds passes. The 10,461 forecasts per model reuse stations. This is development evidence on familiar surveys.

**Fail predictive review.** Require lower geographic measured loss with no deterioration in directional transfer or calibration. Average negative log scores within populated folds, then folds within eruptions, then eligible eruptions equally. Smaller is better. Minima score as exceedances and coverage uses measurements only. The numbers of eligible eruptions for measured, minimum, upper and interval scores are 38/32/21/29 geographically, 37/32/21/28 by quadrant and 38/17/16/23 distally.

| Test | Measured | Minimum | Upper | Interval | Central 50% | Central 95% |
|---|---|---|---|---|---|---|
| Geographic | 1.357 → 1.510 → 1.500 | 1.613 → 1.796 → 1.857 | 0.919 → 0.940 → 0.818 | 2.818 → 2.981 → 2.986 | 49.9 → 48.5 → 48.0% | 91.7 → 89.2 → 89.7% |
| Quadrants | 1.827 → 2.035 → 2.059 | 1.395 → 1.924 → 2.249 | 0.648 → 0.577 → 0.407 | 2.949 → 3.246 → 3.330 | 42.6 → 42.1 → 46.5% | 89.4 → 87.3 → 87.7% |
| Distal quarter | 1.783 → 1.965 → 1.963 | 2.185 → 2.502 → 2.498 | 0.690 → 0.670 → 0.667 | 2.732 → 2.917 → 2.938 | 43.2 → 37.6 → 37.6% | 83.5 → 79.7 → 79.7% |

Against wrapped, measured loss improves for just 9/38, 9/37 and 13/38 eruptions respectively. Geographic differences range from −0.713 at Mount St. Helens to +0.777 at Hudson. The earlier GP gives 1.300, 1.680 and 1.598 but fails a separate geological test.

The gap adjustment activates on 105/152 geographic folds, all 130 quadrants and 20/38 distal folds. The other 65 pairs agree exactly. Geographic gains against neutral split 19 to 19. Remove Cordón Caulle and mean loss rises by 0.001 instead of falling by 0.011. For that same case quadrant loss rises by 0.685 with adjustment. A withheld sector can create the very signal under test. Upper-limit gains coexist with more costly misses of minima.

## Known deposits and sparse flanks

Repeat the [33 synthetic designs](log-radius-gp.md#known-deposits) on the same [five rings, three fields, sectors and probes](angular-reach.md#hiding-known-fallout), seed 72437. Reuse the wrapped baseline. Both new variants pass all 33 numerical checks. Counts refer to correlated probe and doubling-threshold pairs. Average absolute natural-log error over probes and then equally over scenarios in each row.

| Survey | True inclusions | Misses | False inclusions | Mean absolute log error |
|---|---:|---|---|---|
| All stations | 16,142 | 287 → 585 → 585 | 1,599 → 1,191 → 1,191 | 1.117 → 1.253 → 1.253 |
| Hidden main sector | 25,099 | 3,056 → 6,583 → 9,040 | 1,463 → 626 → 249 | 1.381 → 1.839 → 2.310 |
| Hidden cross sector | 19,389 | 1,870 → 1,737 → 3,700 | 1,218 → 3,079 → 1,748 | 1.370 → 1.749 → 1.821 |
| Opposite, two sites retained | 15,358 | 963 → 836 → 966 | 2,195 → 2,816 → 2,462 | 1.526 → 1.921 → 1.885 |
| Radial truncation | 16,142 | 1,559 → 2,023 → 2,023 | 934 → 487 → 487 | 1.358 → 1.601 → 1.601 |

**A thin bed is more informative than a gap.** In an exploratory contrast use vent latitude zero and five bearings from 30° to 150° by 30°. At each bearing place synthetic measurements of 64, 8 and 0.5 cm at 5, 20 and 80 km, with no added noise or reported error. Refit with one western measurement at 20 km. With no western site, the 4 cm western radius is 31.4 km neutral and 11.4 adjusted. For western readings of 0.5, 8 or 32 cm it becomes 9.6, 26.7 or 49.7 km neutral and 9.5, 26.6 or 49.2 adjusted. The adjusted eastern radius stays between 28.6 and 28.9 km. Even a single matched observation can reverse the inference. Unknown search effort makes a strong prior risky.

## Geological test

**Fail geological review.** Compare all 243 shared eruption–level combinations on full, intermediate and proximal plates with the same observations. Include the union of the display ranges and trace the grids beyond the close-ups. Check the neutral field separately wherever it changes. All attained levels close inside the full frames. Across 20 active surveys the adjustment reduces both total volume and volume in the widest gap relative to neutral. The other 18 pairs have identical grids.

The proposed median removes all four instances of radial re-entry in the displayed wrapped levels, but 14 levels are absent versus six for wrapped. Only 26 of 38 maps meet the 90% enclosure target versus 28 for wrapped. Misses fall from 1,718 to 1,367 to 1,369, thinner measurements inside from 704 to 630 to 632 and limit or interval conflicts from 170 to 151 to 151. These are repeated in-sample classifications. The smoother geometry can discard a supported peak.

- **Mount St. Helens.** In the [206-site edition](../../data/audits/mount-st-helens-1980/reinspection/README.md), DZ20_14 at 137.4 km and JD11 at 311.5 km differ by only 0.035° in bearing. The measured bed thickens from 0.85 to 7 cm. The adjusted fit gives 2.59 then 0.82. WH10 and CAREY50 near 68° corroborate the reversal with 0.70 then 3.50 cm. Their fitted values are 1.96 and 0.83. The longer 1–2 cm lobe bridges thin transects yet misses the [distal maximum](../../data/audits/mount-st-helens-1980/README.md#positions-and-spatial-support). The 3.98 cm peak misses all 30 beds at or above 4 cm. Geographic loss improves from 2.500 to 1.787 but distal 95% coverage reaches only 51.9%.
- **Tajogaite and Aira.** Maximum gaps of 13.3° and 38.8° leave both complete surveys unadjusted. The first case illustrates shoreline truncation. At Tajogaite the 1 cm southern radius contracts from 16.6 to 12.3 km and misses rise from 7 to 18 of 252. The bent 4–64 cm core follows the southwest trend, without the previous GP's detached island. Distal coverage at 95% falls from 97.2 to 66.2%. At Aira the west 4 cm radius changes little, from 31.0 to 30.4 km, while the broad offshore east-southeast tip grows from 248 to 306 km. The vent-centred 512 cm line misses 16 of 25 qualifying readings. Bearings alone do not resolve extrapolation at distance.
- **Tambora.** The east side pinches in at every displayed level. The eastern 2 cm radius shrinks from 260 to 68 km while the northern and southern 16 cm radii expand from 27 and 19 km to 101 and 95 km. This abrupt change around the proximal sites leaves two qualifying readings outside 2 cm. The adjustment is inactive on the complete survey and distal fold. Geographic loss rises from 1.310 to 1.379 and distal loss from 3.837 to 5.758. Nominal 95% coverage falls from six to zero of twelve distal measurements. Keep the [phase and preservation qualifications](../../data/audits/tambora-1815/sequence/README.md).

The remaining judgments use cm unless stated otherwise. Each range includes missing levels. A provisional outer reach needs observations on the indicated flank before it can be trusted.

| Survey | Range | Geological judgment |
|---|---:|---|
| Aniakchak T1 | 1–128 | The northward core reaches site 45 at 148 against 164. The 1 cm line loses site 51. Disturbed crater exposures give no reliable limit on the 262 cm peak. |
| Askja D | 1–256 | The 1 cm line extends 151 km east. A 16 cm spur runs 6.4 km south through an 88° gap. All six thick beds lie outside 256 cm. |
| Aso-4 | 1–64 | KH76-2-7 supports the southeast lobe. The tip turns northeast at 2 cm and reaches 4,904 km at 1 cm. The 15 cm beds at AS09 and AS11 map near 2.9. |
| B-Tm | 1–512 | The southwest reach contracts under adjustment but still exceeds wrapped. The 189 cm peak erases the thick rim despite ≥1,200 and ≥1,500 cm. |
| Calbuco | 1–64 | The northeast 32 cm core persists. Southwest spread shrinks, yet all four minima at or above 1 cm are missed, including Cz.9, ≥3 at 202 km. |
| Campanian | 2–512 | Distal beds support northeast transport. The 51 cm peak loses San Martino's ≥2,000. The north flank gives 22 against the PRAD-1653 upper limit of 10. |
| Cordón Caulle | 1–64 | Southeast 16 cm misses fall from nine to three of 17. The west spur retreats. PC-038 at ≥3 lies just outside 1 cm. |
| El Chichón B | 1–4 | All 16 qualifying beds lie inside 4 cm. A 7 cm section supports the southwest turn locally. The gap from 6 to 76 km leaves the long southwest lobe uncertain. |
| Fuji A | 1–64 | The adjustment reduces spread into the 278° gap. The eastern 1 cm reach also contracts against wrapped, leaving Fujisawa's 2 cm at 0.90. |
| Hudson II | 4–32 | The southeast 32 cm line reaches all seven thick beds. The 8 cm line misses 44 of 53, with thinner sites interspersed. Perito Moreno's 3–4 maps to 1.46. |
| Hunga | 1–2 | The 1 cm tip turns south to 176°. Both variants newly miss ten Tongatapu beds at 2 cm. The 24 cm peak is 57 km from the nearest observation. |
| Ilopango TBJ | 4–128 | The 128 cm line recovers ten minima, but the southern 32 cm tongue continues offshore to 92 km. Misses at 8 cm double to six. |
| Kikai–Akahoya | 2–128 | The northeast 32 cm expansion cuts misses from 27 to eight. The 2 cm lobe continues to 218 km with little axial support. Nagahama 1 gives 85–115 against 47. |
| Laacher See | 1–256 | The northeast 256 cm tip reaches 32 km and overfills Niederbieber at 342 against 100–200. The 1 cm line misses 15 of 59. |
| Mazama | 1–1,024 | The indented core recovers all three ≥1,024 readings. The northeast 1 cm tip grows from 1,529 to 1,959 km with a pronounced eastern waist and a separate southeast shoulder. |
| Minoan | 1–128 | The southeast 128 cm line cuts misses from 17 to one. Farther out, 122 at TR172-1 and 196 at V10-50 map to 6 and 13. Check those contrasts before interpreting the 872 km eastern reach. |
| Mocho Enco | 8–128 | The west flank contracts. The 128 cm core includes only SD6-214, a 30 cm bed, and misses all four qualifying sites in both variants. |
| Mocho Huilo | 16–512 | The east to east-southeast lobe captures all 33 at 16. Three 300–330 cm beds fall outside 256 near a much thinner section. |
| Mocho Neltume | 8–256 | Northern thick beds better anchor 128 and 256. SD6-009's 300 still maps to 154. The 8 cm tip reaches 119 km against a 74 km survey. |
| Mocho Pirehueico | 16–128 | The west 16 cm bulge retreats. The shortened east 32 cm tip misses four beds of 40–80 at 48–56 km. |
| Novarupta | 1–1,024 | The 361 cm peak loses South Trident's 637. The southeast 16 cm tongue lengthens, yet all three 2 cm Brown Bear sites at 400–408 km now fall outside 2 cm. |
| Pinatubo Layer C | 1–16 | The connected 16 cm loop gains P7-093 but crosses 11 thinner beds. The shorter southwest reach leaves SO-132-29 at 2.34 against 5–5.2. |
| El Reventador | 1–2 | The westward 2 cm loop recovers all nine thick beds. Eight remain outside 1 cm. A single site in the first 20 km leaves the northeast contraction poorly constrained. |
| Sakurajima An-ei | 2–128 | The 2 cm tip retreats from 199 to 70 km. A southwest bulge persists beneath the eastern lobe. Misses at 16 fall from seven to two. At 128 they rise from five to seven. |
| Sakurajima Bunmei | 4–512 | Strongly indented inner loops capture northern sections but miss three of six at 512. The 32 cm misses fall from 19 to 11 despite severe contrasts across the bay. |
| Sakurajima Satsuma | 4–32 | Tanegashima supports south-southeast dispersal. All tips stay rigidly at 165°. A 45 cm peak loses 95 cm beds on opposite flanks. |
| Shikotsu-1 | 8–512 | The vent peak replaces an offset high. The 8 cm tip turns southeast and shortens from 1,060 to 806 km. MR99-K04 PC2's 28 maps to 7.33. |
| St Vincent | 1–16 | A northwest shoulder retreats. All ten qualifying sites fall inside 16 cm but the 27 cm maximum falls below southeastern subtotals of ≥35–38. |
| Taupō Rn-C | 1–8 | The western lake spur retreats. The 4 cm tip turns south. The 8 cm line reaches 10.4 km south yet misses the sole qualifying 8.4 cm bed at RNC-007. |
| Tōya | 2–32 | The southern 4 cm line gains both Onikobe sites. The 2 cm east-southeast shoulder lacks control. The expanded 32 cm loop encloses T005's 20 cm. |
| Veiðivötn | 1–256 | The thick lines turn east around one point on a long fissure. Kvísker's 10 lies outside 4 cm. The 1 cm line reaches 396 km northeast. The survey ends at 279 km. |
| Vesuvius Pollena | 4–128 | The southwest bulge retreats but Palma7 gives ≥115 against 23.4 on the northern shoulder. The 8 cm tip stops short of the outer 12 cm bed. |
| Youngest Toba Tuff | 1–256 | Northwest misses fall at 4 cm, yet Morgaon's 12 remains outside 2 cm. The 29 cm peak eliminates the inner four levels despite ≥250 at Haranggaol. |

## Sensitivity of bulk volume

**Exploratory medians only.** There are no coherent volume draws for this model. Its calibration and geology preclude replacement estimates. Whole-Earth integrals rise against wrapped in 17 surveys. Median absolute relative change is 15.2%, with extremes of −78.8% at Tajogaite and +52.9% at Mount St. Helens. Halving grid resolution changes the candidate integrals by at most 0.46%. Increasing from 193 × 240 to 385 × 480 at Vesuvius, Aira, Tajogaite, Mount St. Helens and Tambora changes them by less than 0.12%. Numerical stability leaves the extrapolation uncertainty unresolved.

In the [thickness–area comparison](wrapped-volume.md), 32 adjusted fits support a majority-of-perimeter band, five require the site-only screen and Hunga lacks an eligible band. Of the 37, 32 power laws diverge on an infinite plane. Weibull scales are unidentified at Aso-4, Calbuco, Mazama, Shikotsu and Veiðivötn. Do not treat finite Earth truncation as evidence for a tail.

**What does exponential continuation change?** Hold the mapped core fixed within each model and intersect the accepted quarter-octave ranks between wrapped and adjusted. Replace only the outside tail with a multi-segment exponential in square root of area. All volumes below are km³. Tambora uses seven common levels from 5.66 to 16 cm. Vesuvius uses five from 6.73 to 13.45 cm under the weaker site-only screen.

| Case | Model | Core | Direct tail | Exponential tail | Direct total | With exponential tail |
|---|---|---:|---:|---:|---:|---:|
| Tambora | Wrapped | 22.79 | 29.37 | 21.57 | 52.16 | 44.36 |
| Tambora | Adjusted | 19.67 | 30.40 | 17.36 | 50.07 | 37.03 |
| Vesuvius | Wrapped | 0.243 | 0.867 | 0.547 | 1.111 | 0.790 |
| Vesuvius | Adjusted | 0.131 | 0.285 | 0.074 | 0.416 | 0.205 |

The two Tambora fields have similar direct totals. Their exponential totals differ by 7.33 km³. The distal holdout failure above rules out using that agreement in direct volume as validation.

## Reproduce

From a checkout with the [project installed](../../src/empirical_isopach/models/README.md#run-a-comparison), use fresh destinations and a single numerical thread per process. The neutral control changes only the adjustment factor. The [snapshot test](../../tests/test_competing_models.py) checks all four models together.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
from functools import partial
from empirical_isopach.models import Model, directional, registry
from empirical_isopach.models.benchmark import benchmark

neutral = Model("directional-neutral", "No angular adjustment",
                partial(directional.fit, gap_factor=1.), directional.check)
print(benchmark([registry()[directional.FAMILY], neutral],
                "paired.csv", reference="eruptions"))
PY
tephra-isopachs review vesuvius-1631 --model directional-thinning \
  --reference eruptions --numerics accelerated --output reviews
```

Repeat the review with each registered slug. For the control use [review.pair](../../src/empirical_isopach/models/review.py) with `neutral` in place of the registered model. Compare grid crossings and station predictions on the shared doubling levels. For the volume checks follow the [same grid and rank procedure](log-radius-gp.md#reproduce) on each median field.

**Next test.** Allow localized radial thickening when adjacent transects support a secondary lobe. Test the new freedom against the Mount St. Helens pairs, concealed synthetic lobes and the Vesuvius southwest gap together. Only increase confidence in rapid flank thinning when section preservation, search coverage and phase identity support it.
