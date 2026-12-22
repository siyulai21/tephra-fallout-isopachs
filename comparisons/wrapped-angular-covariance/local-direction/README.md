# When can a proximal survey resolve a different fallout direction?

[Model equations](../../../docs/methods/wrapped-angular-covariance.md#local-direction) · [All 17 maps at three scales](https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/artifacts-latest/three-scale-atlas.pdf) · [Preceding release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4466be6befe44652a3c1661bf16e89b79f32297e) · [Earlier gradient experiments](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ec45527bdf93d5ba8d27fa3d5dfe84da8e649c62/comparisons/wrapped-angular-covariance/source-gradient)

**The clearest gain is at Santorini.** The proximal field resolves a thick east-southeastern sector and the 16 cm line loses its narrow waist. The independent tilt tested in [PR 102](https://github.com/siyulai21/tephra-fallout-isopachs/pull/102) produced an unsupported indentation at Pinatubo. The new rule preserves the smooth 13 cm line in the preceding release. The other survey with enough directional information to change the fit is the updated An-ei dataset. Its western reach changes modestly and several held-out scores worsen slightly.

The same prior uses the spatial spread of distinct training sites within the second radial band. It allows three local angular harmonics when the survey resolves more than one effective slope dimension. The first can turn the inner field while the other two can change its elongation and asymmetry. Their amplitudes depend on how much angular contrast the transport scale suppresses. They fade with distance. All accepted sites condition one field. No vent radius, bearing, contour, volume or observation error was specified for an individual eruption.

## Minoan

![Previous and revised Santorini fields on the same map extents](minoan.jpg)

At 6 km the former map varies little with bearing. The new map gives **131 cm toward 120° and 31 cm toward 300°**, compared with 68 and 64 cm. The thickest direction on that ring is 109° and turns toward 93° by 24 km. The 95% pointwise ranges at 6 km are 58–295 and 13–74 cm. These quantify thickness uncertainty at two bearings. They cannot resolve a unique plume bearing or separate eruption phases. [Ring profiles](rings.csv)

The 64 cm eastern and western crossings change from 6.5 and 6.0 km to 12.8 and 2.5 km. The 128 cm footprint now contains the vent and ten sites. The old 16 cm loop left 13.5% of its convex hull empty. Three degrees of rays crossed back above the level. Both measures fall close to zero. The 8 cm western side still has a shallow bend. A faster local decay in development produced a much sharper indentation here. The convex hull is a diagnostic only. A split dispersal fan can have a real concavity. [First radial crossings, convexity and re-entry](contours.csv)

**The western fringe remains uncertain.** At three 5 cm sites 20–32 km from the vent (K23-037, K23-002, K23-005), the regional medians fall from 12–18 to 7–8 cm. At K23-035 a reported 37 cm bed is now underpredicted more strongly, from 8.8 to 5.9 cm. A 1 cm section at K23-004, 104 km away, receives 3.8 cm. The 2 cm western intercept shifts from 142 to 170 km, and the thinner 1 cm intercept from 193 to 236 km. Neither distance is a field detection. [Observations](../../../eruptions/minoan/observations/README.md) · [Predicted thicknesses](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/measured-sites.csv.gz)

All 49 inner observations are **reported minima**. The average positive shortfall of log primary thickness below a reported minimum drops from 0.77 to 0.51 in the fitted field. High readings still exceed the regional median. Omitting the 46 Bond and Sparks sites turns the local term off and lowers the prediction at Phira quarry from 169 to 109 cm. [Six field interpretations](../minoan-occurrences/README.md)

### Predicting withheld sectors

We removed one populated 45° sector at a time inside 12 km and refitted on the remaining sites. Values below are mean negative log probabilities of exceeding the reported minima. Smaller is better. The seven sectors have equal weight in the last row. [Site-level octant results](octants.csv)

| Bearing clockwise from north | Sites | Previous | Local direction |
|---|---:|---:|---:|
| 0–45° | 9 | 1.223 | 1.007 |
| 45–90° | 5 | 1.695 | 1.456 |
| 90–135° | 6 | 1.673 | 1.249 |
| 135–180° | 13 | 1.380 | 1.285 |
| 180–225° | 4 | 0.150 | 0.295 |
| 225–270° | 0 | — | — |
| 270–315° | 6 | 0.127 | 0.269 |
| 315–360° | 6 | 0.649 | 0.817 |
| **Mean** | **49** | **0.985** | **0.911** |

All four eastern sectors improve. All three populated western sectors lose ground. A one-sided score rewards higher predictions even if a thin minimum is already met. It cannot establish whether the lower predicted western thicknesses are too low. Withholding the complete southeast quadrant improves loss from 2.76 to 2.48. The median primary prediction across those 19 sites rises from 45 to only 50 cm. Withholding the northwest quadrant raises loss from 0.15 to 0.24. The standard buffered geographic folds remove enough local evidence that the inner forecasts are unchanged. These extra tests address interpolation within an observed survey. They are exploratory because the method was developed using these eruptions. [Quadrant and new-site challenges](challenges.csv)

## Pinatubo

![Diagnostic 12 to 14 cm levels in the earlier tilt experiment and the retained Pinatubo field](pinatubo.jpg)

The publication rule stops at 8 cm. The additional lines expose the problem inside the nearest reading, 8.71 km southwest of the vent. In the earlier tilt experiment the 13 cm line turned inward to 2.61 km without any observations forcing that bend. The new rule assigns zero support here. It returns the **existing 4.25 km closest crossing**, and the convex hull deficit falls from 0.315% in the experiment to less than 0.001%. Some bending remains near the peak on the 14 cm line. There is no direct evidence for the exact shape in the inner gap. [Diagnostic values and grid checksums](pinatubo.csv) · [Published map](../../../eruptions/pinatubo-1991-layer-c/README.md)

## An-ei

![Comparison on the same 97 An-ei observations](sakurajima-anei.jpg)

The two rows use the **same 97 localities**. The 4 cm line reaches 12.2 km west and 41.2 km east-northeast, compared with 13.1 and 39.5 km. Omitting the 45 cm pit moves the western intercept to 12.4 km. Omitting the conditional 150 cm ceiling moves it to 13.0 km. Omitting the Tarumizu coast transect moves it to 15.2 km. The pit and ceiling are northwest of the vent. They cannot determine the due-west boundary on their own. The three linked historical minima still have substantial leverage on the opposite end of the fan. [Sixteen field interpretations](../../../data/audits/Sakurajima-historical/anei/README.md#how-the-interpretations-affect-the-map)

### Testing the 23 additions

[Predictions frozen on 74 sites](https://github.com/siyulai21/tephra-fallout-isopachs/tree/1866196b6077ee10a0c6a06577f315422ffcbf71/comparisons/wrapped-angular-covariance/source-gradient) predate the revised survey. We evaluated those three model definitions at the actual new localities by conditioning only on the earlier 74 sites. The frozen grid itself used fixed radii and bearings. The [new-site scores for the three earlier models](anei-forecast.csv) use exact coordinates and the audited site qualifiers. The new local direction rule was developed after the audit. Its [74-site reconstruction](challenges.csv) is retrospective.

| New evidence | Count | Previous | Local direction |
|---|---:|---:|---:|
| Measured bed | 12 | 1.648 | 1.651 |
| Reported minimum | 5 | 0.302 | 0.302 |
| Upper limit | 1 | 0.232 | 0.230 |
| Interval | 5 | 2.229 | 2.229 |

The earlier median bed forecast was 43.7 cm at the 45 cm western pit. The new method gives 43.4 cm. Both predictive intervals span approximately 3–400 cm. A close median at one locality gives little assurance about the unsurveyed flank.

## Geographic comparison

We compared signed packets on **2,518 observations** with identical training and test identities, site qualifiers, likelihood, geographic buffers and Earth domain. All 1,562 measurements, 487 field minima, 245 upper limits and 224 ranges enter the geographic test. Measurements use log-thickness density. The other three scores use the probability of the field event. Minima enter training as points at the reported thickness. The packet-level scores in the case headers retain the historical convention of counting those points in validation too.

Each populated fold contributes equally within an eruption. Eligible eruptions contribute equally to the comparison. [Per-eruption scores](validation.csv) · [Paired averages and leave-one-eruption sensitivity](summary.csv) · [Input, grid and prediction identities](cases.csv)

| Test | Eruptions | Previous | Local direction |
|---|---:|---:|---:|
| Geographic measured log loss | 17 | 1.47835 | 1.47916 |
| Geographic mean absolute log error | 17 | 0.85766 | 0.85809 |
| Geographic measured 95% coverage | 17 | 92.02% | 92.07% |
| Geographic reported minima loss | 16 | 1.62931 | 1.63211 |
| Geographic upper-limit loss | 15 | 0.46522 | 0.45979 |
| Geographic range loss | 14 | 2.40758 | 2.41049 |
| Geographic measured loss in exterior bearing gaps | 14 | 1.65529 | 1.65529 |
| Quadrant measured log loss | 17 | 1.74754 | 1.74806 |
| Distal measured log loss | 17 | 1.77078 | 1.77361 |
| Distal mean absolute log error | 17 | 1.10397 | 1.10204 |
| Distal measured 95% coverage | 17 | 85.51% | 85.33% |

The geographic results show **little overall change**. Measured log loss falls from 1.531 to 1.530 at Minoan and rises from 1.710 to 1.725 at An-ei. The latter also has higher distal measured loss, 2.169 to 2.233. A stable mean across 17 eruptions can hide substantial uncertainty at a locality. Only two full surveys receive the extra covariance. The previous signed packets for the other 15 are retained byte for byte. The [verifier](../../../benchmarks/wrapped_angular/verify.py) checks the effective model and directional support from the coordinates of every training set, including all archived subsets.

An exterior gap is a held-out site at least 12 km away with no training site at least 12 km from the vent within 22.5° of its bearing. The geographic test has 243 such sites, including 165 measurements. Predictions here give **no evidence of better unobserved upwind reach**. The [gap integrals](gaps.csv) give the median volume beyond 12 km in the largest completely unsampled azimuthal interval there. The An-ei fraction falls from 11.6% to 10.7%. An empty sector supplies no evidence of non-deposition.

## Three-scale review

We inspected the [full atlas](https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/artifacts-latest/three-scale-atlas.pdf) together with the local diagnostic levels above. The native contour limits and locality symbols are identical in definition for every map. The paired panels preserve the underlying model values and put the two versions on common axes.

| Eruption | Proximal and intermediate views | Full deposit and limits |
|---|---|---|
| Aira, Ōsumi | Close western spacing opens toward the southeast. | The offshore eastward continuation extends well beyond the onshore cluster. |
| Aso-4 | Three nearby sites give little information about the round high levels. The lower lines turn northeast. | The northeastern axis persists. Offshore reach to the south remains uncertain. |
| Changbaishan, B-Tm | Compact 512 cm loop and a north-side shoulder as the eastern fan opens. | The thin contours extend past the Japanese sites. |
| Campanian Ignimbrite | Smooth inner ovals broaden into distinct southwest and northeast reaches. | The northwestern edge of the northeastern fan still has sparse support. |
| Cordón Caulle | Narrow, tightly nested southeast fan. | Thin closure falls short of some measured sites north of the axis. |
| Ilopango | Round high contours become offset to the southeast. | Northern extent stays limited. Southern offshore extrapolation is less secure. |
| Laacher See | Smooth transition into an elongated northeast fan. | The thin southwest end extends into a gap between distant groups. |
| Mazama | Small high loop and a smooth northeast offset at intermediate levels. | The western spread retains its sensitivity to the very thick western rim site. |
| Minoan | East-southeast thickening, smoother 16 cm boundary, slight western bend at 8 cm. | The eastern 2 cm crossing moves only about 5 km. The western one moves 29 km. |
| Pinatubo | No new indentation. The vent sits near the thin end of the high loops. | Smooth western fan with distant observations beyond 1 cm. |
| Sakurajima, An-ei | The 128 cm line encloses one more site. The western arcs remain rounded at 4–16 cm. | No detached 4 cm high. The farthest 2 cm reach shortens from 246 to 199 km, below the 4 cm display limit. |
| Sakurajima, Bunmei | The 128 cm loop remains offset northeast without competing spurs. | The broad eastern 4 cm oval encloses most of the survey. |
| Sakurajima, Satsuma | Few observations support near-source shape. Smooth widening to the south. | The 8 cm loop spans a large area over water. |
| Shikotsu | The near-lake contours turn into a southeast fan. | Few cores constrain the very long offshore closure. |
| Tambora | Only four proximal sites. The 32 cm contour bends smoothly into the western fan. | Large unsampled northern and southern sectors. |
| Tōya | A broad inner oval retains a gentle southward offset. | The outer contour closes off the coast between sparse distant sites. |
| Youngest Toba Tuff | One site in the inner frame. Smooth southwest arcs through the middle frame. | The northwest–southeast orientation persists. The large eastern gap contributes about 14% of the integral. |

## Whole-deposit volume and uncertainty

All values below are bulk km³. The three extrapolations use the same eligible ranks within each field. The chosen screen can change the number and range of anchors when the field changes. [Contour fits and alternative screens](volumes.csv) · [Volume and contour rules](../../../docs/methods/wrapped-volume.md)

| Deposit and fit | Earth median | Coherent 95% interval | Segmented exponential | Power law | Weibull |
|---|---:|---:|---:|---:|---:|
| Minoan, previous | 31.3 | 25.2–68.3 | 28.3 | 967 | 28.3 |
| Minoan, local direction | 32.3 | 25.9–68.4 | 29.5 | 819 | 31.7 |
| An-ei, previous | 3.67 | 1.46–300 | 0.196 | 2.26 | 0.249 |
| An-ei, local direction | 3.46 | 1.39–229 | 0.249 | 1.43 | 0.359 |

The Minoan power law still assigns about 796 km³ beyond the fitted anchors and diverges on an infinite plane. The An-ei survey-majority screen now accepts 17 ranks instead of 13. Its outer anchor is 9.51 cm. Much of the tail remains extrapolated. The enormous conditional upper bound and the spread among the laws both argue against a precise volume. [Minoan curves](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/volume-methods/thickness-area.png) · [An-ei curves](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

The previous An-ei packet failed the upper endpoint population check. The new packet passes at 16,384 draws per population, with a 4.9% difference between populations. We also took both posteriors to 65,536 draws per population in the same environment. Both pass at this size. The upper endpoints are 305 and 216 km³. Monte Carlo endpoints can differ across numerical libraries even with the same seed. The publication retains the pre-existing stopping tolerances and allows the extra refinement for unstable tails. [Extended draw comparison](anei-tail.json)

The quantile solver now bisects a bracket if Newton iterations stall between separated mixture components. An independent CDF evaluation at all 92,640 median nodes of the two changed packets gives maximum residual below $2\times10^{-12}$. The two new maps, volume integrals, fold fits and prior sensitivity runs pass their numerical checks. [Grid results](grid-check.csv)

The [reference simulation](known-reference.csv) and [new simulation](../known-volume.csv) use the same frozen inputs, two integration scrambles and runtime. Mean area intersection over union across all levels and scrambles is 0.77996 and 0.77973. The 95% intervals contain the same **9 of 14** known volumes. Both miss the diffuse tail sampled only near the source, two hidden-sector fans and both multi-lobe cases. The only networks that activate the local term are the two turning-fan surveys. This test offers little evidence about calibration for future well-sampled calderas.

## Reproduction

Use an installed development checkout with the BLAS thread count set to one. The reference archive supplies the original 97-site An-ei and 168-site Minoan packets and the unchanged cases. The comparison verifies their manifests, observation checksums and exact fold memberships. The signed fits, atlas and case-specific sensitivity runs are described in the [benchmark guide](../../../benchmarks/wrapped_angular/README.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/local-review
mkdir -p "$out/reference"
git archive 4466be6befe44652a3c1661bf16e89b79f32297e eruptions | tar -x -C "$out/reference"
python -m benchmarks.wrapped_angular.local_review --reference "$out/reference" --output "$out"
python -m benchmarks.wrapped_angular.local_probes --output "$out/challenges.csv"
python -m benchmarks.wrapped_angular.local_probes --octants --output "$out/octants.csv"
python -m benchmarks.wrapped_angular.known --transport crosswind-polar --output "$out/known-reference.csv"
python -m benchmarks.wrapped_angular.known --output "$out/known-volume.csv"
```

To reproduce the rejected Pinatubo tilt and the earlier An-ei predictions, use the PR 102 revision in a separate checkout. Use its own Python environment and pass the revised fitting CSV from this checkout as an absolute path. The 23 independent additions have distinct field identities and positions relative to the earlier training set.

```sh
# In the PR 102 checkout at ec45527bdf93d5ba8d27fa3d5dfe84da8e649c62
python -m src.empirical_isopach.cli fit pinatubo-1991-layer-c --transport tilt-only --output results/tilt
python -m benchmarks.wrapped_angular.gradient_forecast \
  --train data/inputs/sakurajima-anei-p2-observations.csv \
  --sha256 55a8951a70a7bcf21e2c7f4cf7815682585a7dd559170d3b99d57db394fb7f10 \
  --edition "$UPDATED_CSV" --ids I16-2602 I16-2701 IJI-KA IJI-KO IJI-NA IJI-TA K68-050 KAT-NA KAT-OT KAT-SA KAT-SU KS64-AR KS64-KO KS64-KU KS64-SH KS64-SO KS64-UD KS64-UR KURP MAT-01 SHI-KA SHI-KJ SHI-SA \
  --output results/anei-forecast.csv
```

Back in the current checkout, set `TILT_PACKET` to the absolute path of that `results/tilt` folder and run the independent diagnostics.

```sh
python -m benchmarks.wrapped_angular.local_diagnostics --reference "$out/reference" \
  --pinatubo-tilt "$TILT_PACKET" --output "$out"
```
