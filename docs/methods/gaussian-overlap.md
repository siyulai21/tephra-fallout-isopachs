# Gaussian overlap and the cost of smoothing

**Historical comparison.** Reproduce the retired methods at the [pinned pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f). See the [paired retirement review](model-retirement.md).

**Keep this model experimental.** Widening the area over which sites share information removes most sharp indentations. It also erases part of a measured lobe at Mount St. Helens. The model fails both [adoption criteria](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs). Keep the released wrapped reconstructions, volumes and warnings.

The [regional correction](regional-overlap.md) recovers that lobe with nearby measurements but sharpens indentations elsewhere. The experiment is opt-in. The calculations below still use the original single window.

![At Aira the near-vent hook recedes. At Vesuvius the longest radius turns east. At Mount St. Helens a smooth outline excludes the distal transects.](gaussian-overlap.png)

These are median fields in vent-centred equal-area coordinates. Only the [Aira](../../eruptions/aira-osumi/README.md) view crops the contours. At [Vesuvius](../../eruptions/vesuvius-1631/README.md) the tip is the farthest point on the 4 cm contour. At [Mount St. Helens](../../eruptions/mount-st-helens-1980/README.md) the numbers count missed beds among 104 measurements or stated minima of at least 1 cm. A minimum below the level leaves that site's membership uncertain.

## Spatial model

The [new Gaussian process](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/src/empirical_isopach/models/overlap.py) gives each location a Gaussian window in three dimensions. Broader windows at greater distances let neighbouring rays share more information in kilometres. Compressing long chords preserves correlation along a ray. All contours come from the fitted field.

Let $p$ be east and north in km after removing the axial stretch of the WGS84 equal-area chart, $r=\|p\|$ and $R$ the disk radius. For scale $s$ set $h=\sqrt{s^2+\min_i r_i^2}$ using training sites. Define $q=\tfrac12\log(1+r^2/h^2)$, $u=p\sqrt{1-(r/R)^2}$, $v=u/\sqrt{r^2+h^2}$ and $b=(3,2.25\tanh(q/3))$. The window centre $z=e^{-q/2}(u,r^2/R)$ and width $w=a\sqrt{h^2+r^2e^{-q}}$ agree across bearings at both poles.

For $S=w_i^2+w_j^2$, the latent covariance in natural-log cm is

$$
K_{ij}= b_i^Tb_j + 1.5^2\left(\frac{1+v_i^Tv_j}{2}\right)^2
 + \left(\frac{2w_iw_j}{S}\right)^{3/2}\exp\left(-\frac{\|z_i-z_j\|^2}{2S}\right).
$$

The terms are a linear kernel, a quadratic kernel and the inner product of unit $L^2$ windows. The last factor needs the width prefactor to represent unequal windows. [Tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/tests/test_overlap.py) integrate the windows independently. Use $a=0.4,0.7$ with the [same six scales, four scatter values and moment matching](censored-gp.md) as the earlier GPs. Fit reported minima at face value and retain upper limits and intervals as events.

The mean is $\log(100)-2.75q-2.75\log(2)\,v^TG$. For bearings clockwise from north, $G$ is half the integral of $(\sin\theta,\cos\theta)$ over directions more than 45° from every training bearing. Ignore the vent and antipode. Empty arcs must exceed 90° to contribute. Repeated bearings count once, opposing gaps can cancel and a complete ring gives zero. This prior lowers thickness toward the gap and raises it opposite. It assumes preferential detection of thicker beds. A survey boundary could yield the same pattern. The neutral control fixes $G=0$ with identical covariance. Neither version adds an observation.

## What changed on the maps

We fixed the comparisons on [38 input editions](https://github.com/siyulai21/tephra-fallout-isopachs/tree/798306bbdc68a1f26f7f6d1248309ddfad17292e). Full-data pilots at Aira, Aniakchak, Minoan, Tambora, Vesuvius 1631, Tajogaite and Mount St. Helens preceded holdout scoring. Uncompressed windows produced enclosed thin pockets at Minoan and Aniakchak. Broader windows lost 23 of 30 qualifying Mount St. Helens beds at 4 cm. Reducing the compressed residual amplitude to 0.65 lost its 8 cm line. We retained unit amplitude and tested the gap term separately. These familiar maps and surveys provide **development evidence only**.

Reviewers traced the released, neutral and gap-adjusted fields at full, intermediate and proximal scales for all 38 cases. We kept the [earlier 243 doubling levels and bend measure](censored-gp.md#why-both-models-fail-visual-review) and added Ilopango 4 cm and Mount St. Helens 8 cm. Of the earlier 234 common levels, both new fits lose Aso-4 64 cm, Mazama 1,024 cm and YTT 128 cm. The losses include three Mazama minima. The sole 75 cm Aso-4 observation has uncertain fallout classification (ASO-LEGACY-004). Compare only the remaining **231** levels below. Each turn uses chords spanning the indicated fraction of the largest loop on each side. The thresholds locate shapes for inspection.

| Median field | Median worst inward turn at 2% | ≥45° inward at 2% | ≥90° inward at 2% | ≥45° inward at 5% | ≥45° outward at 2% |
|---|---:|---:|---:|---:|---:|
| Wrapped | 0° | 0 | 0 | 0 | 23 |
| Log-radius GP | 25.2° | 73 | 13 | 87 | 102 |
| Directional thinning | 37.2° | 91 | 14 | 89 | 136 |
| Overlap, neutral | 5.5° | 11 | 1 | 21 | 52 |
| Overlap, gap prior | 4.0° | 11 | 1 | 21 | 49 |

The neutral counts show that the smoother geometry accounts for most of the reduction. Aira's 256 cm turn falls from 126.5° with directional thinning to 30.7°, yet the 128 cm line still bends 62°. Aniakchak's 1 cm turn falls to 39.6° but the 2 cm line turns 60.6°. Minoan 8 cm still turns 90.4°. Refining 193 × 240 polar grids to 385 × 480 changed the worst 2% inward angles by less than 0.3° over 75 attained levels across the seven pilots, Aso-4, Campanian Ignimbrite, Fuji and Novarupta.

All attained contours fit in the full frames. The new outer line reaches 90% of records in 27/38 cases against 28 wrapped. Across all 245 levels, 7 of 21 components separated from the vent lack a qualifying point or minimum. We joined eight-neighbour grid cells across north and assigned stations to their nearest radial and angular nodes, checking interpolated thickness too. We found no enclosed thin pockets on these grids. Point counts and turns alone miss important failures.

- **Vesuvius 1631.** The 4 cm tip moves from 133.5° wrapped to 109.5° neutral and 100.5° with the prior. Southern reach falls from 54.1 to 34.3 to 14.8 km. Yet both new fits miss 17/41 qualifying records at 8 cm against three wrapped. At 16 cm the new prior misses 7/17 against 16/17 wrapped. Omitting Pila13 (≥62 cm) leaves the 4 cm tip at 100.5° but reduces its site median from 13.2 to 8.5 cm.
- **Tajogaite and Aso-4.** Tajogaite's 13.3° largest gap leaves both overlap fits identical despite the coast. Both miss 19/233 measurements at 1 cm against seven wrapped. At Aso-4 a 104° gap weakly suppresses a large western extension. Westward 1 cm reach is 780 km wrapped, 1,559 neutral and 1,456 with the prior. The longest ray swings from 147° at 8 cm to 52.5° at 4 cm.
- **Mount St. Helens.** The 4 cm contour captures 22/30 measurements against zero wrapped. The 8 cm contour misses all 11. The 1 cm line falls short of the distal thickening. JD11 reports 7 cm against a median of 0.80 cm, falling to 0.71 cm after omitting JD10–12. Both omission tests are exploratory.
- **Detached peaks.** Mocho-Enco's 28.8 km² loop at 128 cm misses all three qualifying measurements and one minimum. At Hudson the 64 cm loop misses both 71 and 84 cm beds. At Sakurajima Bunmei a detached 512 cm loop does capture four of six qualifying records. Separation alone cannot identify an artifact.

## Prediction and recovery

Recompute the prior within each training set. It acts on 255/320 signed splits and 20/38 complete surveys. All 1,280 new fits passed numerical checks. The two earlier GPs reproduced their scores exactly. Match the [wrapped rows](../../comparisons/angular-reach.csv) on input and split hashes. Count 10,461 forecasts per model including repeats. Average negative log scores by record, then eligible fold and eruption equally. Smaller is better. Score withheld minima as exceedances. Coverage uses measured beds only.

| Split | Model | Measured | Minimum | Upper | Range | 50% | 95% |
|---|---|---:|---:|---:|---:|---:|---:|
| Geographic | Wrapped | 1.357 | 1.613 | 0.919 | 2.818 | 49.9% | 91.7% |
| | Log-radius | 1.301 | 1.296 | 0.917 | 2.699 | 54.8% | 93.4% |
| | Directional | 1.331 | 1.705 | 0.871 | 2.785 | 52.5% | 92.3% |
| | Neutral | 1.391 | 1.661 | 0.992 | 2.812 | 51.1% | 90.4% |
| | Overlap | 1.418 | 1.831 | 0.914 | 2.928 | 49.4% | 89.8% |
| Quadrants | Wrapped | 1.827 | 1.395 | 0.648 | 2.949 | 42.6% | 89.4% |
| | Log-radius | 1.678 | 1.116 | 0.712 | 2.876 | 52.2% | 94.6% |
| | Directional | 1.726 | 1.376 | 0.550 | 2.962 | 49.9% | 93.0% |
| | Neutral | 1.736 | 1.250 | 0.843 | 2.924 | 46.4% | 90.6% |
| | Overlap | 1.743 | 1.350 | 0.773 | 2.902 | 47.3% | 91.3% |
| Outer quarter | Wrapped | 1.783 | 2.185 | 0.690 | 2.732 | 43.2% | 83.5% |
| | Log-radius | 1.598 | 1.743 | 0.511 | 2.439 | 42.6% | 85.1% |
| | Directional | 1.727 | 2.005 | 0.719 | 2.646 | 43.2% | 83.4% |
| | Neutral | 1.852 | 2.187 | 0.564 | 2.698 | 40.7% | 80.6% |
| | Overlap | 1.851 | 2.177 | 0.575 | 2.691 | 40.8% | 80.1% |

Overlap improves measured quadrant loss over wrapped in 20/37 surveys. The mean gain falls from 0.084 to 0.031 without Cordón Caulle. Geographic and distal losses worsen even without the largest setback, Fuji. Adding the gap prior worsens geographic minimum scores in 28/32 surveys relative to neutral.

On [84 synthetic surveys](../../benchmarks/wrapped_angular/calibration_design.py), mean absolute log error in median-map volume is 0.351 log-radius, 0.463 directional, 0.347 neutral and 0.347 overlap. Corresponding mean 1 cm intersection over union is 0.748, 0.692, 0.739 and 0.739. Overlap's nominal 95% latent intervals cover just 77.1% of true area at least 0.5 cm thick, falling to 56.1% on deposits with secondary peaks. Only the 12 hidden-sector surveys activate the prior, weakly. Their 1 cm overlap falls from 0.7060 to 0.7055. Radial truncation leaves the prior inactive yet reduces mean overlap to 0.453.

In a separate exploratory test put 64, 8 and 0.5 cm at 5, 20 and 80 km on each bearing from 30° through 150° in 30° steps at latitude zero. Without western data the prior cuts western 4 cm reach from 31.6 to 14.4 km. Adding one western reading at 20 km of 0.5, 8 or 32 cm gives 9.0, 27.6 or 51.7 km respectively. This response cannot establish wind direction in an unvisited sector.

## Extrapolation and decision

These median-map sensitivities lack coherent volume intervals. Direct Earth integrals differ from wrapped by over 20% in 13/38 cases. At Tambora the integral rises from 52.16 to 74.85 km³, with 21.56 km³ of the increase in columns thinner than 1 cm. The segmented exponential changes only from 44.36 to 45.32 km³. Its apparent stability hides a questionable north–south 16 cm lobe. Across 37 cases with eligible ranks, the median ratio to the new direct integral is 0.725 for segmented exponential, 0.861 for Weibull and 8.20 for power law. Power-law tails diverge on an infinite plane in 35 cases. Hunga lacks eligible ranks. Retain all extrapolation warnings. A future candidate needs to preserve independently supported secondary lobes under smoothing and test wind inference against documented search effort.

## Reproduce

Use the [installed comparison tools](../../src/empirical_isopach/models/README.md#run-a-comparison) in a fresh directory with the reference tree available as `eruptions`. Run `tephra-isopachs review vesuvius-1631 --model gaussian-overlap --reference eruptions --numerics accelerated --output reviews` and repeat by case. Rebuild the matched scores in Python.

```python
from functools import partial
from empirical_isopach.models import Model, registry, overlap
from empirical_isopach.models.benchmark import benchmark

models = registry()
neutral = Model("neutral", "Zero gap vector", partial(overlap.fit, gap_prior=False), overlap.check)
print(benchmark([models["gaussian-overlap"], neutral, models["log-radius-gp"],
                 models["directional-thinning"]], "folds.csv", reference="eruptions"))
```

Follow the [paired maps and simulation recipe](censored-gp.md#reproduce), inserting the neutral fit alongside the candidate. Use the combined levels for each case. For the eleven grid checks use `sample_field` with 385 radii and 480 angles. For simulations average the two 2,048-point probe integrals before taking absolute log error against the true volume. Their largest absolute difference for overlap is below 0.55% of truth.
