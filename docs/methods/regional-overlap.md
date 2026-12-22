# Can a second spatial scale recover thick beds far from the vent?

**Historical comparison.** Reproduce the retired methods at the [pinned pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f). See the [paired retirement review](model-retirement.md).

**Keep the regional correction opt-in.** At [Mount St. Helens](../../eruptions/mount-st-helens-1980/README.md) it recovers a measured thickening that [Gaussian overlap](gaussian-overlap.md) smooths away. But held-out distal medians fall further below the observations, and the number of contours with sharp indentations nearly doubles. Both [adoption tests](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs) fail. Keep the existing defaults, wrapped reconstructions and warnings. These are development comparisons on the [38 input editions at dbab76eb](https://github.com/siyulai21/tephra-fallout-isopachs/tree/dbab76eb253740bd1eda377bf40680e5930327ce), with no independent field validation.

![Two Mount St. Helens maps and station predictions. A separate 2 cm lobe appears around JD11. Its prediction falls from 3.69 to 0.59 cm as distal support disappears.](regional-overlap.png)

The standard 193 × 240 grid gives 74 → 99 of 104 qualifying measurements or minima inside 1 cm. The figure uses 385 × 480. SW412 (1 cm) crosses from 0.993 to 1.009 cm on refinement. The regional tip at 490 km extends 67 km beyond the farthest qualifying station. Nearby bearings show 1.4–1.9 cm around 420 km and just 0.1–0.4 cm around 630 km. The intervening closure is uncertain. At 8 cm misses fall from eleven to six of eleven, while both fields miss eight of thirty at 4 cm.

The right panel gives direct medians at JD11. Removing all JD sites still leaves a distal 2 cm lobe. Withholding all 31 sites from 250 km up to but excluding 360 km pulls the farthest 2 cm crossing back to 70 km. With all sites at or beyond 250 km withheld, neither model anticipates the thickening. These omissions test dependence on the transects after seeing the full fit.

## What changed in the model

The [original covariance](gaussian-overlap.md#spatial-model) compresses long chords. This lets distant sites along a ray shape a common trend but can erase a regional increase. Add an independent Gaussian process on the **uncompressed** chord $x=(u,r^2/R)$, where $u$ is the horizontal projection, $r=\|x\|$ the equal-area distance and $R$ the chart radius. Keep the training scale $h$, angular prior, likelihood and scatter grid. Recompute mixture weights with the revised covariance. For $d=32$ km, radial growth $a=0.20$ and transverse growth $b=0.08$, set

$$
S_x=[d^2+(ah)^2+(br)^2]I+(a^2-b^2)xx^\top,\qquad
g_x=\frac{r^2}{r^2+h^2+16d^2}.
$$

The covariance of the added log thickness residual equals the overlap of two unit-norm Gaussian windows times their amplitudes. With $M=(S_x+S_y)/2$ it adds

$$
K(x,y)=g_xg_y\frac{|S_x|^{1/4}|S_y|^{1/4}}{|M|^{1/2}}
\exp\left[-\tfrac14(x-y)^\top M^{-1}(x-y)\right].
$$

This inner product gives a positive semidefinite covariance, zero added variance at the vent and one value at the antipode. At 300 km with small $h$, the window widths are roughly 68 km along and 40 km across the ray. They describe statistical smoothing. They cannot identify wind or a separate eruption phase. The [implementation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/src/empirical_isopach/models/overlap.py) evaluates the determinant and distance in the plane of the two chords. [Tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/tests/test_overlap.py) compare full three-dimensional solves.

We chose these working scales on seven full fits before rescoring the holdouts. The pilots were Mount St. Helens, Aira, Minoan, Aniakchak T1, Tambora, Vesuvius 1631 and Tajogaite. Without a minimum width, isotropic and elongated windows, including a trial with a directional slope, reintroduced sharp bends and patches at Tajogaite. One Minoan 8 cm indentation reached 163°. A 16 km floor produced a new Minoan island. We retained 32 km to limit small-scale structure. With that floor, equal growth in every direction gives just 1.49 cm at JD11 against 3.69 cm with slower transverse growth.

## Geological judgment

[Compare regional overlap with wrapped and Angular Reach](contour-naturalness.md) at matching thicknesses. Of 22 levels redistributing at least a quarter of the footprint across sectors relative to both references, 19 have no deep inward bend at the 2% scale. Use the Python recipe below with `baseline="angular-reach"` in `review.review` to inspect the regional fit.

![At Mazama the original smooth flank becomes deeply indented. At Novarupta a detached loop encloses a group of thick observations.](regional-shapes.png)

- **[Mazama](../../eruptions/mazama/README.md)** gains an 8 cm indentation of 115° against 24° originally. The closest station, B2020-095, is 48 km away and reports 15.24 cm. B2020-103 gives only a 1 cm minimum, which cannot establish a thin trough. A separate 32 cm patch misses B2020-076 (63–90 cm, mapped at 25.9 cm). The bend persists at 115° on refinement.
- **[Novarupta](../../eruptions/novarupta-1912/README.md)** gains a detached 16 cm loop enclosing ten beds of 17–37 cm. An exploratory omission of all 12 sites 145–180 km east and 40–90 km south drops the median prediction across the eleven qualifying measurements there from 19.4 to 7.2 cm. All eleven fall below 16 cm in the prediction. The lobe has local support but does not generalize across the gap.
- **Other lobes** need individual checks. The Campanian 4 cm contour turns inward 125°, yet the enclosed thin regions at 2 and 4 cm contain two and four thin measurements. At Hudson, the 64 cm loop still misses both 71 and 84 cm beds. Aso-4 has a 1 cm tip 1,059 km from the nearest observation and a peak 164 km south of the vent. Every YTT contour from 1 through 16 cm turns inward at least 50°.
- **Angular gaps** remain distinct from radial truncation. The prior has zero effect in the complete Tajogaite survey. Both overlap fits miss 19/233 measured beds at 1 cm. Vesuvius 1631 retains the eastward 100.5° tip at 4 cm and misses 17/41 qualifying records at 8 cm. At Aira the 128 cm hook persists at 63° and the 2,048 cm loop misses both qualifying minima.

We traced all 38 sets at full, intermediate and proximal scales with wrapped and original overlap alongside. We retained the [245 earlier levels](gaussian-overlap.md#what-changed-on-the-maps) and added Novarupta 1 cm. The regional field attains 242, gaining Mazama 1,024 cm but missing all qualifying minima there. All attained lines fit the full frames. The outer line covers 90% of records in 25/38 surveys against 27 originally. On the same 246 levels, missed measured site–level pairs fall from 1,100 to 991 and missed minima from 191 to 184. Repeated levels share sites.

On 241 levels attained by both fits, inward turns ≥45° rise from **11 to 21** using 2% of the largest perimeter on each side and **21 to 33** using 5%. At 2%, turns ≥90° rise from one to five and outward turns ≥45° rise from 50 to 69. Nine of 33 components away from the vent lack a qualifying point or minimum against seven of 21 originally. Use the [same connectivity check](gaussian-overlap.md#what-changed-on-the-maps). Refining 108 attained levels in 15 cases changes the worst 2% inward angles by at most 1.2° and direct integrals by at most 0.57%. The counts of detached components and of components with a qualifying station stay the same.

## Predictive judgment

All 1,280 fits passed numerical checks on 320 identical signed splits. Each model made 10,461 forecasts including repeats. Average negative log scores first by record, then equally by eligible fold and eruption. Lower is better. Fit minima at face value and score their exceedance probabilities. Only measured beds enter coverage. [Wrapped and earlier GP results](gaussian-overlap.md#prediction-and-recovery) use matching input and split hashes.

| Split | Fit | Measured | Minimum | Upper | Range | 50% | 95% |
|---|---|---:|---:|---:|---:|---:|---:|
| Geographic | Original | 1.418 | 1.831 | 0.914 | 2.928 | 49.4% | 89.8% |
| | Regional | 1.386 | 1.765 | 0.821 | 2.891 | 50.5% | 91.6% |
| Quadrants | Original | 1.743 | 1.350 | 0.773 | 2.902 | 47.3% | 91.3% |
| | Regional | 1.724 | 1.333 | 0.730 | 2.870 | 49.0% | 92.1% |
| Outer quarter | Original | 1.851 | 2.177 | 0.575 | 2.691 | 40.8% | 80.1% |
| | Isotropic | 1.834 | 2.003 | 0.458 | 2.651 | 41.7% | 81.6% |
| | Regional without gap prior | 1.786 | 1.976 | 0.455 | 2.627 | 41.8% | 82.7% |
| | Regional | 1.783 | 1.966 | 0.461 | 2.619 | 41.7% | 82.6% |
| | Wrapped | 1.783 | 2.185 | 0.690 | 2.732 | 43.2% | 83.5% |

Measured loss improves over original in 26/38 geographic, 20/37 quadrant and 24/38 distal comparisons. Dropping the largest distal improvement (Calbuco) still reduces mean loss by 0.054. The extra gain over isotropic shrinks from 0.052 to 0.015 without Mount St. Helens. The gap prior worsens geographic minimum scores in 28/32 cases relative to the same regional model without the prior.

**The medians are still too low.** Mean distal log prediction minus log observation worsens from −0.661 to −0.757 and mean absolute error from 1.042 to 1.075. Mean 95% log width increases from 3.303 to 3.708. Mean interval score (width plus 40 times the distance outside) improves from 10.10 to 9.24. Pooling all 886 measurements gives 144 → 129 above the upper endpoint, 38 → 29 below the lower endpoint and 608 → 631 underpredicted medians. At Mount St. Helens 26/52 measured distal beds exceed the new upper endpoint. Its signed error worsens from −1.65 to −2.58.

On [84 known synthetic surveys](../../benchmarks/wrapped_angular/calibration_design.py), latent 95% coverage over true areas ≥0.5 cm rises from 77.1% to 92.3% and from 56.1% to 81.7% for secondary peaks. Mean intersection over union at 0.5, 1, 8 and 32 cm changes from 0.698, 0.739, 0.751, 0.707 to 0.685, 0.728, 0.752, 0.718. At 1 cm, secondary peaks improve from 0.689 to 0.703 but hidden sectors fall from 0.706 to 0.629. Radially truncated surveys stay near 0.45. Mean absolute log volume error worsens from 0.347 to 0.365. Isotropic windows give 0.357 and better 1 cm overlap (0.744).

## Volume sensitivity and next test

These median fields have no coherent volume intervals. Direct Earth integrals differ by over 20% from original in 5/38 cases and from wrapped in 16/38. Mount St. Helens rises from 0.724 to 0.974 km³ even though columns below 1 cm contribute less (0.552 → 0.486). Segmented exponential rises from 0.655 to 0.886 km³. At Tambora the new direct estimate of 69.44 km³ includes 32.33 km³ in sub-centimetre columns, against 13.07 of 52.16 km³ wrapped. The new segmented estimate is 42.74 km³ and the north–south 16 cm lobe remains questionable.

Across 37 eligible surveys, median ratios to regional direct volume are 0.726 for segmented exponential, 0.825 for Weibull and 7.44 for power law. Power-law tails diverge on an infinite plane in 32. Hunga has no eligible ranks. Retain the extrapolation warnings. Test whether evidence from distinct transects can constrain the spatial scale of a secondary lobe before letting local peaks influence an unsampled sector.

## Angular Reach on the broad process

Can a sparse-direction prior reduce unsupported spread without erasing a regional high? We fixed one variant before running the comparison. Apply [Angular Reach](angular-reach.md) to the broad mean and covariance at both training and prediction locations. Relearn the deformation from training bearings alone for every fold. A gap wider than 120° with zero or one interior bearing can activate it. Keep the tilt and the uncompressed regional windows in the model, with transverse growth 0.08. This preserves physical distances for local fluctuations. Reconditioning the sum can still expand a flank.

The deformation activated on 21/38 complete surveys. The other 17 grids, including Tajogaite, matched exactly. At Hudson, 4 cm northwest reach fell from 34.0 to 19.3 km and southeast reach from 180.2 to 179.4 km. Both fits missed one of 106 qualifying measurements. At Vesuvius 1631 the 4 cm southern reach fell from 21.2 to 17.5 km. But the Aso-4 southern 1 cm reach remained 3,095 km and Reventador’s eastern 1 cm reach grew from 1.62 to 3.44 km. The [matched review](contour-naturalness.md#findings-across-38-eruptions) found 22 → 24 large directional shifts, unchanged deep bend counts (22 levels each) and persistent clustered oscillations at Mazama. YTT requires separate inspection of its lobes.

Repeat on the 38 surveys with the same 320 signed splits and 10,461 withheld predictions per method. All 640 fits passed numerical checks. Average within eruption, then across eruptions. These familiar surveys serve development.

| Holdout | Measured negative log score, lower is better | Coverage of 95% interval |
|---|---:|---:|
| Geographic | 1.3860 → 1.3842 | 91.59% → 91.35% |
| Quadrants | 1.7236 → 1.7638 | 92.09% → 91.06% |
| Distal | 1.7827 → 1.7871 | 82.56% → 82.56% |

**Decline general adoption.** The Hudson improvement does not carry over to sparse Aso-4. Quadrant prediction worsens and the geological objections persist. The trial was removed. To reproduce just this exploratory comparison use [the experimental revision in PR 287](https://github.com/siyulai21/tephra-fallout-isopachs/commit/e4f811f6cf730528b27698eb12e4bfe8eaaa574a) and a fresh destination.

```sh
tephra-isopachs benchmark --model regional-overlap --model regional-overlap+angular-reach --reference eruptions --output regional-angular.csv
```

## Reproduce

Use the [installed tools](../../src/empirical_isopach/models/README.md#run-a-comparison) with fresh destinations and the matching reference tree.

```python
from functools import partial
from empirical_isopach.core.catalog import datasets
from empirical_isopach.core.numerics import using_numerics
from empirical_isopach.models import Model, overlap, registry, review
from empirical_isopach.models.benchmark import benchmark

original = registry()["gaussian-overlap"]
regional = Model("regional", "Regional residual", partial(overlap.fit, transverse=.08), overlap.check)
isotropic = Model("isotropic", "Isotropic residual", partial(overlap.fit, transverse=.20), overlap.check)
neutral = Model("neutral", "No tilt", partial(overlap.fit, transverse=.08, gap_prior=False), overlap.check)
print(benchmark([original, regional, isotropic, neutral], "scores.csv", reference="eruptions"))
record = next(r for r in datasets() if r["slug"] == "mount-st-helens-1980")
with using_numerics("accelerated"):
    review.review(record, regional, "eruptions", "reviews")
```

Follow the [paired field and simulation recipe](censored-gp.md#reproduce) with the combined levels above. Repeat the paired review by slug. Refine the pilots plus Aso-4, Campanian, Fuji, Novarupta, Mazama, YTT, Laacher See and Mocho-Pirehueico. Average the two 2,048-point probe integrals before taking absolute log error. Their largest regional difference is 0.72% of true volume or less.
