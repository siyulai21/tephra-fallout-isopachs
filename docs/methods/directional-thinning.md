# Directional thinning with turning and secondary lobes

**Historical comparison.** Reproduce the retired methods at the [pinned pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f). See the [paired retirement review](model-retirement.md).

**Historical experiment.** To reproduce the Laplace results below, use [838658cf](https://github.com/siyulai21/tephra-fallout-isopachs/tree/838658cf1dbd0deab3b6a69d5b5d7d894b54c610). The current predictor uses [moment matching for limits and intervals](censored-gp.md).

Use `directional-thinning` to test a directional reconstruction against the released wrapped field. The new [kernel](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/src/empirical_isopach/models/directional.py) improves average prediction on all three spatial tests. It follows the eastern Vesuvius beds and recovers a thick proximal lobe at Mount St. Helens. Some large lobes still extend into gaps. Use the comparison command below to check individual cases before interpreting a map.

## From a single maximum to local thickening

The [first attempt](https://github.com/siyulai21/tephra-fallout-isopachs/commit/389bf641f545dc2d3365b29afceb243a292143f0) required thinning on every ray. Geographic loss rose to 1.500 and the model missed all 30 beds ≥4 cm at Mount St. Helens. We discarded that implementation. The [earlier log-radius GP](log-radius-gp.md) predicted well but put the Vesuvius maximum southwest of the vent and generated a detached 2 cm patch off La Palma. Its linear directional term anticorrelates opposite bearings.

The revision retains the GP's training evidence weights, scatter grid, [minimum policy](reported-minimum-fitting.md) and censoring likelihood. Undo axial stretch to get physical chart radius $r$, rim $R$, bearing $\theta$ and unit vector $e$. At each prior scale $s$ use $h=\sqrt{s^2+r_{\min}^2}$ with the nearest training radius. This softens unresolved peaks inside the first observations. Let $w=\sqrt{1-(r/R)^2}$. Replace the linear tilt by an angular process with covariance $1.5^2 a_i a_j K(\theta_i-\theta_j)$ where $a=wr/\sqrt{r^2+h^2}$ and $K(t)=\cos^{12}(t/2)$. The constant and six Fourier harmonics give this covariance exactly.

For every training set, convolve directions more than 45° from all usable bearings with $K$ normalized to unit integral. Call the result $g$. Ignore the vent and antipode and use zero adjustment when no bearings exist. A gap must exceed 90° to activate the rule. It expresses a prior on thinning. A missing bearing provides no likelihood, wind direction or measured absence.

$$
r_*=\frac{r}{\sqrt{(r/R)^2+w^2 F^{-2g(\theta)}}},\qquad q=\tfrac12\log(1+r_*^2/h^2).
$$

Set $F=3$ for the adjustment and $F=1$ for the neutral control. Each ray preserves radial order and both endpoints. Use $q$ in the [existing mean and slope](log-radius-gp.md#what-changes). The Matérn residual now has unit log standard deviation and coordinates $(q/(1.5L_r), w r e/(L_a\sqrt{r^2+(h/3)^2}))$. This smooths radial changes while permitting secondary maxima. Integrate in physical area. The [original solver](https://github.com/siyulai21/tephra-fallout-isopachs/blob/838658cf1dbd0deab3b6a69d5b5d7d894b54c610/src/empirical_isopach/models/log_radius.py) retained the [approximation error for isolated bounds](log-radius-gp.md). On El Reventador geographic fold 1, rounding masked a near-stationary Newton decrease. A negative directional derivative at the midpoint of a convex objective certifies a half step. Keep the original convergence threshold.

## Matched development tests

We explored kernel choices on full maps of Vesuvius, Aira, Tajogaite, Mount St. Helens, Tambora, Fuji and Taupō before fixing the revision. Use the [38 editions at dad5e2f4](https://github.com/siyulai21/tephra-fallout-isopachs/tree/dad5e2f4c773d716503a0e91da8c8b3ea2269581). Both variants passed all 320 folds against the signed training and withheld IDs. The 10,461 forecasts per variant reuse stations. These familiar cases provide development evidence. Read triples as [wrapped](../../comparisons/angular-reach.csv) → neutral → adjusted. Average negative log scores over rows, then eligible folds per eruption, then eruptions equally. Lower is better. Score withheld minima as exceedances. Coverage uses measurements only.

| Split | Measured | Minimum | Upper | Interval | 50% coverage | 95% coverage |
|---|---|---|---|---|---|---|
| Geographic | 1.357 → 1.328 → 1.331 | 1.613 → 1.672 → 1.701 | 0.919 → 0.941 → 0.875 | 2.818 → 2.792 → 2.783 | 49.9 → 53.2 → 52.7% | 91.7 → 92.2 → 92.4% |
| Quadrants | 1.827 → 1.700 → 1.726 | 1.395 → 1.196 → 1.375 | 0.648 → 0.712 → 0.553 | 2.949 → 2.898 → 2.959 | 42.6 → 49.5 → 50.0% | 89.4 → 93.9 → 93.0% |
| Distal | 1.783 → 1.723 → 1.727 | 2.185 → 1.996 → 2.000 | 0.690 → 0.719 → 0.721 | 2.732 → 2.643 → 2.645 | 43.2 → 42.6 → 43.1% | 83.5 → 83.9 → 83.4% |

Adjusted measured loss beats wrapped in 17/38, 15/37 and 25/38 cases. Excluding Mount St. Helens and Cordón Caulle reverses the geographic gain to a 0.009 loss. The previous GP has better mean scores. The gain against wrapped comes from the revised field as a whole. Adding the gap prior worsens mean measured scores slightly in every design. It acts in 105/152 geographic, 130/130 quadrant and 20/38 distal folds. The remaining 65 pairs agree exactly.

On the [33 known deposits and sampling layouts](log-radius-gp.md#known-deposits) the sparse opposite flank loses 963 → 484 → 550 of 15,358 true inclusions, with 2,195 → 3,149 → 2,808 false inclusions. Hiding the main sector costs 3,056 → 5,019 → 6,626 of 25,099, with 1,463 → 2,088 → 1,207 false inclusions. These are correlated threshold comparisons. The adjustment can erase real fallout.

A separate synthetic test puts 64, 8 and 0.5 cm beds at 5, 20 and 80 km along each bearing from 30° to 150° by 30° at vent latitude zero, without added noise. With no western site the west 4 cm radius falls from 38.8 km neutral to 14.4 adjusted. Adding a single western bed of 0.5, 8 or 32 cm at 20 km gives adjusted radii of 8.0, 28.1 or 54.6 km. Comparable-distance contrasts can outweigh the gap.

## Geological review

Read each contour on the shared full, intermediate and proximal plates, then check crossings outside those frames against the grids and site values. A miss puts a measurement or minimum outside its threshold. These in-sample checks complement held-out loss. A good score cannot establish wind, a distal closure or a volume.

**Vesuvius 1631.** The three 4–16 cm tips turn from 133.5°, 127.5° and 124.5° to 97.5° each, following the [thick eastern beds](../../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout). Neutral also turns east. The southern 4 cm radius changes from 54.1 to 41.2 to 22.4 km. All 61 qualifying sites remain inside. The unsampled sector holds 64.0% of the wrapped integral and 40.5% after adjustment. At 16 cm misses fall from 16 to eight of 17. The northern 8 cm indentation increases misses from three to 17 of 41, including nine measurements. Geographic loss improves from 1.055 to 1.019 but quadrant loss rises from 1.265 to 1.370. The northwest shoulder depends on Pila13. Withhold its ≥62 cm and the forecast is 9.3 cm. Omitting T97, T11bis or Monticchio separately leaves southern 4 cm radii of 21.4, 21.2 and 23.0 km.

**Mount St. Helens.** The [206-site reconstruction](../../data/audits/mount-st-helens-1980/reinspection/README.md) now has a 4 cm lobe along the proximal transects, with seven misses among 30 instead of 30. The 1 cm outline reaches 380 km east-northeast and misses 14 of 104 instead of 39. JD11 rises from 0.46 to 1.47 cm against 7. Removing JD10–12 together leaves 1.31 at JD11. The lobe remains too diffuse to reproduce the distal 2 cm maximum. Geographic loss falls from 2.500 to 1.629. Distal 95% coverage rises from 34.6 to only 57.7%.

**Angular versus radial gaps.** The widest gaps at Tajogaite and Aira span 13.3° and 38.8°. Neither all-site map changes under the adjustment. At Tajogaite the 32 cm southwest core misses four of 44 instead of 41. The earlier GP's offshore 2 cm island disappears. The 1 cm outline misses 19 of 252 instead of seven and distal 95% coverage falls from 97.2 to 70.4%. At Aira the 4 cm western radius contracts from 31 to 28.5 km but the offshore southeast tip grows from 248 to 292 km. The 128–512 cm lines return along the eastern transect. The peak falls from the earlier GP's 23,318 to 3,402 cm, 3.5 km from the nearest fitted row.

**Tambora.** The outer lines point west, yet the 16 cm tip turns south to 108 km. The tight eastern waist and broad unsampled southern fan remain doubtful. Geographic loss rises from 1.310 to 1.441. Distal loss falls from 3.837 to 2.548 and nominal 95% intervals cover 12/12 measured beds instead of six, but 50% intervals cover only one. On [seven common thickness ranks](log-radius-gp.md#sensitivity-of-bulk-volume), replacing the outside tail at 5.657 cm by an exponential in square root of area reduces the adjusted median integral from 89.18 to 46.62 km³. For wrapped the change is 52.16 to 44.36. These are sensitivity calculations. No coherent volume draws or replacement estimates accompany this predictor.

| Survey | Evidence at three scales (levels in cm) |
|---|---|
| Aniakchak | The northern 16 cm core misses one instead of five. Thick sections support the detached maximum, though preservation in the crater is uncertain. |
| Askja | All six beds at 256 are captured. Southern 1 cm reach grows from 5 to 20 km without support. |
| Aso-4 | Better northeast coverage at 4 coexists with westward 1 cm reach of 1,942 km against 780 wrapped. |
| B-Tm | The 64 cm fit improves but 512 stretches 15 km east-southeast across a proximal gap. |
| Calbuco | Three 35–58 cm beds support the detached northeast lobe. The southwest 1 cm reach still extends too far. |
| Campanian | Fewer 64 cm misses, yet the northwest 32 cm spur extends 172 km into a gap. |
| Cordón Caulle | PC-057 supports the detached 32–64 cm lobe. The 16 cm misses fall from nine to one. The 128 cm peak lacks a station. |
| El Chichón | Fifteen of 16 qualifying beds sit inside 4. All tips point southwest across a gap from roughly 8 to 76 km. |
| Fuji | All 67 qualifying beds sit inside 1. The western reach still exceeds wrapped by 6 km without direct support. |
| Hudson | The 8 cm misses rise from 31 to 44 of 53. A 128 cm patch appears closer than the nearest section. |
| Hunga | The narrower southeast fan excludes 12 qualifying Tongatapu sites at 2. The longest 2 cm radius still extends 140 km. |
| Ilopango | The 16 cm misses fall from nine to one and 128 from 18 to 11. The 32 cm lobe reaches 105 km south over water. |
| Kikai | The 32 cm misses fall from 27 to four, yet the northwest 2 cm reach grows from 16 to 59 km. Nagahama 1 maps to 41 against 85–115. |
| Laacher See | All seven qualifying beds sit inside 256. The northwest 1 cm reach more than doubles and 1 cm misses rise from 12 to 15. |
| Mazama | The northeast 2 cm lobe misses five instead of 11. A thin western spur extends 367 km against 115 wrapped. The tight 1,024 cm peak lies off the vent. |
| Minoan | The southeast 128 cm lobe misses three instead of 17. Even with a 239 km eastern 16 cm tip, V10-50 maps to 24 against 196. |
| Mocho Enco | The east-southeast 128 cm line captures all three 160–210 cm beds. The northeast minimum of 150 maps to 38. |
| Mocho Huilo | A 900 cm section supports the detached 512 cm core. Two northeastern beds of 190 and 225 fall just outside 128. |
| Mocho Neltume | The northern 256 cm peak misses one instead of three. Southwest 8 cm reach grows from 11 to 20 km. |
| Mocho Pirehueico | The eastward 64 cm contour still misses two 75–80 cm beds. The broader 16 cm line misses three instead of one. |
| Novarupta | The 16 cm misses fall from 14 to five, yet the 1,024 cm level disappears despite a minimum of 1,308 at Knife Creek. |
| Pinatubo C | The southwest 16 cm contour captures P7-091. The northwest 1 cm shoulder nearly doubles yet still misses SO132-47. |
| Reventador | The westward 2 cm line captures all nine beds. A 3.1 cm maximum 6 km west lacks nearby control. |
| Sakurajima An-ei | Despite five fewer 16 cm misses, the 2–16 cm tips point southwest away from the eastern sections. Western 2 cm reach grows from 16 to 102 km. |
| Sakurajima Bunmei | The 32 cm misses fall from 19 to seven. The northeast 256 cm loop captures nine of 12. Kg1 maps to 29 against eight. |
| Sakurajima Satsuma | The southeast 8 cm arm reaches Tanegashima. Its northwest counterpart extends 112 km on evidence at just 9–11 km. |
| Shikotsu | Sections support the detached eastern 256 cm core. The 32 cm misses rise from two to 16, including S004 at 70 mapped to 23. |
| St Vincent | The 2 and 8 cm lines recover more beds. The peak sits east-northeast despite thick southeastern subtotals. Both offshore limbs remain uncertain. |
| Taupō | The northern 1 cm reach improves. The southern 8 cm patch contains no sites, missing the only qualifying bed at RNC-007. |
| Tōya | Both Onikobe beds enter the southern 4 cm outline. Hiroo at 30 still falls outside 8 despite a broad offshore shoulder. |
| Veiðivötn | The southwest 1 cm spur shrinks from 113 km neutral to 65 km. No section supports the detached 256 cm peak. Section 5 maps to 237 against 550. |
| Vesuvius Pollena | The 32 cm contour now covers nine Stir minima. A peak northwest of the vent lacks control. Palma7 maps to 26 against ≥115. |
| Youngest Toba | The 4 cm misses fall from 27 to seven. The 256 cm contour disappears and the southern 1 cm radius grows from 1,971 to 2,950 km. |

**Geological judgment.** On 237 shared doubling levels, misses decline from 1,689 to 1,144 across 30 improved cases and eight regressions. Thinner measurements inside decline from 703 to 503 and limit or range conflicts from 170 to 119. Counts reuse sites. All drawn levels close within the full frames. Outward rays enter or re-enter 29 levels against three wrapped. On the periodic polar grids, 12 of 14 components away from the vent have a qualifying measurement or minimum inside at the nearest grid node. The exceptions are Taupō and Veiðivötn. Only 26 of 38 surveys meet the 90% outer-line rule against 28 wrapped.

**Decision.** Adopt for directional comparisons. Keep the released reconstructions. The improvement in supported lobes comes with unverified extensions and missed thick beds. The adjustment reduces the share of volume in the largest angular gap on all 20 affected maps, yet that share exceeds wrapped on 24 of 38 maps. Median absolute relative change from wrapped is 23% for direct integration and 15%, 59% and 30% for exponential, power and Weibull fits on each field's own screened ranks. Hunga has no eligible ranks. Of the other 37, 32 power tails diverge on an infinite plane and five Weibull scales are unidentified. Test against independently documented search effort before inferring upwind thinning.

**Reproduce.** Run `tephra-isopachs review vesuvius-1631 --model directional-thinning --reference eruptions --numerics accelerated --output reviews` from the repository after installation. Repeat with each slug. Use one BLAS thread and match the [earlier GP scores](../../comparisons/log-radius-gp.csv) by input, design and signed row sets.

```python
from functools import partial
from empirical_isopach.models import Model, directional, registry
from empirical_isopach.models.benchmark import benchmark

control = Model("directional-neutral", "Without gap adjustment",
                partial(directional.fit, gap_factor=1.), directional.check)
print(benchmark([registry()[directional.FAMILY], control], "paired.csv", reference="eruptions"))
```
