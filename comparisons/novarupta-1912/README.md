# Novarupta 1912 · Where does the extra fallout go?

[Map and field evidence](../../eruptions/novarupta-1912/README.md) · [Original studies and arithmetic](READINGS.md) · [All 35 maps](https://github.com/siyulai21/tephra-fallout-isopachs/blob/fea776a7dbccc85af3688a57fa5afac9869ffbed/comparisons/README.md#catalogue-results) · [Study design](PLAN.md)

**A smaller outer tail alone cannot bring the map into agreement with the 1992 layer curves.** The median map puts 6.62 km³ where the whole deposit is thinner than 1 cm. Even inside the radius of the farthest station it puts 2.01 km³ there. The corresponding limit from the four published thinning curves is **1.86 km³ for the entire deposit**, allowing for rounding and any overlap.

**Keep the 20.53 km³ map provisional.** This comparison rules out one explanation for a difference between estimates. It cannot tell us how thick the deposit actually was. Both studies extrapolate across large gaps and share field evidence. The published layer curves may be wrong, particularly offshore. The map combines fresh reports with old soils and marine beds. Their preservation and bulk volumes may differ.

**How much does extrapolation matter?** Using the last exponential slope from our own contours reduces the volume in beds thinner than 1 cm from 6.62 to 2.73 km³. It replaces thin parts inside the survey radius as well. The [same-map comparison](EXPONENTIAL.md) accounts for most of the thin-volume gap while exposing a shortfall in thicker beds.

## Three ways to count a centimetre

Consider a place with a 3 cm bed. It contributes nothing to the volume in thin places. Its first centimetre contributes to the second measure below and the remaining two to the third. A 0.5 cm bed contributes 0.5 to both the first and second measures and zero to the third.

| Bulk volume in km³ | Cumulative median map | Necessary condition from four continuous layer curves |
|---|---:|---:|
| Where total thickness is below 1 cm, $D$ | 6.622 | ≤ 1.855 |
| Up to the first cm of every column, $C$ | 9.679 | ≤ 4.440 |
| Above the first cm of every column, $X$ | 10.851 | ≥ 12.402 |
| All thicknesses, $V=C+X$ | 20.530 | 16.599–17.602 |

Take an exhaustive sum of nonnegative deposits $T=\sum_i T_i$ in cm on a common area and preservation basis. With $A$ the area in km² at or above 1 cm and $q=10^{-5}$ km per cm,

$$
D=q\int_{T<1} T\,dA,\qquad C=q\int\min(T,1)\,dA=D+qA,\qquad
X=q\int\max(T-1,0)\,dA .
$$

Where $T<1$, every layer is thin. Elsewhere $D$ receives nothing. Thus $D(T)\le\sum_i D(T_i)$. The first centimetres counted separately can overlap, so $C(T)\le\sum_i C(T_i)$. Subtracting from total volume gives $X(T)\ge\sum_i X(T_i)$. Two coincident half-centimetre beds make a centimetre and disappear from $D$. Separate them and their entire volume counts. The four separate areas cannot simply be added.

The [printed volumes](READINGS.md#which-volume) give the sharper estimate of the thin share ceiling, **1.81/17.18 ≈ 10.5%**, against **32.3%** on the map. Allowing half a last digit gives at most 10.67%. Even discarding the printed outputs and varying the curve coefficients separately gives at most 11.18% (largest possible numerator divided by smallest possible total). These limits apply to the estimates under the assumptions above. They exclude neither a different thinning law nor additional layers.

## Where to look for a discrepancy

| Region of the [published map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/median-grid.npz) | Volume in thin places (km³) |
|---|---:|
| Inside the convex hull of the 72 fitted sites | 0.157 |
| Outside that hull but within 643.18 km | 1.858 |
| Beyond the farthest site at 643.18 km | 4.607 |

Radius is measured in the [equal-area chart](https://github.com/siyulai21/tephra-fallout-isopachs/blob/fea776a7dbccc85af3688a57fa5afac9869ffbed/comparisons/README.md#catalogue-results). All of the exterior is thinner than 1 cm. The interior alone contributes 5.072 km³ to $C$. Cutting the exterior to 27.3% of its volume could match **17.18 km³ overall**. Even deleting it entirely leaves too much in the first centimetre. A direct [integration bound](../../tests/test_novarupta_layers.py) at just 643 km puts $D$ between 2.0065 and 2.0199 km³. The hull by itself leaves ample room for reconciliation.

The [historical area check](READINGS.md#how-large-was-the-1-cm-footprint) finds a second problem. The paper reports 120,000 km² above 1 cm, the figure suggests roughly 219,000 km² and the grid gives 305,739 km². At the grid area, the upper limit on $C$ alone implies $D\le 1.383$ km³. The main comparison needs no choice of historical area.

**Next field test.** Seek dated primary beds between the hull and the outer radius, especially offshore transverse to the main plume. Check both thin occurrences and thicker sections to constrain the transition. Recover the original planimeter areas and locations of the 382 sections before attributing the difference to a new phase or imposing a shorter tail. A change in fitted extrapolation that also changes the interior remains a live possibility.

## Can similar total volumes hide the difference?

![Only five of the 222 simulated deposits close to the historical volume have both a sufficiently small first centimetre contribution and a sufficiently large thicker contribution.](partition.png)

[Draw design](DRAWS.md) · [Counts, quantiles and changes on refinement](draws.csv)

The 95% interval of 14.2–76.6 km³ from the model includes the historical sum. In 2,048 coherent simulations, 14 meet the $C$ condition, 1,196 meet the $X$ condition and **six meet both**. Among the 222 within 10% of 17.18 km³, one of 104 in the first population and four of 118 in the second meet both. A narrower check suggested during review uses just the 69 within the total range allowed by coefficient rounding. Only **one** meets both (0/30 and 1/39).

The conditions are linked through $C+X=V$. At fixed $V$ they reduce to a single upper limit on $C$, the smaller of 4.440 and $V-12.402$ to the precision shown. Meeting them does not guarantee compatible layers. These counts describe the model and the specified published curves. They give no probability of either being correct. No draws were selected for use in a reconstruction. A pointwise median map can also differ from every coherent draw, and separate layer medians need not sum to the median of the total.

## What if the sample is incomplete?

The [omission tests](OMISSIONS.md) compare direct integrals of fitted median thickness. The small difference from the gridded map is visible in the first row.

| Evidence omitted | Sites left | Total km³ | First cm km³ | Excess km³ | Median at S82 in cm |
|---|---:|---:|---:|---:|---:|
| None | 72 | 20.524 | 9.676 | 10.848 | 62.5 |
| Katalla | 71 | 18.275 | 7.803 | 10.471 | 63.5 |
| All six historical reports | 66 | 17.652 | 7.551 | 10.102 | 62.1 |
| Marine and soil records | 38 | 20.524 | 8.134 | 12.390 | 84.5 |
| Hidden Harbor, S82 | 71 | 20.901 | 9.739 | 11.163 | **70.6** |
| Thirteen additional Table 3a profiles | 59 | 19.518 | 9.150 | 10.368 | **69.2** |

Only the last two rows omit S82. The omitted predictions exceed twice its printed 26 cm. The [station audit](../../data/audits/novarupta-1912/README.md#the-printed-stations) confirms the number and leaves the depth of the entire profile open. Check the log for K-889. A poor prediction cannot identify the sampled bed. Retain the provisional entry. No historical report, soil or marine group tested here explains the disagreement by itself. The small shortfall of the excess for land without soils is sensitive to the layer assumptions. Its first-centimetre volume still exceeds the limit by 3.69 km³.

## Reproduce the comparison

18 December 2026 UTC. Development study on `fea776a7dbccc85af3688a57fa5afac9869ffbed`. The [area](FOOTPRINT.md), draw and omission questions are exploratory extensions in that order. The narrower draw window and the lower bounds conditional on area are additional checks. No independent validation set was opened.

Use the [tested environment](../../benchmarks/README.md) and this study's code at `f8b6e4fcdd17bb866e3f4f5f8d29826c9fed718e` or a matching edition. Use a fresh destination for the five refits. Check the [omission table](omissions.csv) against the export to relative tolerance $10^{-6}$ for totals and areas from the [earlier runs](../../data/audits/novarupta-1912/sensitivity.csv). Small numerical differences in the last places are possible.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -IS benchmarks/novarupta_layers.py
python -m pytest -q tests/test_novarupta_layers.py tests/test_survey_extent.py
python -m benchmarks.wrapped_angular.survey_extent --verify --cross-check
python -m benchmarks.novarupta_draws --verify
python -m benchmarks.novarupta_omissions results/novarupta-omissions
python -m benchmarks.novarupta_omissions results/novarupta-omissions --export
```

* [Draw replay](../../benchmarks/novarupta_draws.py) checks input, engine and file identities, no local source and both sets of 1,024 archived volumes to relative $10^{-9}$. It regenerates the fields with seed 72821, then integrates $C$ and $X$ at 20 × 144, 40 × 288 and 80 × 576 radial nodes per annulus and bearings, with staggered angles. The largest changes relative to draw total were below 0.120% then 0.024%. Neither condition changed for any draw. Substitute `--output results/novarupta-draws` for `--verify` to rebuild the table and figure.
* [Omission replay](../../benchmarks/novarupta_omissions.py) uses the accelerated fits. All six regional checks passed. In the five cases with earlier results the input identities, modes, band volumes and areas matched. For the partition the first two rules above include extra radial breaks at 100, 200 and 500 km. As in the earlier study the seeds also change (67957, 81119). The largest change in either part was under 0.0012% of total. Both decisions persisted in every case.
* The [independent checks](READINGS.md#review-record) include reverse integration of the grid, a second printed station reading and a separate area measurement. The archive, paper scans, private notes and field positions have different transfer conditions. Only original calculations, source facts, public locators and the existing authorized field products are used here.
