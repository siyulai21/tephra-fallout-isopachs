# A Gaussian process for changing fallout directions

**Historical comparison.** Reproduce the retired methods at the [pinned pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f). See the [paired retirement review](model-retirement.md).

**Historical experiment.** To reproduce the Laplace results below, use [838658cf](https://github.com/siyulai21/tephra-fallout-isopachs/tree/838658cf1dbd0deab3b6a69d5b5d7d894b54c610). The current predictor uses [moment matching for limits and intervals](censored-gp.md).

**Keep this model experimental.** The measured log score improves on average in each of three spatial tests. A second lobe emerges near the documented maximum east of Mount St. Helens. But the same flexibility puts an unsupported maximum southwest of Vesuvius and creates an offshore patch at Tajogaite. The model fails geological review. Keep the released reconstructions and their existing warnings.

[Implementation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/src/empirical_isopach/models/log_radius.py) · [Conditioning tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/tests/test_log_radius.py) · [Candidate folds](../../comparisons/log-radius-gp.csv) · [Frozen wrapped scores](../../comparisons/angular-reach.csv)

## What changes

A cloud may turn with distance or deposit a second maximum. Nearby directions should be able to share information at one range and diverge at another. Earlier [angular reach](angular-reach.md) changed the distance scale across a gap. Here only measured thicknesses and documented constraints inform the field. An empty sector contributes no likelihood term. The procedure does not identify wind, sampling effort or separate phases.

Undo the axial stretch in the vent-centred equal-area chart to get displacement $p$ in km, radius $r$ and Earth rim $R$. For each core scale $h$ use

$$
q=\tfrac12\log(1+r^2/h^2),\qquad
v=\frac{p\sqrt{1-r^2/R^2}}{\sqrt{r^2+(h/3)^2}}.
$$

The vector vanishes at the vent and antipode. Nearby bearings across north stay close. For natural log cm take mean $\log(100)-2.75q$ and covariance

$$
K_{ij}=b_i^T b_j+1.25^2(1+t+t^2/3)\exp(-t),\qquad
t=\sqrt5\,\lVert z_i-z_j\rVert,
$$

where $b=(3,2.25\tanh(q/3),1.5v)$ and $z=(q/L_r,v/L_a)$. The first term allows a common offset, a slope change that saturates and a directional contrast. The Matérn term can fit local deviations. The prior median eventually thins approximately as $r^{-2.75}$ away from the core. Large core scales can keep the tail thick. The shared offset and direction are hard to separate from one-sided observations.

Before fitting, fix equal mass on the 48 combinations of $h$ = 0.5, 2, 8, 32, 128 and 512 km, $(L_r,L_a)$ = (1.5, 0.9) or (0.8, 0.45), and independent log scatter 0.2, 0.4, 0.8 or 1.6. These are modeling choices. Fit [minima as points](reported-minimum-fitting.md), keep upper limits and intervals as normal probabilities, and add known log variance once per bed. Average by training marginal likelihood, discarding at most one millionth of posterior mass. Take quantiles of the mixture. Use latent medians for maps and noisy distributions for prediction.

For points the Gaussian update is exact. For events use a Laplace approximation ([Rasmussen and Williams, chapter 3, algorithm 3.1](https://gaussianprocess.org/gpml/chapters/RW3.pdf)) with damped Newton steps, factoring $I+\sqrt{W}K\sqrt{W}$ for diagonal negative log likelihood curvature $W$. This works with repeated coordinates. Check convergence, finite evidence and retained weight. **Convergence does not guarantee accuracy.** For a single upper limit at the vent prior mean, symmetry gives probability 0.5. With no reported error, Laplace gives 0.340, 0.387, 0.438 and 0.478 in scatter order. At scatter 0.2 the latent mean falls by only 0.54 log units versus 2.59 under the exact truncated-normal update. Isolated limits can receive too little influence.

## Prediction

Use the [38 fitting editions at 4edf565b](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4edf565b6ae70489e316fe76a06bc000e937a9d1). Fit each training complement afresh and pair it with the preceding wrapped run by eruption, design and fold. Check input and ordered split hashes, row counts and all four evidence counts. All 320 pairs match and pass the respective numerical checks. The 10,461 forecasts per model reuse sites across designs. These familiar surveys are development evidence.

Arrows run from released wrapped to log-radius GP. Lower negative log scores are better. Average rows per populated fold, then folds per eruption, then eruptions equally for each column. Score withheld minima as exceedances. Coverage is for measurements only.

| Partition | Measured | Minimum | Upper limit | Interval | Central 50% | Central 95% |
|---|---:|---:|---:|---:|---:|---:|
| Geographic | 1.357 → 1.300 | 1.613 → 1.292 | 0.919 → 0.922 | 2.818 → 2.697 | 49.9 → 54.9% | 91.7 → 93.4% |
| Quadrants | 1.827 → 1.680 | 1.395 → 1.115 | 0.648 → 0.714 | 2.949 → 2.876 | 42.6 → 52.3% | 89.4 → 94.6% |
| Distal quarter | 1.783 → 1.598 | 2.185 → 1.738 | 0.690 → 0.513 | 2.732 → 2.437 | 43.2 → 42.9% | 83.5 → 85.0% |

Measured loss improves for 19/38, 21/37 and 23/38 eruptions respectively. Removing the largest gain in each design still lowers loss by 0.043, 0.089 and 0.080. Geographic differences range from −0.579 at Mount St. Helens to +0.198 at Pollena. Distal loss drops by 4.079 at El Reventador but rises by 1.775 at Askja. Only 17 eruptions have distal minima and 16 have distal upper limits. We required lower geographic loss without worsening directional scores or calibration, with equally binding geological review. The geographic central 50% interval now overcovers, distal coverage remains poor and some upper-limit predictions worsen. **Mixed predictive result.**

## Vesuvius, December 1631

![A southwest maximum appears in the lower row, opposite the concentration of thick eastern readings. Both rows include the 4, 8 and 16 cm contours.](vesuvius-log-radius.png)

**Reject the southwest lobe.** The proximal 16 cm line gains eastern sites, including T56. It also stretches well past the coast. At intermediate range the 8 cm line bends south of many thick readings. In the full field all three tips point at 225°. The 37.7 cm grid maximum lies 7.6 km from the vent, 12.8 km from the nearest station. Its pointwise 95% latent interval is 1.75–772 cm. Neither the released southeast fan nor the alternative resolves the [sequence and direction](../../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout).

| cm | Eastern radius, km | Southern radius, km | Western radius, km | Misses among measurements and minima at or above level |
|---|---:|---:|---:|---:|
| 4 | 50.1 → 51.6 | 54.1 → 77.7 | 34.7 → 77.4 | 0 → 0 of 61 |
| 8 | 27.4 → 34.0 | 28.8 → 53.1 | 18.4 → 53.1 | 3 → 18 of 41 |
| 16 | 8.6 → 19.0 | 8.5 → 32.5 | 6.0 → 31.9 | 16 → 8 of 17 |

Geographic measured loss falls 1.055 → 1.025, quadrant loss rises 1.265 → 1.408 and both models cover every held-out measurement at 95%. The unsampled 213.94° sector from T97 clockwise to Pila13 contributes 0.711 → 2.571 km³, or 64.0 → 79.7% of the median-map integral. None of the scores tests that sector directly.

Exploratory refits omitting T97 (10 cm minimum), T11bis (14 cm) or tentative Monticchio (1 cm) separately give southern 4 cm radii of 138.5, 78.5 and 70.7 km. Their withheld medians are 43.8, 4.18 and 0.71 cm. T97 constrains a flank even as a minimum under the fitting policy.

[Station credits and transformations](../../data/audits/vesuvius-1631/README.md) including Di Vito et al. (2024), CC BY 4.0 · [Terrain credits and redistribution](../../src/empirical_isopach/assets/relief/README.md) · [GSHHG](../../src/empirical_isopach/assets/shorelines/README.md)

## What a second peak means

- **Mount St. Helens.** The [Ritzville records](../../data/audits/mount-st-helens-1980/README.md#positions-and-spatial-support) give 2.67, 7.00 and 4.44 cm at JD10–12 in the [206-site edition](../../data/audits/mount-st-helens-1980/reinspection/README.md). The candidate extends 1 cm east-northeast, recovers a detached 2 cm lobe and lifts those mapped medians from 0.47, 0.46 and 0.43 to 1.80, 1.84 and 1.69 cm. All three are still too thin. The 4 cm vent circle remains apart from the thicker proximal transects. Geographic measured loss improves from 2.500 to 1.921. Distal 95% coverage stays at 34.6%.
- **Exploratory deletion.** Query the latent median in a box 180–400 km east and 50–150 km north in the unstretched chart, every 2 km. The maximum of 2.19 cm falls to 2.10 without JD11, 2.02 without JD10–12 and 1.94 without all 26 sites prefixed JD. The exact 2 cm closure depends on that traverse. This is sensitivity to the data used in fitting.
- **Tajogaite.** The 32 cm line misses 5 of 44 thick readings, down from 41. The new 64–128 cm inner lobe bends southwest. Between 4 and 16 cm the outline undulates around the station clusters. The 1 cm tip swings southeast and the 2 cm line encloses a separate unmeasured patch offshore. Direct evaluation on a 125 m grid confirms a peak of 3.11 cm about 6.6 km east and 16.4 km south. Distal 95% coverage drops 97.2 → 67.6%. Sampling spans the compass but ends at the shoreline. A gap penalty alone cannot fix this geometry.
- **Aira, Ōsumi.** The eastern 4 cm tip shortens by 19 km and the western radius by only 2 km. The 64 cm misses fall 11 → 5 of 100, yet 128–512 cm pinch and return along the southeastern transects. A separate 1,024 cm patch and a tight 2,048 cm core accompany a peak of 23,318 cm only 1.6 km from the vent. The highest measured value is 4,000 cm. No site lies within 5.7 km of the peak. Reject this extrapolation.
- **Tambora.** The 2–8 cm fan remains westward, with 4 cm now the outer qualifying level. The 16 cm contour pinches into northwest and southern lobes near the vent. Due west it shrinks from 197 to 40 km and misses rise from one to four of 31 overall. Distal measured loss improves 3.837 → 2.451, geographic loss worsens 1.311 → 1.427. [Partial phase thicknesses](../../data/audits/tambora-1815/sequence/README.md) still limit the interpretation of this total field.

## Known deposits

Repeat the [angular reach simulation](angular-reach.md#hiding-known-fallout) with the same 72437 jittered layout, scatter, 1–1,024 cm doubling levels, sector definitions and probes. Add a radial control for each field by keeping the first three of the five rings at all bearings and evaluating all probes. This idealises a survey ending at a common radius. It does not simulate an island outline. Both models used the same 33 training sets. All fits passed numerical checks. Misses and false inclusions count correlated location–threshold pairs. Mean absolute log error gives each scenario equal weight within a row.

| Survey change | True inclusions | Missed | False inclusions | Mean absolute log error |
|---|---:|---:|---:|---:|
| Complete | 16,142 | 287 → 231 | 1,599 → 2,030 | 1.117 → 1.305 |
| Hide main sector | 25,099 | 3,056 → 1,496 | 1,463 → 4,485 | 1.381 → 1.625 |
| Hide cross sector | 19,389 | 1,870 → 815 | 1,218 → 3,260 | 1.370 → 1.593 |
| Opposite sector with two retained | 15,358 | 963 → 848 | 2,195 → 2,347 | 1.526 → 1.719 |
| Truncate radius | 16,142 | 1,559 → 1,151 | 934 → 2,757 | 1.358 → 1.903 |

With a 210° gap hiding the turning fork, misses drop from 1,304 to 184 and mean absolute log error from 1.837 to 0.811. With circular fallout and the corresponding gap, false inclusions rise from 400 to 1,550. Preserving a hidden lobe can cost substantial overextension where no lobe exists.

## Three-scale geological review

Each of 38 paired plates shares stations and the union of the two display ranges. Follow every doubling level in cm on the full, intermediate and proximal views and check the 193 × 240 polar grids beyond the frames. All attained common contours close within the full panels. Unattained levels remain in the comparison. Across 242 levels per model, measurement and minimum misses fall 1,701 → 1,101, thinner measurements enclosed fall 707 → 469 and conflicts with limits or intervals fall 170 → 111. These are repeated in-sample checks. The 90% enclosure target holds in 28 → 26 cases.

The number of levels where at least one ray goes from below threshold to above rises 3 → 57. Some peaks have local evidence. Several crossings can belong to a single connected lobe. Counting eight-neighbour components above threshold with a periodic bearing seam gives 3 → 20 components disconnected from the vent. At 16 of the 20, at least one qualifying point or minimum maps inside and its nearest radial and angular node belongs to the component. The exceptions are Aira 1,024, Fuji 64, Tajogaite 2 and Taupō 8 cm. This grid test can miss small features or stations near an edge.

The other 33 cases follow. Ranges include comparison levels outside either model’s own qualified display. A missed reading can represent scatter. Unsupported changes across several levels carry more weight.

| Case | cm | Evidence and limits of the candidate geometry |
|---|---:|---|
| Aniakchak T1 | 1–32 | The northern 32 cm crest captures six of seven. A narrow eastern 1–2 cm spur recovers two sites but still misses the minimum at row 22. |
| Askja D | 1–256 | The 128–256 cm core turns east toward thick beds. A southern arm grows across an angular gap, with 1 cm reaching 40 km instead of 5. |
| Aso-4 | 1–64 | The northeastern 4 cm return helps Abashiri but overshoots the Izumikawa interval. The southern 1 cm reach doubles to 2,816 km. No site constrains the inner 88 km. |
| B-Tm | 1–512 | Eastern 64 cm misses fall from five to one of six measured beds. The 128–512 cm core extends south of the transect and the thin flank broadens southward. |
| Calbuco | 1–64 | The 16–32 cm loops detach northeast, 64 disappears and 1–4 broaden northwest. Both 1 cm lines miss 11 measurements and four minima. |
| Campanian | 1–512 | Bulgarian 40 cm beds support a detached 16 cm patch. The 4 cm hole and broad northwest 32–128 cm reach are poorly constrained. |
| Cordón Caulle | 1–32 | A detached 32 cm peak favors the southeastern sites. The 4 cm line loses PC-080R at 9 cm and new wings enter the gap. |
| El Chichón | 1–4 | All 16 thick points enter 4 cm. The southwest 1–2 cm expansion crosses a long unsurveyed interval. |
| Fuji | 1–64 | The eastern 8–32 cm arm gains thick sites. The 64 cm patch lacks a qualifying station. Southern 1 cm reach expands from 2 to 28 km. |
| Hudson II | 4–64 | The southeast core includes all seven at 32 cm. The northeast 4 cm radius grows from 31 to 91 km within a broad gap. |
| Hunga | 1–2 | The 2 cm line cuts into the southern cluster and misses 12 of 42. The rounded outer fan reaches 192 km with the peak 41 km from a station. |
| Ilopango TBJ | 8–128 | Southern 32–128 cm growth favors site 121 but bridges a large distance gap. All three measured beds at or above 64 cm still fall outside. |
| Kikai Unit A | 2–128 | The northeast ridge reduces measured 32 cm misses from 24 to four. The divided 128 cm core includes a poorly tested east-southeast high. |
| Laacher See | 1–256 | The 1 cm reach shrinks to 471 km, reducing bound conflicts but losing LST-175. The shifted 256 cm core underestimates northwest LST-519. |
| Mazama | 1–1,024 | The northeast 16 cm patch separates and the thin southern flank bulges. The 512 cm line reaches all four thick points, yet the 1 cm floor fails enclosure. |
| Minoan | 2–128 | The eastern peak and southeast 128 cm reach fit more minima. The southwest 8 cm indentation follows sharp contrasts but the 32 cm line misses ten of eleven thick measurements. |
| Enco | 8–128 | The 64 cm return fits some thicker southeastern beds and 128 captures all three measured highs. A 1,155 cm spike lacks nearby support. |
| Huilo | 16–512 | The east-southeast core and detached 512 cm peak have local support. A narrow 256 cm waist misses three 300–330 cm sections. |
| Neltume | 8–256 | Thick northern sections support 64–256 cm lobes. The inferred drop at the vent from 430 to 44 cm has no direct test. |
| Pirehueico | 8–128 | The east 8 cm reach shortens and the 64 cm arm lengthens, still missing two beds. A broad northwestern skirt enters the 279° gap. |
| Novarupta | 2–1,024 | The 512 cm core covers three thick points. The eastern 16 cm patch separates, 8 cm pinches across the strait and 1,024 disappears. |
| Pinatubo C | 1–16 | The 16 cm loop connects to the vent and measured misses fall 38 → 15 of 38. The northwest 1 cm shoulder remains uncertain and fails enclosure. |
| El Reventador | 1 | The waist between vent and western bulb has almost no nearby data. Four of 28 thick points fall outside. The 88 cm peak is over 8 km from a site. |
| Sakurajima An-ei | 2–128 | The southern 128 cm reach helps Loc.15, but the 2–32 cm fan turns northwest with no comparable distant support. At 330° the 2 cm reach grows 18 → 195 km. |
| Sakurajima Bunmei | 4–512 | The northern fan captures all six at 512 cm. The 3,772 cm peak has no station within 2.4 km and the 16 cm flank doubles back. |
| Sakurajima Satsuma | 4–64 | Northwest 64 cm gains Loc.1 but still misses the opposite 95 cm bed. The southern 4 cm tip extends past the island observations. |
| Shikotsu | 8–256 | The east-southeast 8 cm tip still misses S191. The 32–64 cm waist loses eastern beds while the detached 256 cm peak has nearby support. |
| St Vincent | 1–16 | The 16 cm loop follows the eastern line of sites and misses one of ten. The thin outer fan bends across the coast and still depends on partial sections. |
| Taupō | 1–8 | Thin northern contours extend toward RNC-180 but widen over the lake. The southern 8 cm loop misses the sole 8.4 cm point. |
| Tōya | 2–32 | North–south elongation captures thick beds in both directions at 32 cm but pinches out two eastern 30 cm points at 16. |
| Veiðivötn | 1–256 | The 128–256 cm core excludes the vent but includes thick points. The 1–2 cm tip swings northeast relative to the 4–8 cm lobe. |
| Vesuvius, Pollena | 4–256 | The northern 64–128 cm turn helps two minima, but the 2,199 cm spike northeast of the vent has no site within 3 km. |
| Youngest Toba | 1–256 | Northwest and southern 4 cm expansion recovers many readings. The 32–128 cm core turns north, 256 disappears and 1 cm fails enclosure. |

## Sensitivity of bulk volume

**Exploratory median fields only.** These calculations have no coherent draw interval. Integrate on the physical Earth, retaining every patch. Compare [thickness–area tails](wrapped-volume.md) with the same rank selection rules for both models, first survey-majority and then site brackets alone if necessary. The selected ranks can differ. Hunga has no eligible band in either fit. Direct volume increases in 27/38 cases and the volume in the largest unsampled angular gap increases in 30/38. Median absolute changes relative to wrapped are 18% for direct integration and, across 37 paired bands, 12% exponential, 43% power and 24% Weibull.

| Case | Direct km³ | Exponential km³ | Power km³ | Weibull km³ |
|---|---:|---:|---:|---:|
| Vesuvius 1631 | 1.111 → 3.228 | 0.790 → 1.802 | 650 → 41.2 | 0.786 → 1.832 |
| Mount St. Helens | 0.579 → 0.845 | 0.562 → 0.762 | 5.04 → 1.24 | 0.535 → 0.749 |
| Tajogaite | 0.141 → 0.036 | 0.023 → 0.026 | 2.55 → 0.244 | 0.018 → 0.244 |
| Aira | 30.62 → 34.91 | 25.09 → 28.05 | 51.93 → 59.77 | 24.51 → 27.39 |
| Tambora | 52.16 → 83.95 | 44.36 → 48.22 | 1,091 → 6,070 | 36.52 → 37.41 |

Refining the candidate grids from 193 × 240 to 385 × 480 changes these five direct integrals by at most 0.26%. The largest change occurs at Mount St. Helens. Numerical stability leaves the geological concerns unresolved.

**Reject divergent tails as estimates.** Power-law continuation diverges on an infinite plane in 34 → 33 of the 37 pairs. Among the ten power estimates above, only the candidate Mount St. Helens integral converges there. The Earth boundary limits these values. Weibull scale is unidentified in five → eight fits, including the candidate at Tajogaite. Its agreement with the power result gives no independent support. The existing [Enco draw warning](../../eruptions/mocho-enco/README.md#volumes-and-geographic-prediction) remains.

**Does exponential extrapolation put less volume in thin beds?** In an exploratory check, use only the seven shared Tambora ranks at 5.657–16 cm and hold each map fixed inside its 5.657 cm line. Beyond it, direct integration gives 29.37 → 64.68 km³ and exponential continuation gives 21.57 → 26.41. Inside, the candidate contributes *less* volume, 22.79 → 19.27. Changing just the tail rule brings the totals to 44.36 → 45.69. At Vesuvius the five shared ranks at 6.73–13.45 cm also give smaller exponential tails (0.55 → 0.75 versus 0.87 → 2.32 direct). These comparisons isolate sensitivity to extrapolation. They cannot establish which thin beds exist.

## Reproduce

Run from the checkout with the [comparison tools](../../src/empirical_isopach/models/README.md#run-a-comparison) installed. The benchmark checks the signed partitions before fitting. Filter the frozen table to `wrapped-angular-covariance` and combine with the new CSV using [the paired test](../../tests/test_competing_models.py). Use each registry slug in the review command.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tephra-isopachs benchmark --model log-radius-gp --reference eruptions --output gp.csv
tephra-isopachs review vesuvius-1631 --model log-radius-gp --reference eruptions --numerics accelerated --output reviews
python -m pytest -q tests/test_log_radius.py tests/test_competing_models.py
```

To inspect the tail comparison, obtain the paired fields with [review.pair](../../src/empirical_isopach/models/review.py) under accelerated numerics. For each grid call [rank_table and select_ranks](../../src/empirical_isopach/thickness_area/contours.py) with the accepted rows. Use the first nonempty screen above. Pass the selected rows and $\sqrt{\pi}R$ to [fit_band](../../src/empirical_isopach/thickness_area/estimates.py). For the fixed-band check intersect the selected indices first. Subtract the outer row’s enclosed volume from the direct integral and compare with the fitted distal volume.
