# How far does fallout extend beyond the survey?

## Distal transport trend

**Primary publication model.** Use `angular-reach+transport-trend` for maps, area curves, the four volume calculations and catalogue predictions. The [smooth revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/423f1c8759b8e223332656d777b3a476961e9214) restored natural outlines but lost much of the [earlier narrow model’s](https://github.com/siyulai21/tephra-fallout-isopachs/tree/864029bc0109e3aae2ceeec2078479e1199b2324) skill beyond the survey. The transport trend transfers broad changes in thinning across well-sampled directions. Sharp crosswind structure still requires [replicated transects](#training-evidence-and-weights). Read [the coverage and extrapolation warnings](../OUTPUTS.md) before using a volume.

### Second choice, smooth narrow

Use **`angular-reach+smooth-narrow`** as the first comparator for future changes. This is the [smooth revision](#where-narrow-transport-changes-angular-reach) of Angular Reach with narrow transport. Its crosswind test requires replicated transverse contrasts. Where that evidence is absent it retains original Angular Reach. The earlier unconstrained narrow fit produced 316 deep bends on 92 levels. [Count bends and affected levels separately](../ADDING_METHOD.md#quantifying-contour-shape).

Both preferred methods preserve sharp upwind thinning in wide protected sectors and give the same St. Helens crosswind fit. Both clear the deep inward bend screen for the standard levels in the development comparison. The transport trend leads on distal prediction and geographic loss. Smooth narrow has a small advantage on quadrant loss and better distal loss on 14 surveys, including Youngest Toba Tuff. The ordering reflects the combination of field review and predictive evidence. We keep the same primary method across eruptions, including cases where its score is worse. [Paired smooth-narrow folds](../../comparisons/smooth-narrow.csv) · [Transport-trend folds](../../comparisons/transport-trend.csv)

### Prediction beyond the survey

These 38 surveys informed development. Use equal weights for eligible folds within each survey and then for surveys. Use natural-log cm for point errors and interval widths. Loss is negative log predictive density for a measured log bed. Lower is better. Compare 886 withheld measurements in the distal test. Score 76 minima, 109 upper limits and 117 intervals as separate events.

| Distal test | Original Angular Reach | Early narrow | Smooth revision | Transport trend |
|---|---:|---:|---:|---:|
| Measured loss | 1.752 | 1.547 | 1.707 | 1.583 |
| Mean absolute error of regional median | 1.213 | 0.991 | 1.166 | 1.072 |
| Mean signed error of regional median | −0.798 | −0.592 | −0.733 | −0.630 |
| Mean absolute error of new-bed median | 1.185 | 0.976 | 1.140 | 1.051 |
| Coverage at nominal 95% | 83.0% | 88.9% | 83.9% | 88.1% |
| Mean width at 95% | 4.941 | 4.168 | 4.973 | 4.806 |
| Minimum / upper / interval loss | 2.166 / 0.722 / 2.603 | 1.842 / 0.574 / 2.555 | 2.132 / 0.724 / 2.620 | 1.906 / 0.616 / 2.588 |

The trend recovers 78% of the lost measured score and 54% of the lost regional point accuracy, using the smooth-to-early difference as denominator. Measured loss improves in 22 surveys, worsens in 14 and ties in two against the smooth revision. The corresponding counts for point error are 25, 11 and two. Across the 36 changed surveys alone, loss falls from 1.682 to 1.551 and point error from 1.145 to 1.046. Removing El Reventador, Pirehueico and Tambora as well still lowers loss from 1.475 to 1.411. Mean loss reduction ranges from 0.095 to 0.132 when dropping any single survey.

**Limits of the gain.** Of 663 measurements at least 1 cm thick, misses fall from 141 to 123. Of 223 thinner ones, false positives rise from 44 to 53. Beyond four times the outer training radius only 31 of 49 measurements fall within the 95% interval. Point error there remains 4.345 against 3.212 for early narrow. Youngest Toba Tuff (YTT) has the largest loss increase against the smooth revision (2.141 to 2.297). El Reventador has the largest reduction (4.245 to 3.030), yet all 14 withheld measurements are below 1 cm and only six lie in the interval. All 51 training observations in the Tambora distal split are minima. Several historical reports share a reporting convention.

**Other holdouts.** Against the smooth revision, mean geographic loss falls from 1.346 to 1.337 and 95% coverage rises from 92.1% to 92.7%. Only 15 surveys improve, 21 worsen and two tie. Excluding Fuji and Pirehueico reverses the gain to a 0.003 loss increase. Quadrant loss rises from 1.877 to 1.882, with coverage moving from 89.1% to 89.3%. Five surveys improve, 14 worsen and 18 tie. Hudson has no eligible quadrant split. The distal gain does not establish better prediction in unvisited directions.

### How the correction works

1. Rebuild both support tests from training rows in every split. Where repeated crosswind contrasts qualify, use the smooth revision unchanged. This includes the full and distal fits at St. Helens and Calbuco. Elsewhere, merge the original Angular Reach arcs wider than 120° containing zero or one interior training ray. Preserve the complete original law in these arcs. With fewer than four distinct nonzero directions or complete protection, return the original fit.
2. Fit original Angular Reach and its narrow component. At each distinct training bearing sample the difference in **latent log medians** (narrow minus original) at $0.5R,R,2R,4R$, where $R$ is the outermost training radius in the physical equal-area chart. Omit rings reaching the antipodal rim. These predictions supply no new observations.
3. Average over rings with normalized weights proportional to $\exp[-\log_2^2(r/r_j)]$. For bearings use $K(d)=\exp[4(\cos d-1)]$. Divide each bearing’s weight by the sum of kernel weights at that bearing to reduce the influence of dense traverses. Divide the resulting weights by $\sqrt{(\sum w)^2+0.25^2}$ to attenuate weak angular support. Call the average $D$.
4. Use the [clipped cubic](#keeping-distal-changes-out-of-empty-sectors) to raise a gate $g$ from zero at each protected edge to one over the next 60° or half the remaining span, whichever is smaller. Multiply factors for separate arcs. If a transition spans less than the kernel scale of 0.5 radians, attenuate its peak by the same cubic of the span divided by 0.5 radians. Fade at both poles over the smaller of 48 km and $R/4$.
5. Set $\delta=g\,r^4/(r^4+R^4)\,\log(4)\tanh(D/\log(4))$. The median can change by at most a factor two at $R$ and four farther out. With original and narrow latent medians $a,b$ on the log scale, shift the two laws by $\delta$ and $\delta+a-b$. Pool probabilities with narrow weight $g/2$. This gives the same regional median $a+\delta$ for scoring and contouring. Apply the same shifts to the new-bed laws, keeping each component’s local scatter and measurement error. The [implementation](../../src/empirical_isopach/models/wrapped_angular/trend.py) provides predictive marginals only.

We tested alternative caps, tapers and weights on these exposed data. Aligning the narrow distribution to the original median alone left regional point error unchanged and lowered loss only to 1.675. Putting a shrinking bound inside the saturation function introduced bends on the Minoan 16 cm and Toya 32 cm contours. Bounding the trend before tapering eliminated those bends.

### Geometry and field support

The [38 published plates](../ADDING_METHOD.md#published-contours-across-38-eruptions) contain 224 levels chosen by the publication rule. At 2% of each loop’s perimeter, eight inward bends reach 20° across seven displayed levels. None reach 45°. Six outward turns reach 90° on six levels. Review these alongside the [survey gaps, station conflicts and volume estimates](../../eruptions/README.md).

Compare all 233 eruption–level pairs at full, intermediate and proximal scales using the [same map screen](#results-across-38-surveys). The trend applies the shift to the same parent grids. Against direct estimates at stations the maximum interpolation and screening discrepancy for the 36 changed fields is under 0.013 log₁₀ cm. This is a station check only. We also refit seven surveys and checked selected tips and flanks on 0.25° bearings, bracketing each crossing at five radii. The finer check confirms expansions of about 331 km at B-Tm, 283 km at Aso-4, 39 km at Hunga and 28 km at Askja. The largest shift in the checked windows is 4.1 km at Fuji, 1.2 km at Hudson and 0.026 km at Vesuvius 1631.

- **Shape.** Like the smooth revision, the trend has 10 main loops turning inward at least 20°, none reaching 45° and six turning outward at least 90° over 2% perimeter chords. The largest increase in the inward angle is 0.38° at Mazama. Askja’s 1 cm tip turns outward another 9.95°. No standard main loop reaches 45° inward even with 1% or 5% chords. No new off-vent grid maxima appear at or above 0.1 cm.
- **Thin tail.** Across 114 additional comparisons at 0.1, 0.25 and 0.5 cm, four deep inward bends persist on three levels at the 2% scale. Two occur at St. Helens (0.1 cm) and one each at Calbuco (0.1 and 0.25 cm). Calbuco still has a separate 0.5 cm loop. The broader 5% chords capture a stronger waist at Taupō (43° to 48° inward) and a sharper tip at B-Tm (89° to 97° outward), both at 0.25 cm.
- **Sparse flanks.** In all 21 full surveys where Angular Reach stretches the field, crossings in the widest gap match original Angular Reach within $10^{-9}$ km on the common 240 bearings. The northwest Hudson flank and southern Vesuvius 1631 reach stay fixed. The latter remains geologically questionable. The St. Helens 1 cm line retains 410.9 km at 69° and 9.8 km southwest. All 52 distal predictions retain the smooth fit and its 40/52 coverage.
- **Site agreement.** Across 12,595 qualifying fitted site–level pairs, misses fall only from 1,577 to 1,573. Thinner measured beds inside rise from 701 to 703 and bound conflicts from 170 to 173. At Pirehueico, SD6-101 and MC5-CU15 measure 80 and 75 cm where the trend gives about 33 and 30 cm. Held-out gains need not carry over to a fully conditioned map.
- **Extrapolation.** B-Tm’s 1 cm tip advances from 1,651 to 1,982 km with the last site at 1,310 km. The integral of the median rises from 31.3 to 38.9 km³. On 36 survey-majority ranks the exponential, power and Weibull fits give 41.0, 292.9 and 238.8 km³. Hunga’s 1 cm outline advances up to 39 km southeast across water. Tajogaite has no angular stretch, yet the thinner radial tail brings the integral from 0.141 to 0.069 km³. A coastline gives no evidence that fallout stopped there. Ten median integrals change by over 10%. Treat the median integrals as model-dependent estimates. Independent distal observations would test the extrapolation. A joint volume interval requires a coherent spatial law.

### Reproduce the trend comparison

Use the [signed folds](../../comparisons/transport-trend.csv) and compare to [original Angular Reach](../../comparisons/angular-reach.csv). We refit 223 training sets including all 38 distal splits. In 97 other splits (10 geographic and 87 quadrant), all test sites lay in fully protected sectors. We reused original Angular Reach scores there after checking the ordered training and withheld IDs, both hashes, absence of crosswind activation and zero shift and mixture weight at all withheld sites. The unchanged observation policy fits minima at face value and restores bounds for scoring. For the regional point metric, compare the latent median from each training fit to withheld measured log thickness. Use the noisy law with the withheld log standard deviations for density, coverage and interval width. Run the map command for each survey and repeat without the transport option for original Angular Reach. The CLI defaults to the published transport trend. Add `--baseline wrapped-angular-covariance` to reproduce the historical reference.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tephra-isopachs benchmark --model angular-reach --transport transport-trend \
  --reference eruptions --output trend.csv
tephra-isopachs review reventador-2002 --model angular-reach \
  --transport transport-trend --baseline wrapped-angular-covariance --numerics accelerated --output trend-maps
~~~

## Localized transport for the wrapped family

**Use for prediction experiments. Keep the released maps.** Deposits can thicken downwind and change direction. An angular pattern near the vent can provide little information about the shape several hundred kilometres away. Two opt-in resolutions of the [regional covariance](../../src/empirical_isopach/models/wrapped_angular/geometry.py) let the field change across distance. Both work with the wrapped model, [sparse flanks](../../src/empirical_isopach/models/sparse-flank.md) and Angular Reach. All three keep their earlier behaviour without an override.

- `localized-transport` combines [dispersed transport](dispersed-transport.md) with overlapping windows on log radius. Its path loss is nonnegative. At radius $r$ and bands $B=3,12,\ldots,12288$ km, keep the seven radial transitions at unit amplitude, including their continuation inside the physical nearest training radius $a$. Use separate windows proportional to $\exp[-(\log_4(\sqrt{r^2+9}/B))^2]$ for angular variation. Normalize their vector to unit length to prevent a variance trough between bands.
- For orders $m=0,\ldots,8$ normalize masses proportional to $(2-\mathbf{1}_{m=0})\exp[-(mp/2)^2/2]$. Multiply each window by the square root of the mass, amplitude $A$ and the paired sine and cosine at order $m$. Use $A,p\in\{1,2\}$ in the existing mixture. Apply $h^m$ with $h=r\sqrt{1-(r/R)^2}/\sqrt{r^2+9+a^2}$ and Earth rim $R$. At zero order use just $h^2$. Directional effects taper at both poles and weaken inside a large sampling gap around the vent.
- `narrow-transport` adds a scale for coherent crosswind variation. Use four windows $\exp[-(\log_2(\sqrt{r^2+9}/B))^2]$ with centres at 96, 192, 384 and 768 km. These windows fade outside that range. Pair orders 1–32 with normalized masses proportional to $\exp[-(m/10)^2/2]$, amplitude 2 and the same taper with $12^2$ replacing $9$. This permits a secondary maximum on a narrow fan without specifying a bearing, station or eruption.
- Preserve the original [angular stretch](#what-the-model-assumes) for Angular Reach only. Apply it to the regional coordinates for both training and prediction. Full-survey Tajogaite has no qualifying gap, so the stretch is off there. Sparse flanks instead attenuate angular deviations and add residual features. Apply the dispersed vent-relative variance bound to all features together. For each new transport component the prior expected Gaussian multiplier relative to the vent is at most ten. Individual draws remain unbounded. In those components the physical transport envelope still holds because the stretch only increases radius and the fitted flank penalty is nonnegative.

Local scatter, observation policy, physical area and signed partitions stay fixed. Fit minima at face value and restore qualifiers for scoring. Neither variant treats blank areas as zero. Packets v10 and v11 store the two wrapped resolutions. A fitted angular deformation or sparse flank remains restricted to prediction and map review. Unmodified fits keep their original packet formats. For the three-harmonic sensitivity, retain the first two angular orders and pool all higher pointwise variance at order three after tapering. This keeps each location’s marginal variance fixed.

## Where narrow transport changes Angular Reach

**Use the original field unless measurements resolve a narrow plume.** The previous variant could follow short fluctuations anywhere outside a large empty sector. This created a deep notch on the north side of the St. Helens 1 cm line and pulled its 2 cm tip through a group of thinner sections. The [revised predictor](../../src/empirical_isopach/models/wrapped_angular/reach.py) limits where the narrow component can influence the distribution. It changes predictions and scores before contouring. No smoothing is applied to the lines.

### Training evidence and weights

1. Use measured beds away from the vent. At repeated coordinates take the median log thickness for this test alone. Keep every accepted row and its usual treatment in the fits. A centre needs at least two distinct locations **on each side**, each 4°–22.5° away, within a factor 1.2 in chart radius and at most half as thick.
2. Require a pair of such centres at least 96 km out, with a radius ratio of at least 1.5 and bearings within 15°. Their radial neighbourhoods cannot overlap. Retain every distal centre with such a partner. With none, return original Angular Reach exactly. Include an inner centre below 96 km only if its bearing is within 22.5° of a retained direction.
3. For circular separation $d_j$ in degrees, use the [clipped cubic $S$ and empty-sector factors](#keeping-distal-changes-out-of-empty-sectors) below. Take a mean over distal centres for $F$ and over aligned inner centres for $I$ (zero if absent).

$$
F=S(r/96-1)\,\mathrm{mean}_j\,S((60-d_j)/22.5)
$$

$$
I=\mathrm{mean}_j\left[S((30-d_j)/22.5)\, S((1-|\log_2(r/r_j)|)/0.75)\right]
$$

Start the narrow weight at $[F+(1-F)I]S((R-r)/48)$, taking $I=0$ at the vent. Multiply by the empty-sector factors. Pool the two predictive distributions with this weight, including for withheld bounds. No eruption name, external wind or preferred compass direction enters the rule. Crosswind evidence is a spatial pattern. Nearby stations may share errors and a gap may reflect access.

### Results across 38 surveys

These are **development results**. We used St. Helens and Calbuco to choose the thresholds, then fixed them for the comparison with [previous narrow transport](https://github.com/siyulai21/tephra-fallout-isopachs/tree/864029bc0109e3aae2ceeec2078479e1199b2324) and original Angular Reach. Only these two full surveys activate the revision, with 64 distal and three inner centres at St. Helens and 17 distal and no inner centres at Calbuco.

| Diagnostic | Original Angular Reach | Previous narrow | Revised narrow |
|---|---:|---:|---:|
| Largest loop turns inward ≥20° | 10 | 112 | 10 |
| Inward ≥45° | 0 | 92 | 0 |
| Outward ≥90° | 5 | 85 | 6 |
| Missed measured or minimum readings across levels | 1,608 | 1,216 | 1,577 |
| Thinner measured beds inside | 701 | 574 | 701 |
| Upper-limit or range conflicts | 170 | 123 | 170 |
| Mean measured distal loss | 1.752 | 1.547 | 1.707 |
| Distal coverage at nominal 95% | 83.0% | 88.9% | 83.9% |

Compare 233 eruption–level pairs, the union of the three regional doubling ranges, including minor loops. B-Tm has no 1,024 cm loop in the original or revised field. Count turns only on existing loops. Inspect the complete outlines and intermediate and proximal views. Measure turns using chords spanning 2% of the perimeter on each side, with 500 equally spaced points. Count 12,595 qualifying site–level pairs, including those outside a frame. The site counts reuse beds and assess the fitted maps. Distal loss and coverage use held-out beds.

- **St. Helens.** The 1 cm inward turn falls from 83.6° to 12.6°. The 2 cm outward turn falls from 134.3° to 44.7°. On the previous 240 bearings alone the revised turns are 12.55° and 45.29°. The long 1 cm tip still turns 93.8° over this span. The waist near 74° is credible. [DZ20_6 and WH12](../../data/audits/mount-st-helens-1980/reinspection/field-sites.csv) measure 0.60 and 0.50 cm at 136 and 195 km, followed by 1.65 and 1.55 cm at JD8 and SW379 farther out. The 4 cm line retains a field-supported detached patch. Its two loops together enclose only seven of 30 qualifying sites. JD11 remains low at 1.91 against 7 cm.
- **Distal retention.** The 1 cm contour reaches 410.9 km at 69° and 9.8 km southwest. It keeps the same 29 of 39 qualifying sites beyond 100 km as previous narrow, including 21 of 30 beyond 200 km. It loses one nearer minimum, USGS-259-B4 at 35 km. All 52 withheld bed medians and 95% interval endpoints agree with previous narrow to relative tolerance $10^{-8}$. Measured geographic, quadrant and distal losses are 1.619, 3.342 and 2.326. Quadrant coverage is still only 62.6% at nominal 95%.
- **Calbuco.** The 1 cm fork and 78° notch disappear. The same 15 of 70 qualifying beds remain outside. Predictions below 1 cm still affect the integral. Distal measured loss rises from 1.680 for original Angular Reach to 1.975 and coverage falls from 93.5% to 83.9%. A repeated contrast does not guarantee a predictable lobe.
- **Other surveys.** The revised radii match the original at common bearings in every survey’s largest gap. The smooth northwest Hudson flank, broad southern Aso-4 shoulder, questionable southern Vesuvius reach and shoreline-truncated Tajogaite survey retain their original geometry. Also retained are Aira’s vent indentation, Campanian waist, Novarupta shoulder, Tambora and Taupō bends and the pointed Askja and Fuji tips. Smoothness alone cannot establish their accuracy.

**Use as the second choice.** Against previous narrow the revised distal loss worsens in 24 surveys, improves in 13 and ties at St. Helens. The largest losses of skill are at El Reventador, Pirehueico and Tambora. Against original Angular Reach, mean measured geographic loss falls from 1.362 to 1.346, quadrant loss stays 1.877 and the distal gain depends on St. Helens. Distal minimum loss changes from 2.166 to 2.132, upper-limit loss from 0.722 to 0.724 and interval loss from 2.603 to 2.620. Test additional narrow plumes and access gaps independently before generalizing.

The revised St. Helens median integrates to 0.841 km³ (coarsened 0.838). Exponential, power and Weibull fits on 23 survey-majority ranks give 0.754, 9.716 and 0.705 km³. Calbuco gives 0.453 directly and 0.353, 1.108 and 1.108 km³ on 33 ranks. The power sensitivity and lack of coherent draws from the pool preclude a volume update.

**Reproduction.** Use the [transport commands](#run-the-transport-tests) with only `--model angular-reach` and omit `--case` for all surveys. Omit `--transport` for the original. Repeat at the linked revision for previous narrow. Rebuild support inside each training split. Of 320 signed splits, 14 activate. Refit all 16 splits for the two affected surveys and reuse the [original scores](../../comparisons/angular-reach.csv) for the 304 identical fits after checking input and split hashes. For previous narrow compare all 38 distal folds, reusing the 17 identical narrow wrapped fits without angular deformation. The earlier scores below refer to the linked revision.

For exact maps use `review` for each survey and variant. The command reports support in `support.json`. Use 193 radii and 240 bearings, increased to 720 bearings for active revisions to resolve distant tips. For the catalogue screen use up to 1,024 systematic posterior midpoints for previous narrow outside St. Helens and up to 2,048 for original fits without deformation. The largest previous narrow station discrepancy against direct evaluation is 0.034 log₁₀ cm including interpolation. This cannot bound errors between stations. Both active revisions use the full mixtures.

## Mount St. Helens, 18 May 1980

This section records the previous narrow experiment. See [the current Angular Reach results](#results-across-38-surveys) above.

**Distal prediction improves, with substantial undercoverage.** Train on 154 of the [206 accepted records](../../eruptions/mount-st-helens-1980/README.md) and withhold the 52 most distant measurements. Each entry compares the original model to the same model with narrow transport. Loss is mean negative log predictive density for a measured log bed, lower is better. Geographic and quadrant results give eligible folds equal weight.

| Predictor | Geographic | Quadrants | Distal | Distal beds within 50% | Within 95% |
|---|---:|---:|---:|---:|---:|
| Wrapped | 2.500 → 1.548 | 3.012 → 1.882 | 4.291 → 2.293 | 4 → 17 | 18 → 40 |
| Angular Reach | 2.373 → 1.648 | 3.342 → 3.340 | 4.352 → 2.326 | 2 → 18 | 18 → 40 |
| Sparse flank | 2.303 → 1.543 | 2.701 → 2.050 | 4.214 → 2.294 | 4 → 17 | 18 → 40 |

For wrapped, mean absolute error in natural log cm falls from 3.54 to 1.70. The bed median is closer on the log scale at 47/52 sites and undershoots 38, down from 50. Eleven measurements still exceed the new 97.5th percentile, including nine on the [Missoula traverse](../../data/audits/mount-st-helens-1980/reinspection/README.md) and TBUNKNOWN near Butte. Some Montana thicknesses share a loading calibration. Only JD21 falls below the 2.5th percentile. Other evidence can fare worse. Sparse flank geographic interval loss rises from 4.24 to 4.34.

**The distant maximum remains too weak.** With all sites included, regional medians at [JD10, JD11 and JD12](../../data/audits/mount-st-helens-1980/reinspection/field-sites.csv) rise from 0.47, 0.46 and 0.43 cm to 1.89, 1.89 and 1.72 cm. After withholding all three together, those estimates fall to 1.80, 1.79 and 1.63 cm. The beds measure 2.67, 7 and 4.44 cm. These sites are closer to the vent than the 52 withheld above. At Ritzville the predicted A to F thickness ratio rises from 2.85 to 69. It should exceed 400. A measures 4 cm against 1.91 cm, F less than 0.01 cm against 0.028 cm.

**Keep the released reconstruction provisional.** At measured and minimum stations, the number of direct regional medians below 1 cm where the bed reaches that threshold falls from 39 to 10 of 104. Misses at 2 cm rise from 18 to 23 of 59. At 4 cm they fall from 30 to 16 of 30, but the prediction stays below 8 cm at all eleven beds that thick. Review the 1, 2 and 4 cm lines at all three scales, including detached loops outside the normal display criteria. The 1 cm reach grows from 172 to 443 km, with a sharp indentation where the eastern lobe meets the broad southwest extension. A separate 4 cm patch east of the vent has field support. The tiny vent loop misses the thick northeast transect. The [Angular Reach correction](#keeping-distal-changes-out-of-empty-sectors) removes the southwest expansion.

The largest survey gap spans 182° and accounts for 29.3% of the narrow wrapped median integral, up from 2.6%. Sparse flank puts 21.4% there. For plain narrow wrapped the grid integrates to 1.548 km³ and quadrature gives 0.770, 1.551 and 3.754 km³ for the pointwise quartile maps. The conditional 95% draw interval is 1.10–18.70 km³. The 13 survey-majority ranks give 1.095 exponential, 3.308 power and 1.058 Weibull. The infinite-plane power tail diverges. Reject a volume revision.

Individual narrow draws were poorly resolved on the old integration grids. At 65,536 draws per population the worst discrepancy reached 8.04%. For these draws increase the two radial orders from 12 and 20 to 20 and 32, with 192 and 288 bearings. At the same population size the worst discrepancy falls below 0.0005%. The unchanged 1% criterion passes at 4,096 draws per population. The independent larger run gives 1.10–19.01 km³. These checks address integration accuracy alone.

### Keeping distal changes out of empty sectors

The founder flagged the southwest expansion. In original Angular Reach the 1 cm radius at 225° is 9.8 km. The broader localization gives 15.0 km. Initial narrow Angular Reach gives 38.2 km. Even adding just the narrow residual to the old basis moves that flank in a pilot. Refitting the shared parameters lets distant observations change predictions on the opposite side.

**For Angular Reach with narrow transport only**, fit original and narrow Angular Reach to the same training rows. [Pool their predictive distributions](../../src/empirical_isopach/models/wrapped_angular/reach.py) before scoring or taking medians. Apply the weight to probabilities and densities, including censored events. Let $S(t)=u^2(3-2u)$ for $u$ clipped to $[0,1]$ from $t$. Use the original four-bearing minimum and only actual empty arcs wider than 120°. For an arc of width $L$ and angular distance $d$ outside its nearest edge (zero within), multiply the narrow weight by

$$
1-S((L-120°)/60°)\,[1-S(\min(r,R-r)/48)\,S(d/\min(60°,(360°-L)/2))].
$$

Here $r$ is physical chart radius in km and $R$ is the Earth rim. Start at weight one. Direction fades out near both poles. An empty half-circle keeps the original prediction throughout that gap. A radial cutoff alone leaves the weight at one, as on the complete Tajogaite survey. The rule conserves the original uncertainty in a large gap without claiming that the wind is known. This pool supplies marginal predictions only. It has no joint volume interval.

- Across all 122 grid bearings inside the St. Helens gap from 133.1° to 315.0°, all three contour radii match original Angular Reach. The 1 cm line returns to 9.8 km southwest and stays at 410.9 km along 69° toward Ritzville. The gap contribution falls from 0.290 to 0.011 km³ (21.2% to 1.2%). The median grid integrates to 0.914 km³, with a coarser grid giving 0.902. Sixteen survey-majority ranks give 0.793 exponential, 1.272 power and 0.785 Weibull. These are exploratory. The 1 cm line still turns inward by 84° about 43 km east and 44 km north of the vent. The corrected 4 cm loops miss 23/30 thick sites versus 15 before pooling.
- Initial narrow Angular Reach gave 1.474 geographic, 1.897 quadrant and 2.294 distal loss. Pooling retains the distal coverage gain but quadrant coverage at nominal 95% falls from 96.4% to 60.3%. Geographic minimum loss rises from 0.268 to 1.263. Withhold a lobe and the training bearings can mimic an upwind sector. At Aso-4 hiding CSH1 and U1429B reduces the two bed medians from 9.7 and 13.1 cm before pooling to 5.2 and 7.5 cm against 32 and 27 cm observed. The same rule preserves the original northwest Hudson radius and also the questionable southern Vesuvius extension. Its Vesuvius measured losses are 1.052 geographic, 1.267 quadrant and 1.387 distal. Keep the correction optional.

All St. Helens results here are development evidence. An initial two-window experiment covered 39/52 with wrapped but predicted only 0.96 cm at JD11. After seeing that result we chose the shorter, overlapping windows using the complete map and a JD10–12 omission. The 52-bed test was already exposed. Keep the [Ritzville transect](../../data/audits/mount-st-helens-1980/reinspection/VOLUME-CHECK.md) out of fitting. Some of its fields may overlap the site survey.

## Catalogue test of the broader resolution

The first attempt in [PR 283](https://github.com/siyulai21/tephra-fallout-isopachs/pull/283) changed extrapolation only beyond sampled distances. It preserved station predictions but lost to the released fit on all three designs. We dropped it. Before the next run we fixed the broader resolution and required better measured prediction on all three designs, tighter extreme tails and numerical convergence. Compare released wrapped with Angular Reach using localized transport across all 38 exposed surveys at `600da09a`. This comparison includes several simultaneous changes. It cannot attribute a gain to the gap rule alone.

| Design | Measured | Minimum | Upper | Interval | 50% coverage | 95% coverage |
|---|---:|---:|---:|---:|---:|---:|
| Geographic | 1.357 → 1.270 | 1.613 → 1.384 | 0.919 → 0.868 | 2.818 → 2.703 | 49.9 → 52.3% | 91.7 → 93.5% |
| Quadrants | 1.827 → 1.649 | 1.395 → 1.247 | 0.648 → 0.593 | 2.949 → 2.892 | 42.6 → 48.5% | 89.4 → 93.1% |
| Distal | 1.783 → 1.594 | 2.185 → 2.004 | 0.690 → 0.668 | 2.732 → 2.605 | 43.2 → 45.6% | 83.5 → 85.2% |

All 320 refits passed numerical checks. Score each evidence class separately, averaging by eligible fold then survey. There are 10,461 repeated test rows. Measured loss improves in 29/38 geographic, 27/37 quadrant and 29/38 distal comparisons. Each mean improvement survives dropping any one survey. YTT distal loss rises by 0.295. Coverage remains below 95% in every design.

**Geological review fails.** Inspect 232 doubling levels across three scales. Use full 193 × 240 grids for Vesuvius 1631, Enco, Hudson, Aso-4, Tajogaite, St. Helens, Tambora, Hunga, El Reventador, Neltume, Kikai and Minoan. Screen the other 26 with 97 × 120 grids and 1,024 systematic posterior midpoints ordered by stored group and then shape. At mapped stations the maximum difference from a full-mixture direct evaluation is 0.015 log₁₀ cm. That check says little about unseen areas. At matching grid resolutions, missed measured or minimum site-level pairs fall from 1,600 to 1,374 of 12,586. Inward turns ≥20° over 2% of the largest loop on each side rise from 10 to 57. At full resolution Kikai 64 cm and Minoan 8 cm still turn inward by 113° and 108°. The El Reventador 1 cm line excludes the vent.

- Vesuvius 4 cm turns from 133.5° to 97.5° and shortens south from 54.1 to 26.3 km. The 16 cm line recovers ten readings, but 8 cm misses 17/41 instead of 3/41. Disabling the stretch alone gives 36.5 km south and **the same 17 misses**. The median grid integrates to 1.137 km³. Nine bracketed ranks give 0.462 exponential, 40.26 power and 0.560 Weibull. Reject the power extrapolation.
- Hudson’s northwest 4 cm reach falls from 54.3 to 44.0 km with the stretch, still above the published 29.8 km. With southwest Aso-4 cores CSH1 and U1429B withheld together, the stretch lowers predictions from 17.0 and 22.3 cm to 10.2 and 13.4 cm. They measure 32 and 27 cm. A broad gap over water can hide substantial fallout.
- Of 32,768 coherent Vesuvius volume draws, none exceeded a million km³. Five did under original Angular Reach. The conditional central 95% interval is 0.384–36.25 km³, still implausibly broad. Enco passes refinement at 0.550–84.91 km³. The released Enco warning stands.
- Repeat the [known-deposit challenge](#hiding-known-fallout) with seeds 72437 and 72438. With the main lobe hidden, the released fit misses 7,227 of 50,198 true inclusions, original Angular Reach 8,587 and localized Angular Reach about 9,608 using the midpoint screen. Excess inclusions are 2,493, 1,858 and 1,917. With sparse opposite spokes misses decline from 1,688 to 447 but excesses rise from 3,584 to 5,624. Missing bearings alone cannot resolve transport.

## Narrow transport across surveys

Changing only the transport of the wrapped parent improves measured distal loss from 1.783 to 1.538, with gains in 26/38 surveys. The mean reduction is 0.197 without St. Helens. Askja 1875 and Youngest Toba Tuff worsen by 0.525 and 0.431. Measured coverage rises from 43.2% to 49.6% at nominal 50% and from 83.5% to 89.1% at nominal 95%. Minimum loss falls from 2.185 to 1.802 across 17 eligible surveys, upper-limit loss from 0.690 to 0.545 across 16 and interval loss from 2.732 to 2.563 across 23. All 38 distal fits pass numerical checks on the same splits, with 1,188 withheld records. The full 320-fold comparison and catalogue-wide visual review above concern the broader resolution. The three-family narrow comparison covers only St. Helens. The new Angular Reach comparison above covers all 38.

## Run the transport tests

Use the [original controls](#reproduce-the-comparison) and fresh destinations. To check narrow transport across the catalogue, run the second benchmark without `--case` and retain just `--model wrapped-angular-covariance` and the distal rows. Fit each complement independently. The same options work with `review` for one model at a time.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tephra-isopachs benchmark --transport localized-transport --model angular-reach \
  --reference eruptions --output localized.csv
tephra-isopachs benchmark --transport narrow-transport --case mount-st-helens-1980 \
  --model wrapped-angular-covariance --model angular-reach --model sparse-flank \
  --reference eruptions --output helens.csv
tephra-isopachs review mount-st-helens-1980 --model angular-reach \
  --transport narrow-transport --numerics accelerated --output helens-review
tephra-isopachs fit mount-st-helens-1980 --transport narrow-transport \
  --numerics accelerated --output helens-narrow
~~~

## Original Angular Reach

The CSV, plate, tests of the original scores and reproduction instructions below refer to [600da09a](https://github.com/siyulai21/tephra-fallout-isopachs/tree/600da09a47cb6dc519d5946307625c9cbdf429e7).

**Keep angular reach experimental.** At Vesuvius in 1631 it shortens the southern 4 cm radius by 14 km and keeps the same three misses at 8 cm. It also loses the last station inside the 16 cm line. In known deposits it can erase a real hidden lobe. The [published reconstruction](../../eruptions/vesuvius-1631/README.md) remains provisional. Neither fit establishes the wind or a reliable whole-deposit volume.

[Original implementation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/600da09a47cb6dc519d5946307625c9cbdf429e7/src/empirical_isopach/models/wrapped_angular/reach.py) · [Paired scores](../../comparisons/angular-reach.csv) · [Tests](../../tests/test_angular_reach.py)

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

These commands reproduce the original comparison at `600da09a`. They still select the original transport unless you supply `--transport`. Install the package, use one BLAS and OpenMP thread per process and choose fresh output paths. The [benchmark](../../src/empirical_isopach/models/benchmark.py) verifies the reference input and ordered split identities before refitting. The released command for a principal fit is unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tephra-isopachs benchmark --model wrapped-angular-covariance --model angular-reach \
  --reference eruptions --output reach.csv
tephra-isopachs review vesuvius-1631 --model angular-reach --numerics accelerated \
  --reference eruptions --output reach-maps
```

For each slug use `models.review.pair` for the two physical grids. Compute [contour areas](../../src/empirical_isopach/thickness_area/contours.py) with `rank_table` and refit the principal band with `fit_band`, testing `survey-majority` then `site-brackets-only`. For the Vesuvius tail check use `RegionalField.from_fit`, `Deposit(regional, None, regional.coherent())` and [joint_volumes](../../src/empirical_isopach/models/wrapped_angular/integrate.py) with standard settings. For the three influence tests omit CSV row 21, 9 or 74 respectively (header is row 1), then recompute the prior, posterior and withheld bed distribution including noise. These diagnostic refits and grids remain separate from released packets.

**Next test.** Replace the distinction between exact and nearly repeated rays with a continuous measure of survey coverage. Require evidence on thickness at comparable radii or on search opportunity before using it to shorten a flank. Retest concealed lobes, positional uncertainty and coastline truncation on new layouts. Retain unsampled sectors as uncertain until field evidence distinguishes access from rapid thinning.
