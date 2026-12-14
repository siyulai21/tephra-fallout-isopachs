# What radial uncertainty does to thickness before fitting

[Registered design and derivation](design.md) · [Survey geometry](surveys.csv) · [Summary by distance](distances.csv) · [All component profiles](profiles.csv.gz) · [Still-air comparisons](still-air.csv.gz)

**Median thickness can fall with distance even as mean thickness rises.** In the still-air example below, the median ratio of thickness at 300 km to thickness at the vent is 0.157. The mean ratio is 11.93. Subtracting the Gaussian contribution to the log mean makes the mean ratio 0.157, but cuts the median ratio to 0.00205. A different prior on residual variation keeps the median unchanged and reduces the mean ratio to 0.495.

![Still-air radial thickness. One comparison changes the median by centering the lognormal mean. The second leaves the median unchanged by restricting variation from the vent.](comparison.png)

These are properties of a **prior**. The calculation uses positions and vents from the [historical 29 surveys](../enco-tail/reproduce.md#restore-the-frozen-evidence) to set the inner continuation and support. No measured thickness, threshold, measurement error, likelihood or posterior weight enters. All three transport laws share the residual calculation. Their original log trends differ. This study makes no inference about a particular deposit's size or which prior is best for prediction.

## The original transport remains unstable

Changing only the treatment of Gaussian residuals cannot remove the original model’s [known tail failure](../enco-tail/README.md) in the examples tested here. In each historical survey geometry, **the archived prior assigns at least 1/192 probability to a bulk volume larger than Earth**. This lower bound holds for the original residual law, for either centering, for either regularity level below and for their equal mixture. The arithmetic concerns a reference sphere with the WGS84 surface area. Such a volume in a volcanic model is a failure of extrapolation.

The [proof](design.md#can-either-mechanism-remove-the-archived-transport-instability) needs only the portion of the prior with 192 km source scale, 30 km reach and eccentricity 0.98. The weight of this portion is $1/(4\times6\times4)=1/96$. All bearings, angular dilution branches, noise settings and residual parameters count. The branch probabilities vary by design but sum to the original shape weight.

- In a 1° sector from 800 to 900 km in equal-area disk radius, aligned with each shape’s own bearing, the original log trend in cm exceeds 76.43 throughout. The sector covers 1,483.53 km². Neither prescribed centering can subtract more than 16.366 log units in any geometry.
- The area-averaged Gaussian residual, including the intercept, is nonnegative with probability at least one half. On that event Jensen's inequality alone gives more than $1.81\times10^{24}$ km³ from the sector. That is over $10^{12}$ times the reference volume. No independence across the sector is assumed.
- The [same sector test](wedge.csv) is inconclusive for both revised transport laws. The zero lower bounds there supply no evidence of safety. A prior lower bound also cannot be carried into a fitted model. Conditioning on actual survey data can change the relevant probabilities by many orders of magnitude.

## Which mean is being changed?

For one model component write $Y(x)$ for prior regional thickness, and $G(x)$ for the ratio of the transport trend on the physical scale at $x$ to its value at the vent. Let $v$ be variance of the spatial Gaussian term in log units, excluding the constant global intercept. Define $b^2$ as variance of the log residual **difference** from the vent. At a fixed intercept the expected log thickness equals the log of the component median. Integrating over the centered global intercept gives the same log median as setting it to zero. Write $v_0$ for the spatial variance at the vent.

| Quantity | Multiplier relative to its reference |
|---|---|
| Mean thickness divided by median thickness at a fixed intercept | $\exp(v/2)$ |
| Ratio of mean thicknesses at location and vent, divided by $G$ | $\exp(\Delta)$ with $\Delta=(v-v_0)/2$ |
| Mean of the within-field location-to-vent thickness ratio, divided by $G$ | $\exp(b^2/2)$ |

The median of the within-field ratio is exactly $G$. Marginalizing the log intercept with standard deviation four multiplies only the first entry by $\exp(8)$. The other entries can differ because the vent and surrounding field share random coefficients. Their difference on the log scale is the covariance with the vent minus the vent variance. For a survey with an unsampled center this can have either sign. Nothing here identifies a median of a mixture over transport shapes.

Outside the unsampled center the radial contribution and the wrapped angular contribution add to

$$
\frac{A^2}3 \left(\sum_j t_j^2\right)
\left(1+\sum_{m=1}^3 h_s^{2m}/m^{2p}\right).
$$

The cumulative transitions $t_j$ become active at increasing distances. The angular taper $h_s$ vanishes at the antipode. A separate local term applies to four survey designs with positive directional support. For the other 25, doubling amplitude $A$ multiplies the log variances by four and raises both mean multipliers to the fourth power. This determines why the two amplitude groups below are presented separately.

## How far into the sampled region does it matter?

In each paired entry the first value uses amplitude 1 and the second uses amplitude 2. Each number is the median of 232 individual multipliers, one for each survey, source scale and power, with equal weight. “In span” counts surveys where the stated distance is between the nearest and farthest station. It says nothing about sampling on any particular bearing. Each site's distance is an arc on the authalic sphere. The three survey-specific rows use the actual minimum, median and maximum arc of that survey's recorded positions.

The final two columns give the upper 97.5th percentile divided by the median for a location-to-vent ratio within one geometry. The corresponding lower multiplier is its reciprocal. The alternative uses the exact equal-mixture quantile for that geometry. These descriptive medians of spread factors do not form a field interval.

| Distance | In span | Ratio of means multiplier | Mean of ratio multiplier | Mean of ratio with regularity prior | Original spread | Revised spread |
|---|---:|---:|---:|---:|---:|---:|
| Nearest | 29 | 1.07 / 1.32 | 1.03 / 1.12 | 1.03 / 1.11 | 1.62 / 2.51 | 1.61 / 2.41 |
| Median | 29 | 1.76 / 9.38 | 1.68 / 7.91 | 1.44 / 2.33 | 7.34 / 53.9 | 5.30 / 12.5 |
| Farthest | 29 | 3.57 / 162 | 3.38 / 131 | 1.89 / 3.31 | 21.3 / 454 | 9.05 / 19.5 |
| 0 km | 0 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| 1 km | 1 | 1.00 / 1.01 | 1.00 / 1.00 | 1.00 / 1.00 | 1.04 / 1.09 | 1.04 / 1.09 |
| 3 km | 9 | 1.04 / 1.15 | 1.02 / 1.09 | 1.02 / 1.08 | 1.50 / 2.25 | 1.49 / 2.18 |
| 10 km | 22 | 1.19 / 2.01 | 1.17 / 1.90 | 1.15 / 1.52 | 3.03 / 9.21 | 2.82 / 6.04 |
| 30 km | 24 | 1.48 / 4.74 | 1.47 / 4.57 | 1.34 / 2.05 | 5.58 / 30.5 | 4.45 / 10.4 |
| 100 km | 21 | 2.29 / 27.6 | 2.18 / 22.5 | 1.62 / 2.76 | 11.5 / 133 | 6.82 / 15.7 |
| 300 km | 15 | 3.25 / 111 | 3.06 / 87.6 | 1.83 / 3.20 | 18.7 / 351 | 8.58 / 18.8 |
| 1,000 km | 9 | 4.44 / 389 | 4.38 / 366 | 2.03 / 3.55 | 29.0 / 841 | 10.2 / 21.1 |
| 3,000 km | 3 | 5.54 / 942 | 5.48 / 900 | 2.15 / 3.73 | 37.1 / 1,379 | 11.1 / 22.3 |
| 6,000 km | 1 | 5.57 / 965 | 5.50 / 913 | 2.15 / 3.73 | 37.3 / 1,390 | 11.2 / 22.3 |
| 10,000 km | 0 | 4.44 / 389 | 4.20 / 311 | 2.01 / 3.51 | 27.7 / 765 | 10.0 / 20.9 |
| 15,000 km | 0 | 3.17 / 101 | 2.97 / 77.4 | 1.81 / 3.16 | 18.0 / 324 | 8.43 / 18.5 |
| 19,000 km | 0 | 2.77 / 58.7 | 2.58 / 44.6 | 1.73 / 2.99 | 14.9 / 222 | 7.73 / 17.4 |
| Antipode | 0 | 2.75 / 57.2 | 2.57 / 43.5 | 1.72 / 2.99 | 14.8 / 218 | 7.70 / 17.3 |

The [station summary](station-summary.csv) covers 3,718 historical rows and 3,716 distinct positions counted separately by survey. Repeated rows retain their multiplicity. The four designs with nonzero local support were Askja, El Chichón, Sakurajima An-ei and Minoan. The support rule uses distinct positions.

- Both proposed centerings decrease the component median at **all 59,488 combinations** of station row, scale, amplitude and angular power. The subtraction based on the ratio of means is larger on 59,480 combinations and smaller on eight.
- Compute the share of station rows in each survey and geometry first, then average equally over the surveys and geometries. Under this weighting, subtracting $\Delta$ more than halves the median in 63.48% of cases and reduces it by more than a factor of ten in 23.45%. For $b^2/2$ the corresponding shares are 58.46% and 21.46%.
- At 1,000 km both adjustments more than halve the median in all 464 combinations of survey and geometry. At 1 and 3 km the ratio of means multiplier is **below** one in 38 and 14 combinations, respectively. These reversals fall inside unsampled centers. The smallest is 0.954 at 3 km for the Aso-4 geometry.

## A regularity prior avoids a mandatory median adjustment

The two deterministic centerings subtract $\Delta$ or $b^2/2$ from the log trend so that the corresponding mean ratio equals $G$. This shifts all log quantiles by the same amount without narrowing their spread. In the still-air reference the two subtractions agree because the vent has no spatial residual. In the power 1 example shown above, the centered median ratio rises again from $1.50\times10^{-8}$ at 10,000 km to $3.60\times10^{-8}$ at the antipode as angular variance disappears.

For a different sensitivity, shrink each residual coefficient vector **toward its value at the vent**, using the [specified contraction](design.md#counterfactuals). This preserves each component's log median and its vent distribution, while reducing mean-square differences across the field. The first derivative at the vent stays fixed. Covariances between places change. At fixed regularity level $F$, the new mean within-field ratio cannot exceed $F G$. The equal prior on $F=2$ and $F=10$ gives a cap of $6G$. None of these cap values is a geological calibration.

The cap applies only to the mean **within-field** ratio. For the farthest Aso-4 station at 3,061 km, scale 3 km, amplitude 2, power 2 and $F=2$, the mean within-field ratio is $1.839G$ while the ratio of means is $2.147G$. A cap of two still allows the mean to rise with distance. In the still-air panel, 60 of 96 geometry and reach combinations have a mean exceeding the vent on at least one of 13 fixed positive distances, under either cap or their mixture as well as under the unmodified covariance. The median decreases strictly. For power 2 in the 192 km stress case, the 300 km median ratio is again 0.157 and the original mean ratio is 8.85.

The two alternatives therefore change different features of the field. Regularization constrains heterogeneity where the prior accumulates large distal contrasts. It could suppress real heterogeneity too. A future comparison would need predictive coverage, known-volume controls and tests of those constraints against actual distal observations.

## Numerical checks and reproduction

The [radial formula](../../../benchmarks/wrapped_angular/enco_radial_prior.py) independently solves for the angular spectrum by bisection. The [comparison](../../../benchmarks/wrapped_angular/enco_radial_study.py) computes coefficient vectors directly in geographic coordinates under every transport mode. It checks all variance terms, the vent cross-covariance, and contractions at each station and profile distance. The [maximum discrepancies](checks.csv) are below $4.4\times10^{-13}$ in variance units and $2\times10^{-16}$ in mixture CDF. The [sector check](sector-checks.csv) evaluates every dilution branch, each of 16 transport bearings and both extremes of unresolved upwind variance. Additional tests use separate Gaussian quadrature and scalar inversion.

In the first replay, evaluating $A/\sqrt3$ and $\sqrt{A^2/3}$ separately could give a spurious positive variance at the vent below $10^{-29}$. The published calculation assigns the identical coefficient vector to both sides there and tests the exact point mass. Across all 8,112 profile rows the absolute change in any recorded value was below $1.1\times10^{-14}$. Every individual station sign count and both factor thresholds were unchanged. The inequalities are exact in real arithmetic. The checks use binary64 arithmetic and cannot certify rounding.

Restore the [historical inputs and single-thread environment](../enco-tail/reproduce.md#restore-the-frozen-evidence) then run

~~~sh
python -m benchmarks.wrapped_angular.enco_radial_study --root "$old" --output "$out/radial"
python -m benchmarks.wrapped_angular.enco_radial_plot \
  --source "$out/radial/still-air.csv.gz" --profiles "$out/radial/profiles.csv.gz" \
  --summary "$out/radial/distances.csv" --output "$out/radial/comparison.png"
python -m pytest -q tests/test_enco_radial_prior.py tests/test_enco_radial_study.py
~~~

The study command requires the historical registry and input CSVs only. The tests use the published files and synthetic controls without downloading any archive. The full profiles use natural logs for fields with a log prefix or infix. Variance and covariance columns refer to the regional residual in log units. Halfwidths are offsets on the log scale. Exponentiate to obtain spread factors. The summary table reports multipliers on the original scale. The study used 13.9 CPU seconds and the summary and figure used 3.7 CPU seconds in the single-thread environment.
