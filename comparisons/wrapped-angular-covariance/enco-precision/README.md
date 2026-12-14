# How much uncertainty must remain after fitting?

[Registered comparison](design.md) · [All 11,664 targets](variables.csv.gz) · [Central intervals](intervals.csv) · [Survey checks](checks.csv) · [Reproduction](#reproduction)

**The 29 historical surveys leave substantial uncertainty in regional thickness, even if every reported limit could be replaced by its exact reading.** At recorded sites the median lower limit on the ratio of upper to lower 95% interval endpoints is 1.23 using geometry alone and 3.18 using the archived mixture. The corresponding vent factors are 2.67 and 14.65. These are medians of survey summaries. Different surveys can supply the median at different targets.

A factor measures relative precision. An interval from 1 to 4 cm and one from 0.0001 to 0.0004 cm both have factor four. The first calculation fixes the survey layout, reported errors and covariance hierarchy while allowing arbitrary weights across the model's shape and covariance labels. The second uses each stored weight and component covariance. Both hold under the specified Gaussian amplitude hierarchy. A change in mean transport at fixed survey geometry can change the fitted weights, but it leaves the first bound unchanged. Reducing that bound would require a change in the information available or in the covariance model.

![Lower limits on widths in log units for thickness and for the ratio of two thicknesses on one bearing](widths.png)

## Distance and precision

For every survey, take the median over 16 evenly spaced bearings or, in the recorded-site row, the median over the fitted observations. Include point and bounded reports and keep repeated readings. Then give each survey equal weight and take the median across surveys. Values below summarize **endpoint factors** rounded to the displayed precision. The figure instead takes medians in log units. With 16 bearings the two transformations can differ because the median averages the middle pair.

| Quantity | All-label floor | Stored-law floor | Surveys spanning the outer distance |
|---|---:|---:|---:|
| Recorded sites | 1.23 | 3.18 | 29 |
| Vent | 2.67 | 14.65 | 0 |
| Thickness at 1 km | 2.65 | 13.22 | 1 |
| Thickness at 10 km | 1.50 | 13.55 | 22 |
| Thickness at 100 km | 2.77 | 27.02 | 21 |
| Thickness at 300 km | 9.39 | 306.44 | 15 |
| Thickness at 1,000 km | 25.49 | 3,370.71 | 9 |
| Thickness at 1 km divided by vent thickness | 1.053 | 1.127 | 1 |
| Thickness at 3 km divided by thickness at 1 km | 1.41 | 2.79 | 9 |
| Thickness at 300 km divided by thickness at 100 km | 3.99 | 23.97 | 15 |
| Thickness at 1,000 km divided by thickness at 300 km | 5.52 | 33.67 | 9 |

The [bearing summaries](bearings.csv) preserve each range and median by survey. The [cross-survey table](summary.csv) lists all distances and contrasts, including the survey names at the smallest and largest angular medians. Distances are arc lengths in the model's authalic coordinates. A survey can span a radius and have no nearby observation at a particular bearing. For ratios this count concerns only the outer radius.

At 1,000 km the all-label angular medians range from 1.68 at Youngest Toba Tuff to 179.64 at Enco. The stored-law medians range from 5.87 at Youngest Toba Tuff to 341,705 at Fuji. Most surveys stop short of that radius. As a descriptive check made after seeing this contrast, the nine surveys spanning 1,000 km have median factors 4.15 and 65.37 respectively. The group includes different eruptions and survey designs. This comparison cannot isolate the effect of adding distant sites.

The contrast with the smallest minimum width is particularly easy to misread. At 0.1 km relative to the vent, the median all-label bound is only 1.00047. The constant term cancels and neighboring sites share spatial coefficients. This weak constraint allows a narrow interval. It gives no assurance that the fitted interval is narrow, or that vent thickness is well estimated.

## Where the actual intervals lie

The [central interval table](intervals.csv) evaluates the marginal Gaussian mixture directly on the coherent regional field. These are eight separate probes per survey. Each column below takes the median across the 29 surveys at that probe. For the three recorded-site probes, select by increasing arc length with original row as tie breaker.

| Probe | All-label floor | Stored-law floor | Central 95% endpoint factor |
|---|---:|---:|---:|
| Vent | 2.67 | 14.65 | 38.78 |
| Nearest recorded site | 1.68 | 5.78 | 6.81 |
| Lower-median recorded site | 1.23 | 3.17 | 3.47 |
| Farthest recorded site | 1.74 | 4.67 | 5.81 |
| North at 100 km | 2.32 | 26.40 | 80.01 |
| North at 1,000 km | 18.51 | 1,933.50 | $1.57\times10^{17}$ |
| North, 3 km divided by 1 km | 1.41 | 2.61 | 3.71 |
| North, 300 km divided by 100 km | 3.37 | 23.63 | 7,497 |

Enco illustrates why relative uncertainty alone cannot diagnose a large deposit. At 1,000 km north its 95% endpoints have natural logs of about −303 and −7.17 in centimetres. Even the upper endpoint is less than 0.001 cm. Extremely small values reflect model extrapolation below field measurement scales. The absolute magnitude and the angular distribution both matter for volume.

The separate continuous-volume calculation applies after conditioning on every nonconstant coefficient. The 29 all-label factors run from 1.070 at Mazama to 1.259 at Tambora, with median 1.112. The stored-law factors run from 1.228 at Aira–Osumi to 9.844 at Ilopango, with median 1.831. The old central volume intervals from a finite bank of field draws have median factor 8.435. None is narrower than its stored-law floor. Agreement with that one-sided constraint cannot establish adequate sampling of the volume tails.

## Numerical checks

The 3,718 fitted rows include 3,716 distinct positions counted within surveys. There are 252,189 positive stored components in 1,123 covariance groups. The largest entrywise discrepancy in matching stored to reconstructed covariance is below $5.38\times10^{-13}$, with no ambiguous group at the registered tolerance. The independent observation-space check differs by less than $2.80\times10^{-12}$ in variance. The smallest result among the 32 analytically sufficient settings matches the minimum over all 256 in every case. A separate intercept calculation differs by less than $8.26\times10^{-15}$.

All 232 central intervals satisfy both limits. The maximum endpoint CDF residual is below $9.35\times10^{-13}$. The sign check described below had minimum absolute clearance above $1.51\times10^{-12}$ and a maximum total width tolerance below $8.01\times10^{-9}$ in natural log units. Across all targets, the maximum residual in centred mixture probability was below $8.44\times10^{-15}$ and the largest width sensitivity radius was below $2.07\times10^{-11}$. The single-thread survey calculation used about 75 CPU seconds before plotting and testing. These checks concern implementation and precision under the model. They cannot validate its geological assumptions.

## Scope of a minimum width

Intervals are on the natural log scale. If a positive 95% interval has width $w$ in log units, its upper endpoint must equal its lower endpoint times $\exp(w)$ in ordinary units. At a fixed point the variable is regional thickness before local preservation or measurement variation. For a contrast it is the outer thickness divided by the inner thickness on the same bearing. For volume it is the positive integral of the regional field over any fixed positive-area portion of the disk, including the full disk. Each statement concerns one scalar. No simultaneous band across a map is asserted.

The two [registered bounds](design.md) answer different questions.

* **All labels.** Fix the survey geometry, conditional Gaussian hierarchy and the existing log amplitude prior with variance 16. Allow arbitrary uncertainty about the label and the values of censored log readings. Given those values and the label, require the specified conditional Gaussian coefficient law. This includes exact conditioning on the historical events. It excludes selecting labels with knowledge of the remaining latent residuals.
* **Stored law.** Use every positive stored probability and its actual component covariance. Component means may differ. This result need not apply to a posterior that uses other label weights or completion laws.

Write $Y=m+B\beta+\varepsilon$, with $\beta\sim N(0,I)$ and observing noise covariance $K$ independent of the coefficients. The constant column of $B$ is 4. The coefficient covariance $C=(I+B^\top K^{-1}B)^{-1}$ conditions on **all complete readings**. It excludes uncertainty about latent completions. At a scalar coefficient row $v$ the conditional standard deviation is $s=\sqrt{v C v^\top}$. The greatest mass a Gaussian can place in an interval of length $w$ is $H_s(w)=2\Phi(w/(2s))-1$, attained at the mean, with $H_0=1$. Averaging cannot raise the maximum over labels. Thus the smallest $s$ over labels implies a minimum width $2\Phi^{-1}(.975)s$. For the stored law invert the weighted sum of $H_s$ instead.

The variance also minimizes $\|v-h^\top B\|^2+h^\top K h$ over $h$. The common amplitude multiplies the same subset of columns in $v$ and $B$, leaving the intercept and local terms fixed. Increasing that amplitude or the bed noise therefore cannot reduce the minimum. The 32 settings at their smallest values suffice in exact arithmetic. The calculation checks all 256 settings. The original and two altered transport formulas have identical basis functions at fixed support and inner radius. They can still have different posterior weights and means.

### From mass error to width error

The stored concentration limit also admits a numerical sensitivity check. Write $H$ for the mixture of the centred probabilities and $s_{\max}$ for the largest deviation carrying positive mass. For any nondegenerate component, the hazard of the complement $1-H_s(w)$ at $w\ge0$ is

$$
\frac{\phi(z)}{2s\Phi(-z)}\ \ge\ \frac{1}{\sqrt{2\pi}\,s_{\max}},\qquad z=w/(2s).
$$

Indeed $\Phi(-z)/\phi(z)=\int_0^\infty e^{-zt-t^2/2}dt$ decreases with $z$. The mixture hazard is the survival-weighted average of these component hazards. Deterministic components have zero survival already at $w=0$. If all components are deterministic the minimum width is zero.

Suppose the mass error at the reported root is at most $\delta<0.05$. Integrating the hazard between that width and the true root bounds their distance by

$$
\sqrt{2\pi}\,s_{\max}\,\frac{\delta}{0.05-\delta}.
$$

This follows by bounding the difference of log survivals using the smaller survival. If deterministic mass suffices at zero, any excess above the target there requires no change of width. The [variable table](variables.csv.gz) gives this sensitivity radius for the absolute numerical residual plus $10^{-13}$ in probability. The extra allowance is an explicit sensitivity analysis. It does not certify a rounding error bound for the normal CDF or stored covariance. Only the centred mass calculation permits this argument. Arbitrary displaced mixture quantiles require a separate check.

## Continuous volume

Condition additionally on the nonconstant coefficients. The log integral is then the log intercept plus a constant. Its remaining variance is

$$
(1/16+\mathbf{1}^{\top}K^{-1}\mathbf{1})^{-1}
=16/(C^{-1})_{00}.
$$

This also bounds each point log variance from below. The constant cancels from a contrast. The volume bound requires neither a deposition mesh nor any assumption of monotone thinning. It relies on the Gaussian intercept residual with coefficient one in the log integral. The separate independent-volume prior has a related scalar translation within each specified Gaussian centre, but the spatial $C$ above belongs to the amplitude hierarchy.

The historical central volume intervals compare finite draws and numerical integration to continuous population limits. Finite samples can have narrower empirical intervals. The eight additional central intervals at fixed point and contrast targets use direct one-dimensional Gaussian sums over all positive masses. A small CDF residual alone can leave a quantile poorly localized on a plateau. Before the archive calculation we added a second check using scalar complementary error functions and compensated sums. At each proposed endpoint $x$, the CDF residual must be negative at $x-4\times10^{-9}$ and positive at $x+4\times10^{-9}$ in log units, with absolute margins exceeding $10^{-14}$. The [interval table](intervals.csv) gives the smaller absolute margin for each endpoint and the sum of the two endpoint radii as a width tolerance. A manufactured nearly flat mixture fails this check despite zero forward residual. The Gaussian concentration inequality is independent of this numerical width check.

## Reproduction

Restore [the 29 historical inputs and packets](../enco-tail/reproduce.md#restore-the-frozen-evidence). Set the numerical libraries to one thread. From the repository root run

~~~sh
python -m benchmarks.wrapped_angular.enco_precision_study \
  --root "$old" --output "$out/precision"
python -m benchmarks.wrapped_angular.enco_precision_plot \
  --input "$out/precision" --output "$out/precision/widths.png"
python -m pytest -q tests/test_enco_precision.py tests/test_enco_precision_layout.py \
  tests/test_enco_precision_study.py
~~~

The study supports `--resume` after checking each survey's input, packet, source and three result-table fingerprints. The calculations use ordinary floating point without a guarantee of directed rounding. The bounds concern posterior mass under the specified model. Assessing frequentist coverage or geological calibration requires additional evidence.
