# The original Enco model's 97.5th volume percentile is below 10,000 km³

[Registered comparison](design.md) · [Decisions](decisions.csv) · [Method comparison](methods.csv) · [Prior bounds](../enco-convex-volume/README.md) · [Influential labels](ROBUSTNESS.md)

The historical original model gives **between 1.99136% and 2.17272%** probability of a coherent regional volume above 10,000 km³. This places its 97.5th percentile **above 100 and at most 10,000 km³**. The prior calculation left an upper endpoint of one million km³. The improvement concerns a quantile of this model's continuous volume distribution. It does not establish a geological upper limit for Enco.

Two calculations independently clear the 2.5% decision line within the same mathematical argument. One translates the Gaussian coefficients, evaluating a first-moment inequality after shifting their means. The other conditions on one Gaussian coordinate and integrates bounds over that coordinate. They share the posterior, spatial integration bounds and many numerical assumptions. The table uses each updated ceiling only where it improves the inherited conditional limit. All values are percentages rounded upwards. The adverse column includes the final numerical allowance.

| Upper bound on survival at 10,000 km³ | Nominal | Adverse |
|---|---:|---:|
| Earlier analysis | 3.13549% | 3.13550% |
| New unshifted first moment and slope interval | 3.02796% | 3.02796% |
| Best tested translation | 2.17281% | 2.17282% |
| Best integrated projection | 2.24979% | 2.24979% |
| Better limit separately at each label | 2.17272% | 2.17272% |

The combined adverse ceiling clears the target by more than **0.32728 percentage points**. In fact the 97.5th percentile is strictly below 10,000 km³. The positive residual variance of the common Gaussian log amplitude conditional on the other coefficients in every component makes the volume distribution continuous, and its cumulative probability already exceeds 97.5% at the threshold. The mixture still has a very long right tail.

## What remains in the extreme tail

The following consequences were identified after the calculations. They use only bounds on the **same full original posterior**, with the smaller floors and larger ceilings across the two numerical settings. Earlier probabilities come from the [four-threshold table](../enco-convex-volume/decisions.csv). All are conditional on the original data, model and numerical qualifications. They are not frequencies of eruptions in nature.

* The original survival above 100 km³ exceeds 5.02544%. By subtraction, more than 2.8527% of all fields have volumes in $(100,10{,}000]$ km³. Among fields above 100 km³, fewer than 43.3% exceed 10,000 km³.
* Restrict instead to fields exceeding **10,000 km³**. More than **62.6% of this subset exceed one million km³**, and more than 11.1% exceed the volume of Earth. For the first comparison divide the earlier survival floor 0.0136051591867006 by the new ceiling 0.021727169149290532. Thus even the conditional median within this subset is larger than one million km³. Planetary volumes are physically untenable.
* Every percentile from 95 through 97.827 lies above 100 and at most 10,000 km³. These bounds alone leave the 98th percentile unresolved at 10,000 km³. The unrounded lower and upper survival limits straddle 2%.

No percentile of the planar-normalized alternative was recomputed. That model supplies a coefficient and first-moment identity for verification.

## Where the improvement came from

The 4,096 refined labels hold 67.25646% of posterior weight to the precision shown. The remaining 221,696 labels, 32.74354% of weight, contribute about 1.2464 percentage points to the final ceiling. They retain their old bounds. Among the selected labels, 1,142 have an earlier signed sector floor. Every proposed ceiling respects its available floor.

In a post hoc breakdown, labels with a 48 km transport scale account for more than 91.9% of the reduction from the preceding ceiling. These are labels in the fitted model. Their scale is unrelated to a measurement of deposit extent. Applying the new bounds just to the first 17 ranks, keeping the preceding bounds everywhere else, would have sufficed for the 2.5% decision by translation or by the combined method. Projection alone would have required the first 21. These prefix counts use the resulting bounds for interpretation only. The registered experiment retained the full 4,096.

The best nominal translation improves the previous conditional ceiling at 4,013 selected labels. Projection improves it at 2,198. Among these 4,096 labels, translation wins at 3,755, projection at 340 and they tie once. The combined method improves on translation by about 0.94 parts per million in aggregate probability. For translation alone, averaging the diagnostic limits over the same selected labels with all other bounds fixed gives about 0.0217280922, compared with the attained 0.0217280949. This apparent optimization gap is smaller than the adverse allowance. It describes arithmetic on the fixed envelope, without resolving the actual probability to this precision.

## Checks and costs

* No projection was skipped. The largest absolute orthogonality discrepancy was below $4.2\times10^{-16}$. The [32 numerical integrals](controls.csv) on the highest-ranked label at each scale agreed with the required directions. Their absolute quadrature error estimates were below $1.1\times10^{-14}$. The analytical integration upper exceeded each scalar result by at least $2.25\times10^{-7}$.
* The normalized log moment reconstructed from each translated Gaussian agreed with its previous value within $5.0\times10^{-14}$. The largest difference between coefficient-space and observation-space amplitude variances was below $1.2\times10^{-14}$.
* There was no tie at the selection boundary. With ties across repeated shift trials the first maximizing trial supplies the direction. This occurred at 2,197 labels. The minimum over projection grids or directions tied at 93 labels. The complete [label table](labels.csv.gz) records these counts and the optimization gaps.
* The one-thread study took 111.4 CPU seconds, including 96.5 seconds in the spatial and search calculations. An independent arithmetic replay recovered the selection from the full arrays, evaluated the displayed normal-score transformations using the complementary error function and summed positive probability terms. The largest discrepancy across 78,263 checks was below $1.2\times10^{-15}$. A separate readback test initially compared a guarded affine probability to the unguarded value. Its discrepancy of up to $3.99\times10^{-8}$ was explained by the prescribed $10^{-7}$ probit change. The corrected check verifies the guarded and unguarded values separately. This changed no calculation or limit.

## What the calculation uses

The [design](design.md) fixes one threshold and one posterior. The [historical Enco input](../enco-tail/reproduce.md) has 42 observations, including one reported minimum used as a point. With the original crosswind-polar continuation there is no local directional basis in this example. The coherent regional integral covers the entire equal-area disk. The observation model contains regional, spatial and independent variation. The evaluated volume includes only the regional field. A high exceedance probability exposes extrapolation under this model and supplies no independent geological measurement of eruption size.

There are 225,792 covariance and mean combinations, called labels. Within each label the regional coefficients are jointly Gaussian after conditioning on the reported values. We restored each label's original posterior weight, the upper bound from the [preceding comparison](../enco-convex-volume/README.md) and its [sector probability floor](../enco-sector-sums/README.md) where available. We ranked the labels by the possible contribution to the remaining gap, using zero for a missing floor in this ranking. The 4,096 largest contributions received additional calculations. Every label retains its original weight. The unselected labels keep their earlier upper bounds.

At fixed label write the whitened coefficients as $b+LZ$ with $Z$ standard normal and $LL^\mathsf T=C$. The intercept loading is four everywhere, giving an independent common log-amplitude with standard deviation $s=4/\|L^{-1}e_0\|$. Each spatial basis row belongs to a bilinearly weighted combination of the [signed vertex boxes](../enco-interpolation/design.md). The earlier calculation used planar-normalized transport. Adding $4u$ to its log weights restores the original deterministic transport. Translating the posterior by $h=-uL^\mathsf Te_0$ then gives the normalized posterior in the original field coordinates. This second step uses the nonintercept entries of $Ce_0$ as well. The reconstructed log first moment must agree with the previously retained normalized value at every refined label.

### What translation and projection contribute

For a translated posterior let $U(h)$ bound $\log E[V(Z+h)/T]$ from above. Log volume is convex and the slope of its Gaussian quantile as a function of normal score lies in $[s,B]$. Here $B$ bounds the largest spatial loading norm. The [derivation](design.md) uses the support plane of that quantile, the Gaussian probability of a translated halfspace and a convex upper on the integrated first moment. Together these give

$$
\Phi^{-1}P(V\le T\mid\text{label})\ \ge\
\min_{s\le t\le B}\left(\frac{t}{2}-\frac{U(h)}{t}\right)-\|h\|.
$$

Every trial translation gives a valid inequality independently of the search quality. We tried 25 per label, including zero, and kept the largest lower bound on this normal score. An affine minorant of $U$ also limits what *any* translation using these same boxes and this formula can achieve. The resulting column **method_floor** is a lower bound on the best attainable probability ceiling in this restricted procedure. It cannot serve as a lower bound on the actual exceedance probability or on a procedure using more spatial information.

A different calculation fixes a scalar coordinate $Y=v^\mathsf TZ$ orthogonal to the common amplitude. The conditional Gaussian has a shifted mean and reduced covariance. Apply the first-moment calculation again at each value of $Y$ with this reduced covariance. Ehrhard's inequality implies that the probit of the conditional probability of $V\le T$ is concave in $Y$. Thus the straight segments between adjacent lower bounds on this probit are themselves lower bounds. Integrate upper estimates of their survival probabilities with respect to the standard normal law of $Y$. Outside $[-6,6]$ charge the full Gaussian mass. The tested directions come from the largest initial vertex contribution and the gradient at the best nominal translation. Each has two node spacings, 0.25 and 0.125. Take the best limit **after integration**. Conditioning on different coordinates at different nodes would generally give an invalid integral.

The [two-patch checks](patches.csv) show a reason to project. With equal and opposite slopes, the mean gradient orthogonal to the intercept can vanish even though changing that coordinate has a large effect on volume. For a common standard deviation 0.2 and opposite slopes of magnitude 8 in this example, direct integration gives about 3.70% survival. Translation alone gives a ceiling of one, while projection gives a ceiling below 4.43%. This analytical demonstration uses two artificial positive patches. It does not establish that any real deposit has this form.

## Reproducibility

[Sources and hashes](sources.csv) · [Survey](surveys.csv) · [Covariance checks](groups.csv) · [Selected labels](labels.csv.gz) · [Full population](population.npz) · [Calculation](../../../benchmarks/wrapped_angular/enco_projection_study.py)

The population archive uses one-dimensional arrays in native order, with zero-based index $882g+j$ for group $g$ and shape $j$. Ranks start at one. The arrays ending in **weight** and **cap** are log posterior probabilities and log previous conditional bounds. **priority** and **sector_log** are also on log scale. **sector_present** distinguishes a missing comparison from a stored zero floor. The selected rows preserve both direction choices, all four integrated limits, winning translation trial, tie counts and residuals. Projection codes zero through three denote vertex coarse, vertex fine, gradient coarse and gradient fine, in that order. A skipped direction receives the unit ceiling.

The perturbation analysis keeps all preceding input allowances. For new bounds it lowers $s$ by $10^{-8}$, raises $B$ by $10^{-8}$, increases the log mean ceiling by $10^{-7}$ times one plus the translation norm or absolute conditioning coordinate, and increases the translation penalty by $10^{-8}$ times one plus its norm. In both runs lower the resulting probit by $10^{-7}$. Newly proposed probabilities below $\exp(-700)$ are rounded upwards to that value before comparison with the previous log ceiling. Use the larger tiny-term reserve from the current and previous sums and add $10^{-8}$ to an adverse aggregate before taking the minimum with the earlier adverse ceiling. The nominal and adverse calculations must both clear 2.5% by at least $10^{-8}$. These are sensitivity checks in floating-point arithmetic without a directed-rounding guarantee.

The [affine checks](affine.csv), opposing patches and [bin integrations](chords.csv) preceded the historical calculation. A supplemental synthetic negative control initially guessed that using the wrong Cholesky orientation would miss the correct log moment by more than 0.5. It missed by 0.281608376. We replaced that guess with an independent calculation of the exact discrepancy before computing historical probabilities. The correct orientation passed throughout. The [receipt tests](../../../tests/test_enco_projection_study.py) reconstruct the selected set, survival limits, updated mixture totals and final threshold rule directly from the public records.

Use the one-thread environment and historical inputs from the [prior comparison](../enco-convex-volume/README.md), including its [overlap checkpoints](../enco-overlap/README.md). Use a fresh output directory.

~~~sh
python -m benchmarks.wrapped_angular.enco_projection_study \
  --root "$old" --previous "$out/overlap" --output "$out/projection"
python -m pytest -q tests/test_enco_projection.py tests/test_enco_projection_data.py \
  tests/test_enco_projection_study.py
~~~

Only the first command requires historical packets and a previous numerical checkpoint.
