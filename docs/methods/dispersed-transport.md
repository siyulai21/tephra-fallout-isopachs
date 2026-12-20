# Dispersed transport for distal fallout

**Experimental, 19 December 2026.** The new fit reduced the size of distal errors and removed two sources of extreme amplification in the wrapped model. It still predicts too little at most distant stations. It can miss a broad deposit even when numerical checks pass. Use it for sensitivity analysis. The [published reconstructions](../../comparisons/principal-volumes.csv) keep their existing method and phase definitions.

## How much did predictions change?

We refit the released `local-direction` and candidate `dispersed-transport` models on identical [distal splits](../../comparisons/distal-tails/PLAN.md). The 35 surveys at `24e9d953` include individual units as well as whole deposits. There were 1,123 withheld records. No contour, withheld thickness or test location entered the training geometry. Compare [both fits by survey](../../comparisons/distal-tails/transport.csv).

| Test set | Map | Too thin | Mean signed log error | Mean absolute log error | Beds inside 95% interval |
|---|---|---:|---:|---:|---:|
| All measured | Released | 576/848 | −0.741 | 1.158 | 732/848 (86.3%) |
| All measured | Dispersed | 575/848 | −0.487 | 0.908 | 750/848 (88.4%) |
| Earlier 33-survey comparison | Released | 568/823 | −0.774 | 1.182 | 708/823 |
| Earlier 33-survey comparison | Dispersed | 563/823 | −0.510 | 0.924 | 725/823 |

The earlier subset excludes Hunga and Satsuma because the [exponential comparison](../../comparisons/distal-tails/README.md) lacked usable curves. Error is $\ln(T_\mathrm{map}/T_\mathrm{measured})$ using the median primary field interpolated on the ordinary 193 by 240 polar grid. The geometric mean prediction/measurement ratio rose from 0.48 to 0.61. Only **one fewer bed** was underpredicted overall. Direct evaluations at the sites give nearly identical pooled errors and the same counts.

The intervals describe a **new bed** including scatter. We checked inclusion against both quantiles and the predictive CDF. Mean interval width in log units fell from 4.80 to 3.54, the 95% interval score (width plus 40 times distance outside) from 9.89 to 6.56 and mean negative log density from 1.70 to 1.52. **Neither model attains 95%.** Coverage fell by one bed each at Mazama, Pinatubo C, Tajogaite and Tambora. The candidate covered only 2/7 at Pirehueico and 13/26 at Pinatubo C.

- Weighting surveys equally changes mean signed error from −0.690 to −0.490 and coverage from 86.3% to 88.0%. Dropping each survey in turn leaves a pooled signed change of +0.141 to +0.292 and at least nine extra beds covered. These are dependence checks on an exposed benchmark.
- Absolute error fell in 25 of 35 surveys. At Mount St. Helens it fell from 3.63 to 1.74. At Aso-4 it rose from 1.20 to 1.68. On the original [26-point Tambora input](../../data/inputs/tambora-supplied-observations.csv) it rose from 0.55 to 1.01 with a positive bias. A smaller pooled error cannot establish transfer to a new eruption.
- We fitted reported minima at the stated value and restored qualifiers only for scoring. The number of map predictions satisfying 53 lower bounds rose from 11 to 14. It stayed at 93/107 upper bounds and 26/115 intervals. Summed negative log event probabilities changed from 110.48 to 100.04, 35.99 to 35.41 and 295.74 to 302.06 respectively. Interval performance worsened. These records do not enter the measured scores.

## Where the volume tail moved

Each row below uses **all** sites again, with the same Earth quadrature, two draw populations and refinement tolerances. Entries give the median and central 95% interval of coherent integrals in km³. The final column compares the largest draw in each final sample. It is sensitive to sample count.

| Target | Released | Dispersed | Largest draw, released → dispersed |
|---|---:|---:|---:|
| Mocho Enco | 1.81 [0.524, 3,095]† | 2.93 [0.745, 30.63] | $9.34\times10^{18}$ → 639 |
| Aniakchak 1931 T1 | 0.066 [0.0255, 1.88] | 0.115 [0.0344, 1.13] | $1.31\times10^{16}$ → 138 |
| Veiðivötn 1477 | 10.23 [3.67, 56.46] | 12.24 [4.31, 51.76] | 583 → 299 |

† Released Enco failed refinement. Its reported endpoint is unstable. All 35 candidate fits and draw sequences passed their numerical tests. Across surveys the median ratio of the upper endpoint to the median fell from 4.24 to 2.63. The ratio rose in five surveys and the absolute upper endpoint rose in 15. The largest of 249,856 final candidate draws was about 9,977 km³ at Sakurajima An-ei. Rare large multiples of the median remain. Geological plausibility does not follow from numerical stability.

**Known totals expose a failure.** On the [synthetic controls](../../benchmarks/wrapped_angular/calibration_design.py), both methods covered the 21 km³ secondary lobe in the sector gap (seed 191411). Over three seeds and two survey extents the released intervals covered the diffuse 50 km³ field six times and the candidate five times. At seed 72437 the inspected candidate interval was 18.03–37.62 km³. [Doubling the broad component's scale](../../benchmarks/wrapped_angular/calibration_identifiability.py) at fixed central thickness raises the total to 121.31 km³. With identical sites, noise and detection rule, **both methods missed all six**. The candidate gave 18.64–38.70 km³ on that inspected layout. These paired scenarios share data-generating features. They cannot calibrate coverage rates.

## What prevents amplification?

The [released transport](wrapped-angular-covariance.md#regional-thickness) can give a positive downwind exponent near the vent. A second hazard arises when unconstrained variation in log thickness translates to large multiplicative shifts. The v9 fit changes both priors before conditioning. It uses the existing angular dilution, training support, noise likelihood, shape grid and coherent sampling.

With source scale $s$, reach $L$, eccentricity $e$, $q=\sqrt{s^2+r^2}$ and tapered along-fan distance $d$, set

$$
z=\frac{q-s}{L(1-e)}(1-e d/q),\qquad
T_0=100(s/q)^2\int_0^\infty e^{-\kappa z}e^{-\kappa}\,d\kappa
=\frac{100(s/q)^2}{1+z}\ \mathrm{cm}.
$$

Inverse-square spreading with a unit-mean exponential distribution of attenuation rates allows slowly thinning material to persist. This is an effective mixture without identified grain classes. Since $|d|\le q$, $z\ge(q-s)/L$. Angular dilution only decreases thickness. The mean trend before the Gaussian correction is everywhere at most its source value and its radial envelope decays at least as fast as $r^{-3}$.

Let $b_0$ be the Gaussian basis at the vent, including the radial continuation inside any gap. Replace $b=b_0+\delta$ by

$$
b_* = b_0+\frac{\delta}{\sqrt{1+\lVert\delta\rVert^2/A^2}},
\qquad A=\sqrt{2\ln F},\quad F=10.
$$

The intercept cancels in the difference. For standard normal prior coefficients $w$, the expected correction to a vent-relative ratio, $E[\exp((b_*-b_0)^Tw)]$, is at most $F$. This constraint preserves a positive semidefinite covariance and the local slope at the source. Conditioning can shift the mean. There is no clipping of predictions or draws.

### Bound on the retained posterior mean volume

Extending the radial envelope to infinity and using $r\,dr=q\,dq$ gives an upper integral $U=2\pi s^2\ln(s/L)/(1000(s/L-1))$ in km³ for $s,L$ in km. Use the continuous limit when $s=L$. In a retained Gaussian component $j$ with coefficient mean $\beta$ and covariance $C$, expand the lognormal moment at $b_0$ and bound its linear and quadratic increments separately. Subscript $D$ excludes the intercept.

$$
\ln E[V_j]\le \ln U+b_0^T\beta+\tfrac12 b_0^T C b_0
+A\lVert(\beta+C b_0)_D\rVert+\tfrac12 A^2\lambda_{\max}(C_{DD}).
$$

[The implementation](../../src/empirical_isopach/models/wrapped_angular/integrate.py) averages the bounds on the volume scale with retained weights. At Enco, T1 and Veiðivötn the respective bounds are about 4,062, 641 and 104,152 km³. By Markov's inequality the conditional probability of a volume above $10^{12}$ km³ is below $4.1\times10^{-9}$, $6.5\times10^{-10}$ and $1.1\times10^{-7}$ respectively. This loose diagnostic applies to continuous regional integrals in the retained approximation. It excludes screened components and any separate source excess. Lognormal support remains unbounded. No claim follows about extreme geological quantiles, quadrature error or infinite-plane extrapolations of separately fitted thickness–area laws.

## How the candidate was chosen

Development began at `64fc7558` with fixed folds, two prior factors and a tapered gamma mixture. We sought smaller absolute pooled bias and fewer undershoots on both measured sets with no loss in mean absolute error or predictive coverage. We also required resolved volume intervals with smaller upper/median ratios on the three named targets and checked broad deposits. We added ring and inverse-square spreading **after seeing the first outcomes**. These results support a provisional option. Independent validation requires new surveys and stronger evidence about far-field extent.

| Trend | $F$ | Native mean signed error | Too thin / 848 | Covered / 848 | Upper km³ Enco / T1 / Veiðivötn |
|---|---:|---:|---:|---:|---|
| Tapered gamma | 2 | −0.894 | 655 | 710 | 5.17 / 0.55 / 27.77 |
| Tapered gamma | 10 | −0.757 | 618 | 723 | 7.58 / 0.21 / 35.58 |
| Ring | 2 | −0.243 | 501 | 769 | 456 / 64 / 240 |
| Ring | 10 | −0.218 | 478 | 774 | 1,024 / 87 / 459 |
| Inverse square | 2 | −0.558 | 595 | 736 | 17.02 / 0.78 / 43.93 |
| Inverse square | 10 | −0.487 | 575 | 750 | 28.26 / 1.10 / 50.14 |

The pilot table uses the original sampling factor throughout. The gamma trend uses $100(s/q)^3(1+\alpha q)/(1+\alpha s)$ and the ring uses $100s/q$, each multiplied by $(1+z/2)^{-2}$ with $\alpha=1/[L(1-e)]$. Gamma worsened coverage. Ring improved site scores but gave very large upper endpoints. A stronger inverse-square constraint ($F=2$) increased undershoots. We kept one global choice across all eruptions.

### Reproducibility of coherent draws

An Enco refit on a clean installation exposed a numerical sensitivity. Coefficient covariances differed by less than $3\times10^{-15}$, but the eigensolver chose different directions. With the original factor the largest draw changed from 1,853 to 911 km³. The upper endpoint changed from 28.26 to 28.34 km³. Replaying the same saved coefficients in both installations reproduced the second result.

V9 now uses the symmetric square root $Q\sqrt{\Lambda}Q^T$ for $C=Q\Lambda Q^T$. This preserves the Gaussian law and removes dependence on eigenvector signs and rotations within equal eigenspaces. It changes the particular draws at a fixed seed. The full Enco refits agreed at the precision shown, including the maximum, with Python 3.12.14 and SciPy 1.18.1 on both installations (NumPy 2.4.6 with pandas 3.1.1 for the table, NumPy 2.5.5 with pandas 3.1.2 for the check). We reran all candidate volumes and synthetic controls with the symmetric factor. The shift from 28.26 to 30.63 km³ illustrates the remaining finite-sample uncertainty. Released protocols retain their original factor.

## Reproduce the comparison

From an [installed checkout](../../README.md), use fresh output paths. The v9 posterior stores the selected model. `earth-integrals.json` includes the natural log of the regional mean bound in km³ and an extrapolation warning. To run just one case use

```sh
tephra-isopachs fit mocho-enco --transport dispersed-transport --numerics accelerated --output results/enco-dispersed
```

The [benchmark](../../benchmarks/compare_transport.py) checks survey editions, the training and test IDs and disjoint sites for each distal fit. It evaluates only the grid nodes needed for interpolation. `--only` accepts one or more field slugs. For a full replay run

```sh
mkdir -p results/transport
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in local-direction dispersed-transport
do
  python -m benchmarks.compare_transport "results/transport/$mode.csv" --transport "$mode"
  python -m benchmarks.compare_transport "results/transport/$mode-full.csv" --transport "$mode" --volume
  python -m benchmarks.compare_transport "results/transport/$mode-controls.csv" --transport "$mode" --controls
done
```

The released refits recovered all 1,123 archived CDF values within $3\times10^{-11}$ and the original fitting-scale log scores within $3\times10^{-10}$. Rescoring withheld minima as lower bounds changes the scoring rule for those 53 rows.

The [table](../../comparisons/distal-tails/transport.csv) joins distal metrics to full-survey volume statistics by eruption and mode. `native_` uses the primary field evaluated exactly at a site. Weight survey means by `measured` to pool them. `nll` is the negative log density of observed **log** thickness. Qualifier columns sum event counts and losses. `passed` checks the numerical fit to training sites. `low`, `median`, `high`, `peak` and `mean_bound` are volumes in km³. `stable` checks refinement of full-survey draws. `peak` is the maximum over both final populations. The bound only applies to dispersed transport.

The released volume columns use each case's archived `earth-integrals.json` at `64fc7558`. Both sets of distal forecasts and all candidate volumes were refit with the accelerated backend. Released original synthetic results come from [archived trials](../../comparisons/wrapped-angular-covariance/calibration/synthetic/trials.csv). Extended controls were refit for both methods. Two specialist checks examined the split and scoring rules and the analytical envelope. All results here are development evidence.
