# A test of volume recovery under incomplete surveys

The question is whether the wrapped model recovers the total bulk fallout volume from an incomplete survey. A secondary question is whether geographic agreement at an isopach or in a sampled region also implies accurate volume. This document fixes the designs and scores before the new model runs. The earlier [frozen experiment](../known-volume.csv) is a separate development set.

The unit of comparison is a survey of a specified synthetic field. All scenarios are stress tests. Three layouts share four field families, multiple reporting policies reuse the same readings, and the field families are deliberately chosen. Counts describe these particular tests. They cannot establish coverage for a population of real eruptions.

## Independent fields

Put the vent at latitude 47° on the WGS84 authalic disk. Radius $r$ in kilometres is the equal-area radius from the vent, with maximum $D$ equal to twice the authalic Earth radius. Bearing $u$ is clockwise from north. For a pulse of bulk volume $V$ in km³, let $x=r/L$, $a(r)=b+\delta+\omega r/(r+50)$ and $k(r)=K r(1-r^2/D^2)/(r+15)$. Angles in formulas are radians. Thickness in centimetres is

$$
T(r,u) = \frac{10^5 V x^{p-2} e^{-x}}{2\pi L^2\Gamma(p) P(p,D/L)}
\frac{\exp(k(r)\cos(u-a(r)))}{I_0(k(r))}.
$$

Here $P$ is the regularized lower incomplete gamma function and $I_0$ is the modified Bessel function. The angular multiplier averages to one on each circle. Integrating $10^{-5}T r$ over the disk gives $V$ exactly, with fraction $P(p,r/L)/P(p,D/L)$ inside radius $r$. Each field sums the listed thicknesses. These analytical functions and their normalization are independent of the reconstruction's mean, covariance and numerical volume solver.

| Field | V (km³) | p | L (km) | Offset δ (°) | Turn ω (°) | K |
|---|---:|---:|---:|---:|---:|---:|
| Single | 24 | 2 | 30 | 0 | 0 | 6 |
| Fork | 22 | 2 | 36 | 0 | 72 | 10 |
| Fork | 15 | 2 | 64 | 0 | −74 | 9 |
| Fork | 8 | 2 | 120 | 0 | 150 | 1.3 |
| Secondary | 11 | 2 | 19 | 0 | 0 | 7 |
| Secondary | 10 | 11 | 22 | 22 | 0 | 16 |
| Diffuse | 25 | 2 | 28 | 0 | 0 | 6 |
| Diffuse | 25 | 2 | 1,250 | 52 | 0 | 0.8 |

The single pulse gives a straight fan. Fork spreads into two turning branches and has a broad third component. Secondary includes a separated maximum, with radial volume density for its second pulse peaking at 220 km. Diffuse puts half the volume into a long, thin tail. These shapes isolate statistical failure modes. No eruption mechanics or frequencies are inferred from them.

## Matched surveys

For each PCG64 seed 72437, 191411 and 333667, draw a common orientation $b$ uniformly over the circle. Draw eight ring radii by multiplying 4, 8, 16, 32, 64, 128, 256 and 512 km by independent $\exp(U[-0.18,0.18])$ factors. On each ring place one site uniformly within each of twelve 30° sectors. The first sector centres on $b$. Add independent normal noise with standard deviation 0.40 to log thickness to represent local bed scatter. All fields share a seed's layout, noise and omission ranks. Each repetition changes that block together. Measurement error supplied to the model is zero. Survey coordinates are rounded to $10^{-6}$ km in the equal-area chart and noisy log thickness to ten decimal places before reporting.

| Arm | Reporting and sampling |
|---|---|
| inspected | Keep all 96 sites. A bed below 0.2 cm supplies an upper limit of 0.2 cm. Record thicker beds exactly. |
| detected | Lose all the upper limits. Only measured positives are available. |
| count-control | Keep as many sites as in detected, using a random permutation of all sites and retaining the original upper limits where selected. |
| capped | Use inspected, but describe every bed at least 100 cm thick as a 100 cm minimum. Apply the project's point-at-minimum fitting rule. |
| random | From inspected, randomly remove three sites per ring. |
| sector | From inspected, remove all sites within 45° of $b$. This deliberate gap follows the primary bearing. |
| truncated | From inspected, remove the two outer rings. |

Compare detected with inspected and count-control, capped with inspected, random with inspected, and sector and truncated with random. Sector and random preserve the same count per ring. Truncated and random have the same total count. The count-control for detected uses the observed sample size, so it cannot match every spatial feature of selective detection.

## Estimation and scoring

The baseline is local-direction. Two predeclared candidate modes are normalized-transport and tapered-advection. Use the same inputs for every model. Fit only retained readings with the production all-site fitter, including the 4,096-proposal bound correction per population when bounds occur. Pass no truth, mask name, omitted site, pulse parameter or total volume to fitting. Keep model revisions identified by source hashes. These tests become development evidence for any subsequent tuning.

The primary point error is $|\log(\widehat V/V)|$, where $\widehat V$ integrates the pointwise median map. Also retain the signed log error. For a central 95% interval $[l,h]$ from integrated coherent draws, report inclusion of $V$, log width and the interval score on log volume

$$
\log(h/l)+40\max\{0,\log(l/V),\log(V/h)\}.
$$

Lower scores reward sharper intervals while penalizing misses. Compare arms and models with signed paired differences, first entry minus comparator. Give each shape and seed equal weight within an arm. Report the signed error beyond the farthest fitted radius as a fraction of the true total. Keep Q99, maximum and counts above 10,000 km³ and 1,000 times each run’s draw median. These thresholds flag extreme simulations only. All draws remain in the calculation.

Use the production numerical checks. Require retained screen mass ≥0.99998, maximum expectation propagation residual below $3\times10^{-6}$, minimum relative effective sample size ≥0.1 and log evidence spread below 0.1. Map integrals at the three pointwise quartiles must each change by less than 1% between the two annular rules. Refine 256, 1,024, 4,096, 16,384 and 65,536 draws per population until all three whole-field quantiles pass. For the 2.5th, 50th and 97.5th percentiles require relative changes below 12%, 6% and 12%, and differences between populations below 15%, 8% and 15%. Require every draw to change by less than 1% between spatial rules. Show all failures, retain their estimates as provisional and separate converged counts. For paired summaries give both the complete results and comparisons restricted to pairs where both pass.

Independently evaluate latent thickness on two scrambled Sobol grids, each with 2,048 points, using scrambles 75109 and 91397. Transform uniform $u,v$ to radius $r=8[(1+D/8)^u-1]$ and bearing $2\pi v$. Weight by $2\pi r(r+8)\log(1+D/8)/2048$. Record the area-weighted intersection over union of true and median-map footprints at 0.5, 1, 8 and 32 cm. Measure the fraction of area with true thickness ≥0.5 cm inside its pointwise latent 95% interval. Report means and absolute differences across scrambles. Score volume against the exact analytical total using the production integrals. These grids supply a separate diagnostic for spatial agreement and quadrature sensitivity.

The [generator](../../../benchmarks/wrapped_angular/calibration_design.py), [scores](../../../benchmarks/wrapped_angular/calibration_metrics.py) and [design receipt](design.json) fix the synthetic trials. Subsequent extensions or fitted changes need a separately identified assessment.
