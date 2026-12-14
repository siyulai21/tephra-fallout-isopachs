# Where the large Pirehueico expectation enters

[Study design](pirehueico-design.md) · [Tilt derivation](design.md) · [Component subsets](pirehueico-subsets.csv) · [Numerical checks](pirehueico-checks.json) · [Refinement history](pirehueico-refinement.csv)

**The two screening steps remove roughly 0.00685% of posterior probability. Under the full model, those omitted components alone contribute at least 175,989 km³ to the expected integral.** An additional 35,280 components pass both screens yet receive no draw in the two samples of latent measurements. Those components contribute at least another 92,640 km³. Both screening and sampling can therefore affect a tail-sensitive summary. The estimates describe extrapolation by the model in the [archived Pirehueico edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4/eruptions/mocho-pirehueico). No such geological eruption volume is inferred.

## Partition of the full model

Condition on all 30 fitting rows, including three interval reports and one minimum fitted at its stated value. A component here specifies a transport shape and a covariance group before assigning any latent interval readings. A draw chooses one such component and a set of latent readings for the posterior approximation. It differs from a later draw of a complete physical field.

The table partitions all 225,792 components by their treatment in the original algorithm. The probability column uses direct integration of the **joint** three-interval event. Its adjacent range comes from analytic probability bounds. The final column gives lower bounds on contributions to the full posterior expectation. They share one conservative probability denominator and can be added using the unrounded entries. The displayed floors are rounded down. A contribution divided by the sum of floors does not give its share of the unknown expectation.

| Component subset | Count | Draws | Integrated probability | Probability enclosure | Volume floor, km³ |
|---|---:|---:|---:|---:|---:|
| Removed by independent-marginal screen | 175,942 | 0 | $1.08343\times10^{-5}$ | $[9.9488\times10^{-6},1.1587\times10^{-5}]$ | 115,093 |
| Removed by proposal weight floor | 12,601 | 0 | $5.76183\times10^{-5}$ | $[5.2800,6.1819]\times10^{-5}$ | 60,895 |
| Retained without a draw | 35,280 | 0 | 0.107374 | 0.100137–0.115195 | 92,640 |
| Represented by draws | 1,969 | 8,192 | 0.892557 | 0.884733–0.899800 | 190 |
| All | 225,792 | 8,192 | 1 | | 268,820 |

The leading term in each of the first three rows has a 192 km core, 300 km reach and eccentricity 0.98. Its strongest band is 800–850 km in equal-area radius, over a sector with 9° half-angle. The leading bearings are 180°, 180° and 157.5°. These are model predictions in remote sectors. No stations are added at those locations.

The earlier estimate of about 3,314 km³ in the [published-mixture audit](../enco-tail/README.md#how-far-does-the-problem-extend) used a finite posterior approximation and the finer archived Earth grid. That calculation and this continuous full-mixture floor answer different questions. The lower bound does not determine either a median or the change to the 97.5th percentile. In particular, a component receiving no draw is part of a sampling procedure. The combined 10.74% probability of components absent from this particular sample cannot be interpreted as a 10.74% bias in a predicted probability.

## Two improvements to the lower bound

First retain conditional Gaussian variance, tilt each event integral and enclose the area-averaged basis by bearing, as [derived here](design.md). The original 1°-wide set of disjoint radial bands then gives a floor of 5,352 km³, compared with [15.67 km³](../enco-censored/README.md) in the earlier calculation. Allowing a choice among five angular widths separately for each component and band gives 51,318 km³. Refinement from 256 to 512 radial cells per band gives 5,440 and 52,156 km³ respectively.

Second, integrate tangent planes to the log Gaussian density at each finite event midpoint. This sharpens the joint probability denominator. Its upper bound given the point data falls from about 0.0029915 to 0.00057109, a factor of 5.24. Holding the 256-cell volume numerators fixed now gives 268,820 km³. The probability bounds and the [calculation](../../../benchmarks/wrapped_angular/enco_pirehueico.py) preserve the correlations between intervals. They use the full survey to construct the transport mean and prior, including its angular support.

The [sector code](../../../benchmarks/wrapped_angular/enco_tilt.py) computes the coordinatewise basis allowance for terms that can materially improve the result. It also computes a conservative norm allowance for every term, including the smallest ones. Within a covariance group and radial band, let $L$ be the largest single fixed-angle lower contribution using the norm allowance and $N$ the number of candidate terms. If an upper limit on the proposed contribution before subtracting its allowance is less than $L\exp(-32)/N$, keep the norm allowance. The potential increase forgone over that group and band is at most $L\exp(-32)$. No component is dropped from the likelihood or the volume sum. Using only the norm allowance changes the 256-cell result from 51,319 to 51,269 km³ before tightening the denominator.

## Checks and limitations

- The reconstructed screen evaluated 49,850 components and retained 37,249. All 8,192 group and shape assignments matched the archived packet. The maximum coefficient discrepancy was $3.82\times10^{-14}$ and total variation of the normalized sample weights was below $1.18\times10^{-15}$.
- A positive three-dimensional Gauss–Legendre integral of the joint event likelihood gave group probabilities that changed by less than $6.46\times10^{-8}$ in relative terms between orders 4 and 8. That apparent stability concealed [64 failed component checks](pirehueico-refinement.csv). Order 8 put their log probabilities below analytic floors by up to 1.081. Their event log probabilities were all below $-5{,}000$. Orders 48 and 64 agreed within $10^{-12}$ log units and inside the enclosures. Replacing those 64 values had no detectable effect on the tabulated aggregate probabilities.
- For the leading individual term in each subset, a second calculation formed the conditional Gaussian by the Schur complement, evaluated the original transport and basis directly over the sector and integrated the tilted rectangular event. Orders 12 and 24 agreed to the displayed precision in the [subset table](pirehueico-subsets.csv). All four numerical checks exceeded the corresponding analytic floors using the same conservative denominator.
- The mathematical inequalities apply before floating point rounding. Direct quadrature verifies selected operations on a development case. It does not turn an approximation into an exact integral. Corrections to the geological input, transport model or local dependence assumptions could materially change the results.

## Reproduce

Follow [the archive and environment instructions](../enco-tail/reproduce.md#restore-the-frozen-evidence). Run these commands from the repository root. Use the untouched historical posterior for the identity check.

~~~sh
python -m pytest -q tests/test_enco_tilt.py tests/test_enco_pirehueico.py
python -m benchmarks.wrapped_angular.enco_tilt --root "$old" --output "$out/tilt" \
  --case mocho-pirehueico --mode archived
python -m benchmarks.wrapped_angular.enco_pirehueico --root "$old" --output "$out/decomposition" \
  --prior "$out/tilt/mocho-pirehueico-archived-bounds.csv"
~~~

The original study used one BLAS thread. The subset run took roughly 79 CPU seconds on the development system, including the posterior reconstruction. The two tilt resolutions took about 70 CPU seconds together. Runtime and last-digit agreement depend on the numerical libraries and hardware.
