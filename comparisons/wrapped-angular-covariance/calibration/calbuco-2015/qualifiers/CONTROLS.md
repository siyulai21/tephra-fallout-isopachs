# Offline checks of the Calbuco reading events

**Contains data supplied by UKRI.** See the [source record](../sources/manifest.json)
and [six comparisons](PLAN.md). This separate diagnostic uses only files already
in the repository. No original workbook, network access, fitted posterior or
field rerun is needed. From the project root, with the project dependencies
installed, run

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.wrapped_angular.calbuco_qualifier_audit
python -m pytest -q tests/test_calbuco_event_controls.py
~~~

## What changes in the observation table

The [check](../../../../../benchmarks/wrapped_angular/calbuco_qualifier_audit.py)
calls the study builder and the ordinary parser. It separately reads the
[decision ledger](../ledger/decisions.csv), the accepted input and the Mingari
et al. archive ([DOI](https://doi.org/10.5281/zenodo.7259531)), pinned by
SHA-256. The table of signed readings is shared source evidence. The check
reconstructs expected masks and endpoints by row ID after canonical ordering.
It checks the ten signed positions against the archived coordinate rows.
It cannot resolve ambiguous source entries or independently validate a
coordinate datum.

All 1,234 row checks passed across the six arms. The 205 and 207 station
rosters respectively have 205 and 207 distinct projected positions.
Within either roster all arms use an identical continuation. Both rosters
resolve to crosswind-polar with first radius 6.132849 km. **Adding two
positions also changes the survey-derived prior.** The maximum absolute
change of the 16 angular variances is 0.0003468764. The induced shape
prior has total variation distance 0.00002417391, computed as half the
sum of absolute changes in its normalized probabilities.

The same angular variances also enter
[the prior log-thickness mean](../../../../../src/empirical_isopach/models/wrapped_angular/geometry.py).
For a fixed shape, its changing term is $-3\log(1+uA)$, where $u$ is
that variance. Here $0\le A\le49/4$ because elongation is at most
$0.98/(1-0.98)=49$, the radial product is at most $1/4$ and the
normalized directional factor is in $[0,1]$. Thus the corresponding
mean change is bounded by $3(49/4)|\Delta u|<0.01275$ log units everywhere.
The cross-roster contrast includes both changes. The shape-label
comparison supplies no field-law, posterior or volume error limit.

## Likelihood and conditional sampling

A one-component log-Gaussian score and truncated-normal samples are checked
against separate direct normal-density integrals after rescaling by the
maximum density within each band. The cases include opposite one-sided
45-standard-deviation tails and a narrow band from 42 to 42.0001. The
positive-tail inverse interpolates survival probability, so its ordinary
conditional CDF at draw input $u$ should be $1-u$ there. Each absolute
log-mass and conditional CDF discrepancy must be below $10^{-8}$.

For two manufactured shapes let the observed log readings have means
$m_i$, shared standard normal factor $Z$ with loadings $a_i$, and
independent Gaussian errors of standard deviations $s_i$. The controls
observe one exact value and three events, respectively an upper limit,
a lower limit and a finite interval. With $Z=z$ set $\mu_i=m_i+a_i z$,
and standardize both band limits to $l_i,h_i$. Their probabilities and
unnormalized reading moments are

$$
p_i=\Phi(h_i)-\Phi(l_i), \qquad
M_i=\mu_i p_i+s_i[\phi(l_i)-\phi(h_i)] .
$$

Multiply the exact reading density by the other three probabilities
and integrate against the factor density. Replacing one probability
by its $M_i$ gives the corresponding moment numerator. Mix shape
numerators and denominators with the same prior before dividing.
This calculation uses a single numerical integral, bypassing the
model's Gaussian conditioning, expectation propagation and completion
algorithms. It includes their variance regularization of $10^{-9}$
per row, plus $10^{-11}$ per event row for the second stage.

The scalar and batched expectation-propagation log estimates must
agree within $10^{-11}$. With the factor switched off, each marginal
screen log likelihood must agree with direct integration within
$10^{-12}$. The dependent example must expose an absolute screen
discrepancy above 0.01. Both shapes are retained by construction.
At each of the two power-12 production scrambles, each completion
must respect every observed endpoint. The largest absolute errors in
weighted mean log reading, corrected log evidence and posterior shape
probability must each be below 0.01. Tests also deliberately violate
each of the five endpoint checks.

## Observed control errors

All 16,384 synthetic draws respected the events. Among the five normal
bands the largest absolute CDF and log-mass discrepancies were below
$7.2\times10^{-11}$ and $2.2\times10^{-11}$ respectively.

| Gaussian design | Maximum screen log gap | Mean log error | Log evidence error | Shape probability error |
| --- | ---: | ---: | ---: | ---: |
| Independent | $4.5\times10^{-16}$ | 0.001400 | 0.000515 | 0.000962 |
| Shared factor | 0.415504 | 0.003108 | 0.000621 | 0.001133 |

Values are upper bounds rounded outwards from this run. The last three
columns take the largest absolute discrepancy across the two scrambles.
These are software diagnostics added after registration. The design and
tolerances include exploratory cases already seen during implementation.

The dependent case illustrates why a product of conditional marginal
probabilities can differ from joint evidence. The correction is accurate
here with both shapes available. It cannot restore discarded shapes.
The examples do not bound approximation, screen loss, floating-point
error or integration uncertainty for a 205- or 207-site field fit.
Neither the prior comparison nor the 0.01 tolerances supply a test of
the study's [10% descriptive trigger](PLAN.md).

