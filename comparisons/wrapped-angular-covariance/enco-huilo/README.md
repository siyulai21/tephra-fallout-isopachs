# How selecting labels changes expected volume at Huilo

[Registered comparison](design.md) · [Posterior populations](populations.csv) · [First exclusion](categories.csv) · [Direct comparisons](comparisons.csv) · [Additional inequalities](corollaries.csv) · [Calculation](../../../benchmarks/wrapped_angular/enco_huilo_study.py)

**At Huilo the original transport gives a continuous posterior mean volume above 26,121 km³. Restricting only the component labels to those occupied by the archived sampler gives a mean below 19.96 km³.** On both sides the calculation integrates the joint event for the same two bounded readings. This isolates an effect of label selection large enough to explain the scale of the [earlier discrepancy](../enco-tilt/README.md#a-discrepancy-at-huilo). Other differences between the two calculations can also matter.

These are diagnostics of extreme extrapolation under the historical model. The full mean is dominated by rare, very large model fields and supplies no plausible estimate of the eruption's size. The tests leave the Huilo and Satsuma reconstructions and all input files unchanged.

## What the separate bounds establish

The ranges below constrain **the expectation** of the continuous field integral, in km³. They are mathematical enclosures evaluated numerically. They carry no posterior probability level. A one-sided result means that only one direction was calculated.

| Law | Huilo labels | Huilo mean, km³ | Satsuma labels | Satsuma mean, km³ |
|---|---:|---:|---:|---:|
| Full prior conditioned on the readings | 225,792 | >26,121 | 225,792 | >0.4027 |
| Prefix after the first screen | 24,678 | 10,514–627,191 | 16,368 | 0.4027–46.664 |
| Retained after the weight cutoff | 20,925 | 6,017–336,466 | 14,297 | 0.4027–46.663 |
| Occupied by positive stored weights | 2,660 | 0.1381–19.960 | 1,963 | 0.3672–44.174 |
| Stored Gaussian mixture | 8,192 rows | <11.292 | 8,192 rows | <43.997 |

The [registered comparison](comparisons.csv) separates the full, prefix and retained Huilo means from **each** of the occupied and stored means. The full mean is over 1,308 times the occupied mean and over 2,313 times the stored mean. The occupied and stored means remain unordered. At Satsuma none of the ten pairs separates. The earlier positive quadratures on the stored laws gave about 3.885 km³ and 13.078 km³ respectively, both within the new ceilings.

The [annular sums](annuli.csv) retain both disk meshes. Refining from 512 to 2,048 cells cuts the Huilo occupied ceiling from about 2,340 to 19.96 km³ and the stored ceiling from about 1,234 to 11.292 km³. The upper bounds include the whole disk at both resolutions. These changes show that loose bounds can conceal a difference. No extrapolation to an assumed limiting value enters the comparison.

## How much is removed?

Classify each Huilo label by the first step excluding it. This partitions both posterior probability and the sector contributions to the **full** expectation floor.

| Huilo category | Labels | Full posterior probability, parts per million | Contribution to full mean, at least km³ |
|---|---:|---:|---:|
| Outside the first prefix | 201,114 | 9.744–9.748 | 15,607 |
| Removed at the weight cutoff | 3,753 | 20.298–20.305 | 4,497 |
| Passed both screens, no positive stored draw | 18,265 | 107,169–107,199 | 6,017 |
| Occupied | 2,660 | 892,770–892,801 | 0.1233 |

Each displayed probability interval rounds outwards. The contributions are **lower bounds**. Dividing one by their sum would generally give neither an upper nor a lower bound on its share of the actual expectation. Each of the three excluded categories has a leading sector at least 800 km from the source with a 192 km scale and eccentricity 0.98. The [category ledger](categories.csv) identifies the exact labels and sectors. These are leads for investigating the model away from the survey.

The following **post hoc** implications use the common conditioning of the four exact populations. An independent decimal check appears below.

* Removing the first category can change the probability of **any** event by at most 9.748 parts per million. Yet its conditional mean volume exceeds 1.601 billion km³. Even after renormalizing the surviving labels, the first screen lowers the overall mean by more than 15,601 km³.
* Each successive restriction lowers the Huilo mean. All six comparisons between the four nested populations separate. The corresponding Satsuma comparisons remain unresolved. No conclusion here depends on assuming that a different scrambled sequence would visit the same labels.
* At Huilo, the labels absent from positive occupancy together carry between 10.719% and 10.723% of the full posterior probability. Their share of expected volume exceeds **99.93%** using the upper bound on the surviving contribution. At Satsuma the omitted probability is between 7.741% and 7.773%. Its effect on the mean remains open.

## How common are large Huilo model fields?

These additional inequalities describe the **full Huilo posterior**. The final column counts only fields that both exceed the threshold and belong to labels omitted by the indicated restriction.

| Volume threshold | Restriction used | Probability above, at most | Share of the mean from omitted fields above, at least |
|---|---|---:|---:|
| 100 km³ | Occupied | 28.542% | 99.89% |
| 10,000 km³ | Occupied | 10.902% | 95.82% |
| Volume of the authalic Earth | First prefix | 10.33 parts per million | 0% |

At 10,000 km³, for example, a set of fields accounting for at most 10.902% of the probability carries over 95.82% of the expectation. The last lower bound is vacuous. The [complete table](corollaries.csv) keeps every pair and threshold, including uninformative bounds. This probability calculation covers the original mathematical law, with no claim about the accuracy of a map or the likelihood of a real eruption.

## What changes at each stage?

For one covariance and shape label, the 35 Huilo point readings leave one upper limit and one finite interval to integrate jointly. At Satsuma, 55 point readings leave two upper limits. Five of the Satsuma points are reported minima fitted at their endpoints under the historical rule. Both studies retain the complete survey geometry, including the locations of bounded readings. Each model has 225,792 labels before selection.

1. The original first screen uses a product of marginal probabilities for the two bounded readings. Retain the ordered prefix defined by that step. The screen is an approximation to dependence between readings.
2. Within the prefix the proposal applies a second weight cutoff at $10^{-8}$. Retain the surviving labels.
3. Keep labels with positive weight in at least one of the two scrambled Sobol populations. Repetition never gives a label extra weight when recalculating the exact posterior.
4. The **stored** law uses each fitted Gaussian with its actual weight and completion. This final comparison changes the treatment of the latent readings as well as the weights.

The first three operations only restrict the allowed labels. On each surviving set the calculation starts again from the same prior, point likelihood and two-dimensional Gaussian event. The [design](design.md) specifies how the denominator is bounded using 64 and 256 subdivisions of one marginal probability interval. A [separate order-128 calculation](../../../benchmarks/wrapped_angular/calibration_events.py) uses Schur conditioning followed by quadrature. It shares a normal probability transformation with the brackets. Its mass estimates check the brackets without replacing them.

The lower bound uses [area averages of log thickness on sectors](../enco-tilt/design.md) and a Gaussian exponential tilt for the two bounded readings. A fixed sector's contribution to the lower bound may be much smaller than its true expected volume. The 256-subdivision calculation reproduces the earlier sector numerator before substituting the new probability denominator. The [earlier Huilo comparison](../enco-tilt/README.md#a-discrepancy-at-huilo) also evaluated a finer 512-subdivision numerator. For upper bounds the [disk method](../enco-envelope/design.md) encloses the transport, basis and conditional Gaussian moment throughout each cell, including the inner continuation and the antipode. Both partitions cover the entire WGS84 authalic disk. A denser grid of point evaluations alone cannot provide this guarantee.

At fixed 256-subdivision sector resolution the log upper bound on the full event probability decreases by about 0.56013 at Huilo and 0.07946 at Satsuma. This alone raises the respective floors from about 14,919 to 26,121 km³ and from about 0.3720 to 0.4027 km³. All log evidence values in [populations.csv](populations.csv) use the same full point-data evidence within a survey. Restricting the labels changes both the volume numerator and the joint denominator.

## Reading an omitted probability together with its contribution

These [post hoc calculations](corollaries.csv) combine the registered expectation and probability bounds. They apply only to the six pairs of nested **exact** populations per survey. Let $G$ be a parent population, $H$ the surviving labels and $D=G\setminus H$. Write $\delta=\Pr_G(D)$, with lower and upper limits $\delta_-,\delta_+$. For the full parent these limits are already tabulated. For a restricted parent, let $d,h$ denote the probabilities of $D,H$ under the full law. Sum the disjoint deleted category limits to bracket $d$ and take complements of the cumulative exclusion limits to bracket $h$. Use $d_-/(d_-+h_+)$ and $d_+/(d_++h_-)$ to bracket $\delta$.

The exact law on $H$ is the original law on $G$ conditioned on survival. Hence, for every event $B$,

$$
|\Pr_G(B)-\Pr_H(B)|\le\delta_+ .
$$

A conclusion about the expected volume does not rank quantiles. Let $L\le E_G V$ and $U\ge E_H V$. The surviving labels contribute at most $S=(1-\delta_-)U$ to $E_G V$. Let $A$ be the summed sector floor for the omitted categories, using the upper evidence of $G$ in the denominator. Then

$$
E_G[V\,\mathbf1_D]\ge M=\max(0,A,L-S),
\qquad
\frac{E_G[V\,\mathbf1_D]}{E_G V}\ge\frac{M}{M+S}.
$$

The fraction follows because $r/(r+s)$ increases with the omitted contribution $r$ and decreases with the surviving contribution $s$. The mean **conditional on omission** is at least $M/\delta_+$ when $M>0$.

The registered direct test compares separate bounds on $E_G V$ and $E_H V$. The **post hoc** test also uses their common conditional law on $H$. Substituting $E_G V=E_G[V\mathbf1_D]+(1-\delta) E_H V$ gives

$$
E_G V-E_H V \ge \max\{L-U,M-\delta_+ U\},
\qquad
\frac{E_G V}{E_H V}\ge \max\{L/U,1-\delta_++M/U\}.
$$

All means are positive. Even where $U$ is large, the renormalization penalty $\delta_+ U$ can be small. The same reasoning cannot connect any of these exact laws to the stored mixture, since completion, component weights and resulting field distributions also change.

An independent check with the published decimal strings avoids calculating conditional category probabilities at all. Under the full law write $F_D$ for the summed sector floor on $D$ and $d_+$ for the sum of its category upper probabilities. Then

$$
\Pr_{\rm full}(G)(E_G V-E_H V)
= E_{\rm full}[V\mathbf1_D]-\Pr_{\rm full}(D)E_H V
\ge F_D-d_+U .
$$

Whenever the right side is positive it is also a lower bound on $E_G V-E_H V$. For the three successive Huilo comparisons this gives over 15,601.10, 4,490.20 and 6,014.92 km³ respectively. The [decimal check](../../../tests/test_enco_huilo_study.py) reproduces the same signs for all twelve pairs across the two surveys. A nonpositive right side leaves the ordering open.

For any threshold $T>0$, conditioning on survival and applying Markov’s inequality gives

$$
\Pr_G(V>T)\le \delta_+ + (1-\delta_+)\min(1,U/T).
$$

At most $\delta_+ T$ can be contributed by omitted labels with $V\le T$. Consequently the fraction of $E_G V$ due to **both** omission and $V>T$ is at least $\max(0,M-\delta_+T)/(M+S)$. The fraction from all labels with $V>T$ is also at least $1-T/L$. The table retains both statements at 100 km³, 10,000 km³ and the reference Earth volume, including vacuous limits. The rows repeat the same evidence. They are mathematical implications of a specified model and supply no additional field observations.

## Independent reconstruction of the sampled labels

A second implementation used the [earlier occupancy design](../calibration/screen/OCCUPANCY.md). It admitted all 225,792 labels at the start. Unlike the first check it used neither likelihood thresholds nor a ranked candidate list to decide which covariance choices were legal. For each stored design it compared every candidate covariance to the archived matrix using the largest absolute entry difference and the protocol tolerance of $10^{-9}$. It then considered **all** compatible assignments preserving the order of the packet groups. Either ambiguous or missing assignments would have stopped this comparison.

There is one assignment for each archive. At Huilo all 8,192 positive rows map to 2,660 distinct labels, with zero maximum nearest covariance difference in this replay. At Satsuma they map to 1,963 labels, with maximum difference below $4.72\times10^{-15}$. In both cases the SHA-256 of all ordered pairs of group and shape indices, stored as little-endian signed 64-bit integers, matches [the primary calculation](checks.csv). Tests include duplicated and incompatible choices. The two reconstructions share the input evidence, kernel definitions and stored continuation. Matching identities cannot establish that the completion weights or predictive distributions are accurate.

## Numerical checks and replay

The initial Satsuma reconstruction stopped because the sixteen angular variances recomputed from the accepted coordinates were not bit-identical to those stored in the posterior. Fifteen entries differed. The largest difference was $1.973\times10^{-13}$ or less. The largest change in a log shape prior was below $1.010\times10^{-9}$, and the largest ordinary shape weight change was below $5.044\times10^{-16}$. Source radius, projected axis and support agreed exactly. Huilo agreed exactly on every entry.

The replay now checks agreement within the [earlier geometry tolerance](../enco-vent/design.md) and reconstructs all prior weights, transport means, groups, likelihoods and the first selection using the **stored continuation**. The same continuation determines sector and disk calculations. The 16,368 Satsuma labels selected matched the coordinate reconstruction in both identity and rank. All stored groups, coefficient means, covariances and weights passed the registered tests. Both surveys have 8,192 positive stored rows. The [identity ledger](checks.csv) retains the assignment digests, original sector and grid checks and numerical discrepancies.

The order-128 log probabilities sometimes fall just outside the monotone brackets. The largest excursion is below $2.90\times10^{-10}$ at Huilo and $1.88\times10^{-9}$ at Satsuma, compared with the registered investigation threshold of $10^{-7}$. The earlier event brackets and current brackets cross by at most $4.27\times10^{-14}$ log units. The inequalities hold in real arithmetic. Their evaluation uses ordinary floating point without directed rounding or certified error intervals. No claimed separation relies on last-digit agreement.

The completed calculations took about 109.5 CPU seconds at Huilo and 93.7 at Satsuma on a single numerical thread. This excludes the stopped first Satsuma check and about 8.1 CPU seconds investigating its geometry. The first Huilo calculation was retained after verifying that the reconstituted and stored continuation agreed exactly there.

Restore the [historical survey files and environment](../enco-tail/reproduce.md#restore-the-frozen-evidence). Run from the repository root with one numerical thread.

~~~sh
python -m benchmarks.wrapped_angular.enco_huilo_covariance --root "$old"
python -m benchmarks.wrapped_angular.enco_huilo_study --root "$old" --output "$out/huilo"
python -m benchmarks.wrapped_angular.enco_huilo_corollaries \
  --input "$out/huilo" --output "$out/huilo/corollaries.csv"
python -m pytest -q tests/test_enco_huilo.py tests/test_enco_huilo_corollaries.py tests/test_enco_huilo_study.py tests/test_enco_huilo_covariance.py
~~~

The angular check can also be repeated without recomputing a likelihood. Each line gives the number of changed angular entries and the maximum absolute discrepancies in variance, log shape weights and ordinary shape weights. Last digits can vary with the projection and linear algebra libraries.

~~~sh
python - "$old" <<'PY'
from pathlib import Path
import sys
import numpy as np
from benchmarks.wrapped_angular.enco_huilo_study import HISTORY, archived, audited_data, cases
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
records = cases(Path(sys.argv[1]))
for slug in HISTORY:
    case = records[slug]
    field, earth, *_ = archived(case["folder"])
    data, _ = audited_data(case["path"])
    a = field.continuation
    b = Continuation.from_training(a.mode, data.xy, earth.axis_scale)
    delta = np.abs(np.subtract(a.upwind_variance, b.upwind_variance))
    x, y = a.log_shape_prior, b.log_shape_prior
    print(slug, np.count_nonzero(delta), delta.max(), np.abs(x-y).max(), np.abs(np.exp(x)-np.exp(y)).max())
PY
~~~
