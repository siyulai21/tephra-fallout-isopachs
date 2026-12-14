# How closely does the stored field reproduce two-site thickness probabilities?

[Registered design](design.md) · [210 paired results](pairs.csv) · [Decisions and maxima](pairs-summary.csv) · [105 single-site results](marginals.csv)

**The largest change in a paired exceedance probability was under 0.15070 percentage points.** All 210 comparisons at Enco, Huilo and Satsuma stayed below both the primary one-point criterion and the secondary 2.5-point criterion. The largest change in the covariance of the two exceedance indicators stayed below 0.04740 points. Neither test found a change above either criterion hidden by smaller changes at the individual locations.

The largest joint change involved the nearest measured site and an angular gap at Huilo. At the two local packet medians the full posterior gives 27.53719%–27.53734% probability of exceeding **both** thresholds, compared with 27.68788%–27.68789% under the stored posterior. Both sites' marginal exceedance probabilities also decrease. The largest change in indicator covariance involves a different pair, the Huilo vent and angular gap, again at the two local medians.

![Largest differences by survey and threshold class, measured in percentage points. Huilo at local percentiles has the largest joint and covariance differences.](pairs.png)

The figure rounds upper limits upwards after the final numerical margin. Each fixed-depth group contains 40 comparisons at 0.5, 2, 8 or 32 cm. Each percentile group contains 30 comparisons at the 2.5th, 50th or 97.5th percentile. All sites, pairs and cutoffs were selected before joint results. The examples highlighted here were chosen afterwards. Small absolute differences at these sites do not establish small relative errors in rare events or accurate distributions of volumes, continuous fields or footprints.

## Interpreting two-site probabilities

The three surveys share the original archived crosswind-polar model. Here $P$ means the unscreened posterior over all 225,792 native labels and their regional coefficients, conditioned on all point readings and the joint event for bounded readings. $Q$ means the actual stored approximation to that same model, retaining every positive slot at its stored weight. The notation differs from the [normalization study](../enco-overlap/README.md), where $Q$ meant another transport. Both laws use the archived geometry for training and prediction, including the same treatment of reported minima. We take signed differences as $P-Q$.

The five [locations](../calibration/screen/marginals/sites.csv) are the nearest and farthest measured sites, the vent and two unsampled gaps. At each pair, both regional thicknesses must exceed their [specified thresholds](marginals.csv). A fixed cutoff such as 2 cm is common to the two sites. A percentile cutoff uses each site's own historical packet quantile. The pair of medians generally involves two different thicknesses. Local bed preservation, independent scatter and test errors are excluded. The comparisons measure a numerical change in predictions under this model. They give no empirical check on its accuracy at a missing site.

For local exceedance probabilities $a,b$, the joint probability $J$ lies in $[\max(0,a+b-1),\min(a,b)]$. Independent fields would give $I=ab$. The indicator covariance $D=J-I$ measures dependence on the probability scale. It can be negative. Neither $I$ nor $D$ is a joint probability of observing the two actual deposits.

We also calculate two controls. $L$ shares a discrete label and uses independent bounded-reading completions and coefficient draws. $H$ shares both the label and the completed readings while redrawing the remaining coefficients independently at each site. Thus

$$
D=(L-I)+(H-L)+(J-H).
$$

The terms describe the contribution of sharing a native label, then the bounded-reading completion and finally the regional coefficient residual. None of these separate terms must be positive. In the stored law, we retain labels even for aliased isotropic shapes and renormalize actual slot weights within label. Changing that convention can change $L$. Enco has only point likelihoods, so $H=L$ there. Full definitions, analytical counterexamples and numerical limits appear in the [registered design](design.md).

The individual changes can cancel. At the Huilo nearest measured site and vent, each at its local median, the label term changes by −0.15911 to −0.15876 points and the completion term by +0.17552 to +0.17596 points. A further −0.02022 to −0.01976 points from shared regional residuals leaves a total covariance change of −0.00337 to −0.00300 points. The total uses $J-I$ directly to avoid counting the same uncertainty several times.

### How much could marginals alone tell us?

The [historical ranges](earlier.csv) and [summary](earlier-summary.csv) were calculated and hashed before evaluating the joint laws. They use the [earlier adjusted intervals](../calibration/screen/marginals/adjusted/thresholds.csv), including their simulation qualifications. Those intervals are for CDFs, so the sign for an exceedance contrast reverses. The [new marginal-only ranges](fresh.csv) and [summary](fresh-summary.csv) use the current one-location bounds. Neither calculation assumes association between the sites.

The following counts show how many absolute differences were demonstrably below each cutoff out of 210. Every remaining comparison was unresolved at that stage. All 105 single-site comparisons were below both cutoffs, and each new marginal interval intersected the corresponding historical interval.

| Evidence used | $J$ under 1 point | $D$ under 1 point | $J$ under 2.5 points | $D$ under 2.5 points |
| --- | ---: | ---: | ---: | ---: |
| Historical marginal ranges | 99 | 99 | 102 | 102 |
| Recomputed marginal ranges | 99 | 99 | 108 | 113 |
| Joint calculation | 210 | 210 | 210 | 210 |

The small changes have mixed signs. For the joint probability, 94 of the 210 signed changes were positive, 96 negative and 20 unresolved. The covariance changes were positive in 80 comparisons, negative in 43 and unresolved in 87. The sign can be unresolved even when the absolute change is demonstrably small.

Two [known examples](analytic.csv) show why a marginal comparison need not control a pair. Changing a correlation from −0.9 to 0.9 keeps the median probabilities at one half while changing the joint probability at the medians by $\arcsin(0.9)/\pi$. A two-label mixture with independent residuals and opposite directions in one label coordinate can instead change the joint probability through the shared-label term alone. These are synthetic controls, separate from the three archival comparisons.

## Numerical method and checks

* At each label condition on every exact log reading. Compute the regional prediction at the five probes and any remaining bounded readings together. An additional full Gaussian solve checks the conditional means, cross-covariance and residual covariance. The stored calculation identifies each native label from its covariance and mean, retaining repeat completions. See [surveys](surveys.csv) and [covariance groups](groups.csv).
* For Huilo and Satsuma vary the cross-covariance between probe and reading blocks by a scalar from zero to one. At zero the two blocks are independent. Plackett's identity integrates the derivative using one- and two-dimensional Gaussian CDFs at the boundary of each event. Lower reading endpoints enter with negative sign. In the $H$ calculation only the off-diagonal covariance after completing all readings is removed. Reading innovations still affect both sites.
* The [one-dimensional quadrature orders](orders.csv.gz) have analytical remainder bounds from a Gaussian orthogonal-polynomial expansion and [exact monomial defects](defects.csv). The [scalar CDF checks](owen.csv) compare Owen's formula with direct normal integration. The [synthetic rectangles](synthetic.csv) and [leading component checks](independent.csv) use another integration over reading innovations, retaining the separately checked bivariate Gaussian CDF. The quadrature checks for Enco use direct integration of one of the two Gaussian coordinates.
* The full posterior denominator uses every label. In the bounded cases only an ordered prefix needs the joint numerators. Every remaining term receives bounds from zero through its upper reading-event contribution. [Ranks](ranks.npz) are one-based within each survey's 256 by 882 array in native covariance-group and mean-shape order. They are ordered by decreasing point weight times upper reading-event probability, breaking ties by array order. The common denominator and the retained ordered set are unchanged across probes. The stored-law calculation uses all slots.
* Each Gaussian CDF and final joint numerator receives a $10^{-9}$ allowance. CDF intervals propagate through the signed derivative, products and normalization. The analytical quadrature errors are separate. Each strict probability decision uses another $10^{-8}$ margin. The checks assess sensitivity to numerical error without directed-rounding guarantees. In particular, a limit on quadrature truncation alone does not bound the errors in the Gaussian matrix operations. The 210 pair queries are dependent comparisons within three cases.

| Survey | Joint numerator labels evaluated | Maximum unexamined posterior weight in parts per million | Positive stored slots | Distinct stored labels | CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Enco | 225,792 | 0 | 31,715 | 31,715 | 32.5 |
| Huilo | 32,768 | 1.16912 | 8,192 | 2,660 | 131.5 |
| Satsuma | 21,733 | 0.99972 | 8,192 | 1,963 | 37.5 |

Huilo required 33,510 labels to reach the one-part-per-million goal. The registered 32,768 cap applied first. The reported intervals include this entire unresolved contribution. The ranking calculation records point-weight underflows and adds a reserve of $225792\exp(-700)$ before division by lower evidence. All 7,125 integration order choices met their targets at orders 2–8. The widest signed difference ranges were below $3.29\times10^{-6}$ for $J$ and $6.70\times10^{-6}$ for $D$ in probability units.

The full study took 208.8 CPU seconds including setup and controls. The largest point log weight discrepancy was below $1.31\times10^{-8}$ against the $10^{-7}$ tolerance. The 209 scalar CDF comparisons differed by under $7.35\times10^{-14}$ including the integration allowance. All 78 leading-label checks agreed to the specified tolerance. Two scalar reference integrals for Enco exceeded one by at most $4.45\times10^{-16}$ in floating-point arithmetic. These unrounded reference values remain in the table. None of the packet probes used the variance floor.

### Additional stored-field check and coordinate error

After the main study, a [separate calculation](../../../benchmarks/wrapped_angular/enco_joint_packet_review.py) read each historical packet directly. It groups stored slots by the serialized design number and shape, uses the same deterministic regional basis and offset functions, and integrates the bivariate Gaussian probability from independence with $\rho=\sin\theta$. It checks the 105 local and $8\times210$ pair ranges for $Q$ only.

The first review failed. It applied the axis adjustment a second time to the projected east and north coordinates in the site table. The main worker starts with unscaled model coordinates and applies the adjustment once. Evaluating the table coordinates at unit axis [reproduces all 1,785 ranges](packet-correct.csv) within $9.66\times10^{-15}$. Changing from 16 to 32 quadrature nodes changed the answers by less than $1.68\times10^{-14}$. [Deliberately repeating the adjustment](packet-double-scale.csv) reproduces the original failure in all three surveys, with a maximum miss near 0.001898 in probability. The corrected check and the negative control took 5.6 and 6.4 CPU seconds respectively. Neither changed the registered worker or any of its output tables.

## Reproduction

[Initial source identities](earlier-sources.csv) · [Complete source inventory](sources.csv) · [Implementation](../../../benchmarks/wrapped_angular/enco_joint_study.py)

Restore the historical inputs and posterior packets under `$old` following the [overlap study](../enco-overlap/README.md). Keep its complete numerical blocks in `$out/overlap/blocks` and retain the [residual comparison](../enco-residual/README.md) source ledger. Use the installed environment, repository root and single-thread settings specified there. The initial and main output directories must be empty. A checkpoint-only main directory can be resumed with `--resume` after the worker verifies the unchanged source and input identity.

~~~sh
python -m benchmarks.wrapped_angular.enco_joint_limits \
  --output "$out/joint-earlier"
python -m benchmarks.wrapped_angular.enco_joint_study \
  --root "$old" --previous "$out/overlap" --earlier "$out/joint-earlier" \
  --output "$out/joint"
python -m benchmarks.wrapped_angular.enco_joint_packet_review \
  --root "$old" --input "$out/joint" --output "$out/joint/packet-correct.csv"
python -m benchmarks.wrapped_angular.enco_joint_packet_review \
  --root "$old" --input "$out/joint" --output "$out/joint/packet-double-scale.csv" --repeat-axis
python -m benchmarks.wrapped_angular.enco_joint_plot \
  --input "$out/joint" --output "$out/joint/pairs.png"
python -m pytest -q tests/test_enco_joint_gaussian.py \
  tests/test_enco_joint_mixture.py tests/test_enco_joint_study.py
~~~

The public table checks require no historical field fits or temporary blocks. CPU times can vary between runs.
