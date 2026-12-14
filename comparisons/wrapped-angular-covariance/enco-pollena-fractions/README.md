# How much of a Pollena section does each layer reveal?

A single complementary fraction model improved the average prediction score in **all 12 comparisons revealing the main sequence** at 37 complete sections. With only late ash revealed, its advantage depended on which sections trained the model and how much weight eight nearby profiles received. Each comparison changes the training panel, transport assumption or withheld group. All reuse the same 37 targets.

This development study revisits the [earlier comparison](../enco-pollena-components/README.md). That study tested a high share for whichever component was revealed. Here the fixed law assigns the main sequence a Beta(3, 1) share and the late ash its exact complement. Their expected shares are 75% and 25%. The reference uses the revealed part only as a lower threshold on the sum. The [design](design.md) fixed the new comparisons before this run.

## What changed the score?

The primary score is the mean squared error of the predicted probabilities that the recorded sum exceeds 1.25, 2 and 5 times the revealed thickness. Smaller scores are better. Each range spans three transports and two withholding rules. A difference compares predictions on identical sections in the same run.

| Training sections | Revealed | Threshold score | Fixed share score | Paired difference, equal sections | Sections improved out of 37 |
|---|---|---:|---:|---:|---:|
| Complete only | Main | 0.09026–0.09272 | 0.06636–0.06697 | −0.02576 to −0.02387 | 30 |
| Complete plus minima | Main | 0.12638–0.14213 | 0.06657–0.07011 | −0.07204 to −0.05981 | 29 |
| Complete only | Ash | 0.03240–0.03247 | 0.02971–0.03004 | −0.00272 to −0.00240 | 11 |
| Complete plus minima | Ash | 0.03897–0.04243 | 0.04023–0.04631 | +0.00127 to +0.00388 | 10 |

The main-sequence advantage persisted after deleting any one group from scoring. Its apparent growth on adding 86 minima largely reflects poorer threshold forecasts. The extra readings were fitted at their reported values and contribute no observed fractions. With ash revealed and complete sections alone, only 11 sections improved, yet their gains outweighed the remaining losses even after any one group was removed.

**Giving each of 30 spatial groups equal weight reversed all six ash comparisons with minima.** The paired differences became −0.00108 to −0.00068. A post hoc breakdown of this registered sensitivity explains why. Under the original transport with whole groups withheld, the eight complete Saviano profiles averaged a difference of +0.02338840. The other 29 profiles each represent a separate group and averaged −0.00150609. Weighting Saviano eight times gives +0.00387650 overall. Weighting it once gives −0.00067628. Only the scoring weights change in this contrast. The predictions remain fixed. Neither weighting convention establishes how independent the sections are.

![Changes in mean Brier score by revealed component, training panel, withholding rule and fraction model](scores.png)

The figure uses equal section weights and omits the deterministic part-as-sum control to preserve the scale. Its scores are 0.10811 with main revealed and 0.89189 with ash revealed.

## How much depends on the fraction law?

- **Reflecting the fixed law** to give the larger share to ash worsened the average score in all 24 comparisons. Choosing the share law matters even when the two fractions sum exactly to one.
- **Fitting the share on other complete sections** improved all 12 main comparisons. The six ash improvements with complete sections alone each disappeared under at least one group deletion. The fitted law worsened all six ash comparisons with minima under either scoring weight. Under single-section withholding the fitted main share was Beta(5, 1) for 32 targets and Beta(6, 2) for five. Withholding connected groups switched just the eight Saviano targets from the first to the second, which reaches the search boundary. There were no tied maximizers.
- **Reweighting other sections' fractions by the predicted total density** improved all 24 scores relative to equal-weight fractions. It beat threshold completion in all 12 main comparisons and lost all 12 ash comparisons. The equal-weight fractions scored 0.08282 under single-section withholding and 0.08649 under group withholding for either reveal.

Large ratios have limited support. For ratios 1.25, 2, 5, 10 and 20, the numbers exceeded were 11, 1, 0, 0 and 0 with main revealed, and 37, 36, 26, 12 and 2 with ash revealed. At ratio 10, outside the primary score, the fixed share gave worse ash forecasts than threshold completion in every comparison. Good primary scores alone cannot settle prediction of much larger missing totals.

## Numerical checks

The [replay](replication.csv) matched the 2,220 earlier predictions to within $9\times10^{-16}$ in probabilities, CDF limits and primary scores. Across [60 conditioning checks](checks.csv), the largest difference in a log mixture weight was $1.26\times10^{-8}$ rounded up. The largest total variation between weight vectors was below $5.2\times10^{-13}$. Maximum differences in conditional log mean and variance were below $7.42\times10^{-10}$ and $4.10\times10^{-11}$. The probability discrepancy was below $1.2\times10^{-11}$, within the registered $10^{-8}$ limit.

For 36 of those checks, positive quadrature independently checked the continuous-share calculations. The largest log normalizer and probability discrepancies were below $2.63\times10^{-14}$ and $2.35\times10^{-14}$. The largest recorded cancellation condition number was under 636, with no flagged forecast underflows. A separate decimal replay from the forecast columns agreed with all 960 primary score, difference and deletion summaries to within $2.2\times10^{-16}$. These are arithmetic comparisons on this input. The twelve forecast blocks used about 869 CPU seconds on one thread.

## What was hidden and what was observed

The [source audit](../../../data/audits/vesuvius-pollena-472/README.md) describes the main sequence and late ash at Pollena. Repeating the source [join](../enco-pollena-components/joins.csv) recovered 37 complete sections with both positive components and 86 partial or erosion-affected sections. The [registered design](design.md) retains the exclusions and ambiguities of that edition. In particular, an unrecorded component is never used as a zero training fraction. Unknown erosion at 101 and the possibility of disturbance or differing stratigraphic boundaries limit interpretation even within the complete sections.

Each test first excludes both constituents and the total from the predictive likelihood. The two masks then reveal **one** component each. The forecast targets their originally recorded sum including reading scatter. The masks are two questions about one section and do not give 74 independent sites. There is no additional rounding model or independent-error law for the parts. Holding out a section tests a specified form of missing information. It cannot establish what was missing at an actually eroded section.

Both panels preserve the geometry of their own known positions throughout withholding. The complete-only panel has 37 positions. The other includes the 86 historical minima as point measurements at their thresholds. The [training ledger](training.csv) records the exact IDs omitted from the total and fraction predictions. Every predictive density of the log sum uses all 225,792 candidate labels before conditioning on the reveal. Neither the held total nor its fraction selects a training model. The fixed ratio queries use only the revealed amount. The held total enters the final CDF query and scoring.

The second withholding rule connects [all accepted locations](groups.csv) through [links](links.csv) at most 100 m long in source UTM zone 33N. This gives 30 scoring groups. It tests one spatial dependence scenario. These links do not establish duplicate profiles. Removing the entire Saviano set omits eight complete targets and up to four additional minima. The groups containing IDs 111 and 228 each contain only one complete target. These two holdouts change the predictive training only in the panel with minima. The two withholding rules have identical training inputs for 29 of the complete-only targets and 27 of the targets with minima. The corresponding forecasts agree exactly.

## Share and completion rules

Let $Y$ denote the predicted log sum with training density $g$. Let $F$ denote the main share independently of $Y$. The ash share is always $1-F$. For a main reveal the rules below use $F$, and for an ash reveal they use its reflection. A model name ending in "high" always refers to the named component.

| Forecast column | Meaning |
|---|---|
| threshold | Condition on the sum exceeding the revealed thickness. This is the paired scoring reference. |
| point | Set the total equal to the revealed amount. |
| uniform | Main fraction uniform on the unit interval. |
| main_high | Main fraction Beta(3,1), ash fraction Beta(1,3). |
| ash_high | Main fraction Beta(1,3), ash fraction Beta(3,1). |
| fitted | Maximize the product of beta densities of the other complete fractions on the 36-point integer grid, retaining every tie. |
| weighted_ratios | Give each other complete training fraction equal initial weight, then condition on the amount revealed using the predictive total density. |
| empirical | Use the other complete fractions with equal weights after seeing the amount. This conditional reference omits the total density. |

For a continuous share with density $h$ write $f=p\exp(-Y)$ for the share of revealed amount $p$. Its ordinary observation likelihood is $\exp(-Y) h(f)$. For the log observation this becomes $f h(f)$. The known factor $p$ cancels after conditioning. The share factor itself must remain in the log observation likelihood. For a positive discrete share $f$ the law instead fixes $Y=\log p-\log f$ with relative conditional weight $g(Y)$. Changing to an ordinary observation again contributes the same factor $1/p$ to each log-density-based likelihood. Repeated shares retain their multiplicity.

The [continuous implementation](../../../benchmarks/wrapped_angular/enco_pollena_fractions.py) evaluates the finite polynomial in truncated Gaussian moments from the [derivation](design.md). The fitted grid uses exact rational likelihoods. Tied densities are averaged **before** conditioning on the reveal. Their normalizing constants matter. Log Gaussian tails use a scaled complementary error function above 30 standard deviations. Signed sums use a common exponential scale and extended precision. The condition number compares the sum of absolute polynomial terms to the net integral. Discrete predictions use integer cross products for strict thresholds and CDF ties.

## How to read the files

The [forecasts](forecasts.csv.gz) contain 7,104 rows for two panels, three transports, two withholding rules, 37 targets, two reveals and eight methods. The primary Brier loss averages the three strict events that the total exceeds 1.25, 2 and 5 times the revealed part. A negative difference means a smaller loss than threshold completion. The 10 and 20 ratios remain separate diagnostics. The empirical reference gives equal primary scores for the two reveals by reversal of the complementary thresholds here. Among the 37 complete pairs no main share equals 0.2, 0.5 or 0.8. The eroded Marigliano_SENT section has a recorded 2 cm in each component, so expanding the comparison to such sections could break the strict-threshold identity. Discrete central interval checks use both left and right CDF limits at the recorded total.

The [score table](scores.csv) gives equal-section results, an alternative average weighting each of the 30 groups equally, and the range of paired differences after deleting each whole group from scoring with forecasts fixed. Neither the ranges nor the counts of better and worse scores are confidence intervals. Coverage counts describe these test targets alone. The fraction likelihoods can be compared as conditional forecasting rules under their stated assumptions. No area, eruption volume or spatial field of missing fractions is inferred.

## Reproduction

Restore [historical inputs and packets](../enco-tail/reproduce.md#restore-the-frozen-evidence), including the two [Pollena audit tables](../enco-pollena-components/README.md). The study used the versions documented there on Linux x86-64. The working significand has 53 bits for binary64 and 64 for NumPy long double on this platform. Extended precision varies by platform. Retain both the cancellation tests and the comparisons to positive quadrature when reproducing elsewhere. Set the three numerical thread counts to one. From the repository root run

~~~sh
python -m benchmarks.wrapped_angular.enco_pollena_fraction_study \
  --root "$old" --output "$out/pollena-fractions"
python -m benchmarks.wrapped_angular.enco_pollena_fraction_plot \
  --input "$out/pollena-fractions" --output "$out/pollena-fractions/scores.png"
python -m pytest -q tests/test_enco_pollena_blocks.py tests/test_enco_pollena_fractions.py \
  tests/test_enco_pollena_fraction_study.py
~~~

With unchanged inputs and code add `--resume` to reuse the completed blocks in the same output directory. Each checkpoint records a SHA-256 digest of its two files. The driver checks the exact expected target, arm and law combinations again after reading each block.
