# Could uncertainty in the held depths change the ranking?

Two forecasts can disagree most where the survey has its weakest evidence. A field reviewer can ask three different questions about a fixed comparison.

1. Could one calibration factor shared by a survey reverse the ranking?
2. Could some sites move independently within specified bounds?
3. Would the **same** changes have to work in two overlapping test sets?

The following check answers these questions for the **difference of two mean absolute log errors**. It keeps both positive point predictions fixed. All depths must refer to the same unit, deposit and physical quantity. For example compare two bed medians against the same measured bed. A lower bound requires a different score. A change to training requires its own experiment.

## Try two artificial stations

Run the [calculation](../../benchmarks/target_robustness.py) with standard Python 3.11 or later.

~~~bash
python -IS benchmarks/target_robustness.py
~~~

| Station | Earlier prediction | Later prediction | Held depth |
| --- | ---: | ---: | ---: |
| A | 4 | 2 | 4 |
| B | 2 | 4 | 2 |

Both earlier predictions are perfect. One factor applied to **both** depths can erase the advantage. No common correction can give the later predictions a win. The sum of errors ties at every factor at most 1/2 or at least 2. A search that only checks the limiting extremes would miss the earlier predictions' advantage in between.

With separate adjustments, halving A and doubling B makes both later predictions perfect. A common bound on the size of the two adjustments is different from a common multiplier. With a maximum factor $B$ in either direction, the first possible tie is at $B=\sqrt{2}$. The program encloses this threshold between rational numbers. One unrestricted replacement suffices for a tie. Removing one station leaves a strict advantage for the earlier forecast.

## An exact comparison for printed values

For a positive number $r$, put $f(r)=\max(r,1/r)$. Write $a_i$ for the earlier forecast, $b_i$ for the later one, $t_i$ for the reported target and $s_i$ for a positive scale. Set

$$
q_i(s_i) = \frac{f(b_i/(s_i t_i))}{f(a_i/(s_i t_i))},
\qquad Q=\prod_i q_i(s_i).
$$

The later mean absolute log error minus the earlier one is $\log(Q)/n$. Values of $Q$ above one favour the earlier prediction. Taking products of exact fractions keeps sign and equality decisions separate from the rounded log values shown for readability. Products from samples of different sizes cannot be compared directly as mean errors.

Below both forecasts the ratio is $b_i/a_i$. Above both it is $a_i/b_i$. Between them it is a constant times $s_i^2$ for $b_i<a_i$, or times $s_i^{-2}$ for $b_i>a_i$. Thus each ratio is monotone, with two constant tails. Multiplying both forecasts and the target by the same unit conversion leaves it unchanged.

- **Separate choices.** Each extreme over an interval occurs at an endpoint. Multiply the corresponding extremes for the sharp product bounds. If unrestricted, both constant tails are attained at finite positive depths. Use `separate(rows, factor, indices)` to vary just selected rows, leaving the others at scale one.
- **One scale.** The direction can differ by station. Collect both forecast-to-target ratios for every selected station, add one, and evaluate at these knots. On each open segment $Q$ is a single power of the scale times a constant. No isolated extremum is possible inside a segment. Both tails are constant. Check **all** knots, including adjacent ties. A tie at every point of an interval is possible.
- **Increasing the allowed factor.** For the lower envelope choose $B$ when $b_i>a_i$ and $1/B$ when $b_i<a_i$. For the upper envelope reverse both choices. Invert the relevant knots for reciprocal scales and restrict the domain to $B\ge1$. The same power argument applies. For the first admissible tie check the baseline and the lower envelope when the earlier forecast starts ahead.

`factors` returns the knots and products. `switches` returns exact isolated ties where detected, whole intervals of equality and brackets for isolated roots. In a plateau `None` means the domain extends to zero or infinity, excluding the endpoint. Between opposite signs the exponent is nonzero, so exact bisection encloses just one root. The default 40 bisections reduce the **local knot spacing** by a factor of $2^{40}$ unless equality is reached first. Do not infer a fixed decimal accuracy. Inspect the signs around a tie before claiming a reversal.

## What if the depth itself is a range?

A reported limit can tell us whether a comparison is **sensitive** to the missing depth. This calculation asks what the error difference could be **if** each report described the same positive quantity as both predictions. It says nothing about the probability of the reported event. A genuine zero has no finite logarithm. Keep the original event score for evaluating the forecasts.

Give `report_extreme` one tuple `(earlier, later, low, high)` per station, with exact positive predictions. Use equal bounds for a measured depth, `0` for the open end toward zero and `None` for no finite upper bound. Use integers or `Fraction` throughout. The bounds include their finite positive endpoints. If a field limit is strict, the closed calculation bounds the error but a boundary tie may be unattainable.

For any positive multiplier $s$, the ratio $q_i$ decreases with depth when $b_i>a_i$ and increases when $b_i<a_i$. So its minimum always takes the same end of the range, even if the calibration changes. Take the opposite end for its maximum. The positive depths can vary separately, so the product of the selected extremes is attainable. At zero or infinity the relevant constant value is already attained at a finite depth in the tail. A computational stand-in at the smaller or larger prediction carries that **fixed ratio**. It is never itself scaled or interpreted as a reading. The witnessing depth can vary with $s$. A finite recorded endpoint, even one far beyond both predictions, can cross a forecast under calibration and must remain eligible.

~~~python
from fractions import Fraction as F
from benchmarks.target_robustness import report_extreme, separate, switches

reports = [(4, 2, 3, 4), (2, 4, 2, F(5, 2))]
rows, ids = report_extreme(reports, "lower")
print(switches(rows, ids))                  # one multiplier for both ranges
print(separate(rows, F(11, 10), ids)[0])    # smallest product with separate scales
~~~

For these invented reports the unscaled product lies between $36/25$ and $4$. Under one multiplier the first depth always stays greater than the second. The two ratios use the same increasing function and its reciprocal, so the product cannot fall below one. Its minimum reaches one for $s\le 2/3$ or $s\ge 8/5$. With separate multipliers the nearest tie occurs when $3/B=(5/2)B$, at $B=\sqrt{6/5}$. At $B=1.1$ the later predictions can already win.

Always pass the returned indices with the pairs. Use `"lower"` for a possible decrease through one and `"upper"` for a possible increase. When using `switches` for separate scales, use the same choice for `mode`. Reversing the predictions reciprocates the product and exchanges its extremes. This reduction addresses one comparison at a time. Two studies may require incompatible depths at the same station.

## How many sites would have to change?

For one sample, a replacement divides $Q$ by a gain equal to the initial station ratio divided by its smallest attainable value. A deletion divides $Q$ by the original station ratio alone. Deletion also changes the number of terms, which leaves the test against one unchanged provided a target remains. For a given count the largest gains give the smallest remaining product by exchange. `minimum_changes` returns a shortest list reaching $Q\le1$, or `None` if there is no such list. An empty list means the baseline already meets the criterion.

Now imagine two overlapping samples. In a second artificial example both held depths and all earlier forecasts equal 8.

| Station | Later forecast in first sample | Later forecast in second sample |
| --- | ---: | ---: |
| x | 1 | 4 |
| y | 4 | 1 |

The original product is 16 in each sample. Replacing x with depth 1 can divide the first product by 64 and the second by at most 4. Replacing y has the opposite effect. Each sample can turn with one unrestricted edit, yet **two** are necessary to turn both with one set of edits. No change in the direction of the forecasts is needed for this discrepancy.

If a shared station favours opposite corrections, use [the extension for opposing changes](target-tradeoffs.md). It handles replacements, including exact squared depths between forecasts, with separate tests for two strict wins or a tie or better in both samples.

For two samples `shared_change` takes a budget, two dictionaries mapping site IDs to `Pair(earlier, later, target)` and an optional factor. A shared code must identify the same physical observation and depth. The optimization counts changes to the union once, including a site present in just one sample. Separate replays on the intersection alone answer a different question.

1. Compute one gain per site in each sample, using one when absent. For replacements the direction must agree wherever both comparisons depend on that target. The same endpoint then works for both. With no cap, take a depth below both pairs or above both as appropriate. Opposite directions raise an error. The two separate optima might be incompatible.
2. Process each site once. Either retain it or count an edit and multiply both gains. Keep separate lists by edit count and, for deletions, by whether each sample already has at least one retained site.
3. Within each list discard a pair of accumulated gains only when another is at least as large in both coordinates. Any remaining choice multiplies both pairs by the same positive factors. This argument still holds when deleting a site improves one comparison and hurts the other.
4. Among the states retaining a target in each sample, find the least count with both gains at least their original products. A returned set is a witness, possibly one of several. The frontier can grow exponentially. Exceeding the state limit raises an error and establishes no lower bound by itself.

## Compare holdouts on the same field rows

Run from a full checkout. The command prints JSON. It fits no models and writes no report.

~~~bash
python -m benchmarks.wrapped_angular.field_validation --paired
~~~

Compare three ways of withholding observations within each eruption. Each uses that eruption's archived protocol. Geographic blocks, angular quadrants and the outer band leave different neighbours available. A shared field row can be a hard test in one design and an easy test in another. Subtracting the [original equal-fold means](../../comparisons/field-validation.csv) would also change the targets or their weights.

- Join by eruption, fitted input digest and physical CSV row. Rebuild the signed fitting input from the registered field table. Check observation counts, the input and artifact hashes against the fit receipt, the fold checks, test order, uniqueness and training exclusions. Before rescoring, check mean losses by fold and design and compare each upper-limit CDF with its archived event probability. Allow 10⁻¹⁰ absolute roundoff in these comparisons. Use [field qualifiers](reported-minimum-fitting.md#holdout-reporting-by-field-evidence) to separate measurements, minima, upper limits and ranges. A minimum at CDF one stops the paired check. Reconstruct its log survival before comparing.
- Each key gives the **first design minus the second**. Positive loss changes favour the second. `point_loss` compares density scores of log thickness. Other losses compare probabilities of their respective events. `point_error` compares absolute log errors of preserved-bed medians against measurements. The latter score ignores predictive spread. Measurements include any accepted proxies. Identically ordered training rows must give identical scores, CDFs and bed medians at a common target. Training membership counts ignore order.
- `pooled` counts targets once each. `surveys` groups the same pairs by eruption. `sensitivity` gives the equal-eruption mean and the remaining pooled means after dropping each contributing eruption. A survey with no observations in a category contributes nothing to its denominator. For measured beds only, `equal_cell_point_loss` gives equal weight to nonempty combinations of eruption and the two fold IDs. `measured_training_size` compares the first design's training count to the second's, separating equal counts with changed membership. No design is an independent replicate.
- `lo` and `hi` use the [positive-depth bounds](#what-if-the-depth-itself-is-a-range) on **all** shared targets. They bound the mean difference in absolute log error with measured values fixed and other depths varying independently over positive values allowed by their reports. A strict limit may allow only an approach to an endpoint. A true zero is outside this calculation. The bounds describe sensitivity to hidden depths. Keep the probability scores as the assessment of reported events.

| First minus second | Eruptions | Shared rows | Measurements | Measured error change | Compatible change on all rows |
|---|---:|---:|---:|---:|---:|
| Distal − geographic | 38 | 1,188 | 886 | +0.07420 | +0.01673 to +0.22545 |
| Quadrants − geographic | 37 | 4,575 | 3,153 | +0.58814 | +0.41709 to +0.60790 |
| Distal − quadrants | 37 | 1,157 | 856 | −0.65280 | −0.77128 to −0.42268 |

With the [Tambora field edition](../../eruptions/tambora/README.md), geographic forecasts have lower absolute log error than distal forecasts throughout the pooled range. Tambora contributes 17 pairs with a mean difference between +3.69512 and +4.18508. Omitting it allows either sign (−0.03667 to +0.16796). Even with Tambora included the 1.05 stress test just admits a reversal (−0.0000133 to +0.24246).

Hudson lacks quadrant forecasts. Of 1,188 distal–geographic pairs, 72 have identical training membership, including 60 of the 886 measurements. Another 340 measured targets have equal training counts but different members. The [event scores](../../comparisons/README.md#does-one-eruption-change-the-comparison) depend strongly on Pinatubo. So do the depth bounds. Without that survey, the pooled interval is −0.03043 to +0.09654. Leaving out the Campanian Ignimbrite instead gives +0.11033 to +0.31508.

As a stress test use `--paired 1.05` to let each measured depth `t` range from `t/1.05` to `1.05t` independently in the bounds. The stored probability scores and measured errors stay fixed. Without Pinatubo the interval becomes −0.04632 to +0.11277. Without the Campanian Ignimbrite it remains positive at +0.09329 to +0.33241. The factor illustrates sensitivity. We lack a measurement uncertainty estimate for this purpose.

On the same comparison within surveys with measurements fixed, 19 favour geographic at every compatible depth, twelve favour distal, four allow both signs and three tie throughout. Two reverse the measured-only ordering throughout. Laacher See moves from −0.08064 on 15 measurements to +0.04456 through +0.10693 on 38 records. Mocho–Pirehueico moves from +0.23635 on seven to −0.00458 through −0.00093 on eight.

### Two minima southeast of Main Crater

The addition of [Aniakchak T1](../../eruptions/aniakchak-1931-t1/README.md) changes two conclusions from the [31-survey edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f8a75ce66628b250f79f56bb618107c5d55526d0/docs/methods/target-robustness.md#compare-holdouts-on-the-same-field-rows). Even without Pinatubo the distal–geographic bounds now allow either sign. The earlier upper bound was −0.00087. [Veiðivötn](../../eruptions/veidivotn-1477/README.md) adds 11 distal targets. Its eight measured beds favour distal over geographic by 0.12585 on absolute log error. Allowing the three ranges gives −0.20031 to −0.07563 on all eleven. [Hunga](../../eruptions/hunga-2022/README.md) adds 15 distal targets. All compatible depths favour distal over geographic (−0.20955 to −0.15077) and quadrants over distal (+0.04526 to +0.08556 for distal minus quadrants). [Novarupta](../../eruptions/novarupta-1912/README.md) adds 17 measurements and one minimum. These 18 favour geographic over distal at all compatible depths (+0.17035 to +0.18342 for distal minus geographic). [El Reventador](../../data/audits/reventador-2002/RESULTS.md) adds 14 measurements, two upper limits and one range. All compatible depths favour geographic over distal for this set (+0.63486 to +0.69496). For [Vesuvius 1631](../../eruptions/vesuvius-1631/README.md) the eight measurements and eleven minima favour geographic over distal throughout (+0.06662 to +0.44336). [St Vincent](../../eruptions/soufriere-st-vincent-2021/README.md) adds 11 measured depths and eight minima. They favour distal over geographic throughout (−0.45505 to −0.06354). The archive has 31 surveys under `wrapped-angular-dilution-v3` and seven under `wrapped-angular-local-direction-v6`, with thirteen engine digests in all. The distal–quadrant bounds span −0.92396 to −0.52969 on 940 pairs in the first group and **−0.10988 to +0.04084** on 217 in the second. St Vincent restores the ambiguity in the latter. Its own 19 targets favour distal over quadrants (−1.47195 to −1.02510). Without St Vincent the bounds are +0.02082 to +0.14313 on 198 pairs, compared with −0.03886 to +0.04553 on 188 before Alaska. Survey membership differs between protocols.

The positive lower endpoint in the 198-pair edition depended on two stations. At [52 and 53](../../data/audits/aniakchak-1931/reconstruction/READINGS.md) both forecasts are below the minimum of 1 cm. For any compatible bed the absolute log-error difference therefore equals the log of the quadrant median divided by the distal median. Each station alone contributes more than the aggregate lower margin of 198 × 0.02082. Leaving 52 or 53 out of scoring separately gives lower bounds of −0.01354 and −0.00866 on the other 197 targets. This calculation holds the training sets fixed.

Within Aniakchak the two rows together contribute 12.62 to the summed difference. The ten-target mean lies between +1.143 and +1.978. Omit both from scoring and the other eight allow −0.149 to +0.895. The forecasts all assign very small probabilities to exceeding 1 cm at these two sites. On the probability scale, [site 66](../../data/audits/aniakchak-1931/ash/FIELD.md) alone explains the net disadvantage of the distal holdout across five minima. Removing it from scoring changes the mean difference in negative log probability from +0.271 to −0.127. Check the [paired rows](../../data/audits/aniakchak-1931/reconstruction/holdouts.csv) before interpreting a ranking.

These are retrospective diagnostics on overlapping data, conditional on the reported units, qualifiers and archived predictions. A held depth can be a training datum elsewhere. Changing its recorded value throughout the analysis would require new fits.

## Apply the question to an archive

First verify the [source and training comparisons](../research/work/helens.md) on a common revision. In a complete checkout, for example, the following reads the two fixed sets without refitting.

~~~bash
python -IS benchmarks/target_robustness.py \
  --pairs comparisons/wrapped-angular-covariance/idw-control/helens-fixed/pairs.csv \
  --mask geographic 3 --mask distal 0 --factor 2 --budget 2
~~~

The command verifies the whole table against the `pairs.csv` digest in the [fixed-mask receipt](../../comparisons/wrapped-angular-covariance/idw-control/helens-fixed/receipt.json). For a different table in this format, supply `--sha256` with its independently reviewed lower-case digest. Reconcile edition and byte differences first. Computing a fresh hash of an unexplained change and accepting it defeats the check.

Equal depths can hide a station swap. In the second artificial example, interchanging x and y in just one sample makes a single edit sufficient for both. Neither separate minimum changes. The reader checks the one-to-one correspondence of numeric `row_id` and `code` throughout the table, including repeated appearances in different tests. It also checks target kind, value columns and consistency before excluding non-point records. When calling `point_masks` directly, pass `expected_sha256` to verify bytes as well. Structural checks alone cannot catch a consistent relabelling everywhere.

Use the [paired table](../../comparisons/wrapped-angular-covariance/idw-control/helens-fixed/pairs.csv) with the two **bed** columns and measured point rows. The measures printed for each complete sample and for its common sites use those rows only. The optional budget tests just the two complete point samples together. A shared ID and identical depth cannot establish common origin or a common calibration. Check the records. A site held in one comparison might train another. Editing its held value while leaving that other fit fixed is only a conditional calculation.

The chosen factor and budget illustrate the interface. They carry no evidence about survey errors. Choose credible groups, admissible changes and units from field evidence before drawing a scientific conclusion. Prefer a measured interval or an independently justified correction to an arbitrary stress factor. Do not equate winning on this loss with a better probability forecast, a better isopach or a better volume.

The default example uses only invented values. The [tests](../../tests/test_target_robustness.py) compare small joint problems to enumerated changes and endpoints, including deletions that leave a sample empty. A useful extension is a bound for shared stations with opposing directions or partially shared calibration groups. Keep a new physical claim distinct from a new algebraic result.
