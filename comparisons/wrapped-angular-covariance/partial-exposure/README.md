# How should incomplete ash beds enter a reconstruction?

[Registered design](PLAN.md) · [Recovery and replication](RECOVERY.md) · [Original checkpoints](fits.jsonl.gz) · [Four reporting laws](../../../benchmarks/wrapped_angular/partial_exposure.py) · [Table calculations](../../../benchmarks/wrapped_angular/partial_report.py)

**Treating every minimum as a threshold raised the integral of the median fallout map by 16–25% in these three surveys.** The threshold fit also assigned higher log density on average to measured beds in each geographic test. At Chaitén this improvement depends on a single block and accompanies larger errors in predicted median thickness. At Mount St Helens it reverses for the outermost sites.

Keep the [current convention](../../../docs/methods/reported-minimum-fitting.md) visible as a source of uncertainty. These results support reporting sensitivity to missing thickness. They do not establish one observation model for a partial collection, a missing layer and an incomplete excavation.

![Changes in median map volume, bed log score and absolute log error under three alternatives. Geographic blocks span both signs for some contrasts, including the Chaitén log score.](contrasts.png)

## Which depth was observed?

All four fits use the same sites. **Point** fits a reported minimum as if the stated depth were measured exactly. **Threshold** says only that the bed reached this depth. This is appropriate for a known fixed lower bound independent of the deposit. **Uniform** assumes that the recorded fraction of the whole bed is uniform between zero and one. **High** gives a larger typical fraction, with a Beta(3,1) distribution and median 0.794. The fraction models assume independent fractions across sites, even within one survey. None models which sites were recorded or preserved.

Use the fixed [206-site reinspection](../../../data/audits/mount-st-helens-1980/README.md), [282-site survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/README.md) and [328-site Chaitén edition](../chaiten-west/before/README.md). The Chaitén comparison predates adding the coastal challenge. The same report may carry a point during training under one law and a bound during scoring under every law.

## What changed on the maps?

| Survey | Sites with minima | Point (km³) | Threshold (km³) | Uniform (km³) | High (km³) |
|---|---:|---:|---:|---:|---:|
| Mount St Helens | 20/206 | 0.57981 | 0.69764 | 0.60750 | 0.59019 |
| Tajogaite | 20/282 | 0.14055 | 0.16360 | 0.16385 | 0.13786 |
| Chaitén | 36/328 | 0.33986 | 0.42579 | 0.37872 | 0.36540 |

Each volume integrates the pointwise median of the primary field over the whole Earth. The [three map integrals](maps.csv) at the 25th, 50th and 75th percentiles are separate surfaces. They cannot serve as quantiles of a volume distribution. There is no independent volume truth here. The same table includes median vent thickness in centimetres, and counts, extrema and medians of the [ratios at minima](minima.csv) for both the primary surface and the predictive distribution of a bed.

The [annular contributions](annuli.csv) give different physical reasons to look further. On Mount St Helens the 3–30 km band alone adds 0.1141 km³ of the net 0.1178 km³ increase from point to threshold. For Tajogaite the outermost fitted radius is about 21 km. The part beyond 30 km adds 0.0208 km³ of the 0.0231 km³ increase. At Chaitén the increase inside 30 km is about 0.0736 km³, while the part beyond 300 km **decreases** by 0.0107 km³. These are differences of extrapolations in the model's radial coordinate.

On Mount St Helens the median ratio of predicted bed to reported minimum goes from 1.16 to 9.40. A model can clear a lower bound by a large margin without a good estimate of the actual thickness. Under the threshold fit the predicted bed median falls below none of the 20 minima, while the primary median falls below three. The latent surface omits local bed variation. Even a predictive median for another bed need not reproduce a conditional reading at that site.

## Predictions for measured beds

Every number below compares threshold with point. Each score gain is the change in log predictive density of a **log thickness**. Error reduction is the decrease in absolute error of the predicted **bed median** on that log scale. Positive values favour threshold in each column. Average over measured beds within a fold, then weight eligible folds equally, as [specified](PLAN.md).

| Survey and test | Measured | Log score gain | Error reduction |
|---|---:|---:|---:|
| Mount St Helens, geographic | 180 | +0.154 | +0.231 |
| Tajogaite, geographic | 262 | +0.052 | +0.064 |
| Chaitén, geographic | 275 | +0.325 | −0.133 |
| Mount St Helens, quadrants | 180 | +0.320 | +0.079 |
| Tajogaite, quadrants | 262 | +0.031 | +0.098 |
| Chaitén, quadrants | 275 | +0.188 | −0.147 |
| Mount St Helens, distal | 52 | −1.895 | +0.696 |
| Tajogaite, distal | 71 | +0.090 | +0.115 |
| Chaitén, distal | 73 | −0.035 | −0.034 |

The [folds](folds.csv) give every score by kind and law, including unscored groups. Mount St Helens has no target in quadrant 2. The [equal-fold means](validation.csv) separate the contributing folds from the number planned. The [paired changes](paired.csv) include all six contrasts for each fold and mean. For example, at Mount St Helens the uniform fraction improves geographic median error more than threshold (+0.256 against +0.231), while its log density score drops by 0.116. There is no general ordering.

## Held-out limits and ranges

A held-out positive minimum always scores by log probability of reaching or exceeding the recorded depth, even for the point fit. Negate the log scores to obtain the requested penalties. The historical point-density scores at minima are used only to check the original implementation. Score upper limits by nonexceedance and intervals by probability inside both endpoints. Keep the three types apart.

| Geographic event | Sites | Contributing folds of four | Threshold log probability gain |
|---|---:|---:|---:|
| Mount St Helens minimum | 20 | 2 | +0.219 |
| Mount St Helens interval | 6 | 2 | +0.420 |
| Tajogaite minimum | 20 | 4 | +0.096 |
| Chaitén minimum | 36 | 2 | +0.284 |
| Chaitén upper limit | 10 | 3 | −0.014 |
| Chaitén interval | 7 | 2 | −0.310 |

A forecast that puts more probability on thick beds almost mechanically gains credit for exceeding a minimum. These scores cannot tell how much is missing above it. No distal split contains a reported minimum. The nine upper limits at distal Chaitén give a +0.019 change. In the quadrant test Chaitén's intervals favour threshold (+0.346), reversing the geographic comparison.

## Why inspect individual blocks?

The next three checks are **post hoc**. The [site counts](diagnostics.csv) show how often the two loss measures move together. In Chaitén's geographic block 3 the threshold fit improves the log score at 62 of 77 beds and reduces absolute error at just five. At **59** sites a higher density coincides with a more distant median. Observations above the upper 97.5th percentile fall from 62 to 50. A change in the tails can look successful while the central prediction worsens. The [omit-one-block means](omissions.csv) show that excluding this block reverses the geographic score change to −0.066. Excluding any one block at either of the other surveys leaves the geographic gain positive. These are reweightings of known forecasts, without refitting.

The [matched test rows](overlap.csv) show why the geographic and distal comparisons are dependent. Mount St Helens has 51 measured beds common to geographic block 3 and the outer holdout. At those same 51 sites the log score gain changes from +0.204 to −1.822 while median error improves by 0.645 and 0.708. The training sets share 153 reports. One includes JD21, the other JD1. Both are [trace values with conflicting entries in a later compilation](../../../data/audits/mount-st-helens-1980/cutler-review.csv). The number of retained labels under threshold changes from 726 to 95. A different screen could amplify the effect of changing one station. These two fits cannot tell which station has leverage relative to omitting both. The [four-condition follow-up](exchange/README.md) varies each station separately and checks the [trace reports](../../../data/audits/mount-st-helens-1980/reinspection/davis/README.md).

## Audit and limits

The [baseline comparison](baselines.csv) checks 29 original point fits and 2,653 predictions by ordered row identity, status, measured score, probability and median. The largest absolute discrepancy across the checked log values and probabilities was below $8\times10^{-12}$. Relative discrepancies in the three map integrals per full fit were below $4\times10^{-13}$. The historical checkpoint comparison includes model counts. Individual selected label identities did not survive. The [116 numerical records](numerics.csv) pass the original diagnostics. The smallest relative effective sample size is 0.8967 or higher, the largest scramble range in log evidence is below 0.00438 and the largest relative map refinement is below 0.000084. These checks concern the retained posterior. Its high retained screening mass does not bound screening error. No correction failed the specified thresholds.

Independent arithmetic from the original records reproduced the map effects, the geographic and distal measured-bed comparisons, the Chaitén block reversal and the paired Mount St Helens exchange. The cases were selected for development. Forecasts share training data, sites, field teams and potentially spatially correlated observation errors. The next tests should separate the influence of station identity from the reporting process, and use paired incomplete and final observations from the same field operation where possible.

## Reproduce without fitting

Run from the repository root with ordinary Python. The first two checks use only the standard library. The [recovery guide](RECOVERY.md) explains how to unpack and verify the underlying records using the historical engine. [Table code](../../../benchmarks/wrapped_angular/partial_report.py) accepts `--export NEW_DIRECTORY` to write a separate copy.

~~~sh
python -IS benchmarks/wrapped_angular/partial_archive.py
python -S -m benchmarks.wrapped_angular.partial_report
python -m pytest -q tests/test_partial_exposure.py tests/test_partial_report.py
python -m benchmarks.wrapped_angular.partial_plot --output results/partial-contrasts.png
~~~
