# Calbuco 2015 · what changes when a depth is only a limit?

**Restoring eight inequality signs reduced the integral of the median thickness map by 1.16%.** At seven of the eight locations the middle half of the smooth field distribution still falls entirely on the wrong side of the reported threshold. The aggregate result says little about the accuracy of a local thickness or the true total. We keep the catalogue unchanged.

[Source comparison](../README.md) · [Design](PLAN.md) · [How to reproduce](REPLAY.md) · [Likelihood controls](CONTROLS.md) · [Further two-site test](pair/PLAN.md)

**Follow-up.** A [retrospective prediction study](withheld/README.md) removed the seven opposed reports together. Even allowing for local variation and scatter, their joint probability was about 3.81 × 10⁻¹⁴. The sites were selected after seeing these profiles. The [individual probabilities](withheld/probabilities.svg) and field dates show where to check the interpretation.

In a [conditional selection study](selection/README.md), allowing seven disagreements anywhere among the eight sites raised the model probability about 105 times compared with requiring them at the seven named sites. The reporting protocol remains unknown.

## One survey, two different quantities

The study covers the mapped fallout of the 22–23 April pulses combined. It uses the [original sites](../../../../../data/audits/calbuco-2015/README.md) and inherited model, including its assumptions about the unobserved sector. Integrating the pointwise median gives one number per fitted surface. The integral of a pointwise quartile does not in general give that quartile of the **total**. All volumes below refer to the integrated maps, in km³.

| Treatment | Sites | Lower quartile | Median | Upper quartile | Median share beyond 509.31 km |
|---|---:|---:|---:|---:|---:|
| Inherited points | 205 | 0.37174 | 0.59282 | 1.03263 | 40.83% |
| Four upper limits | 205 | 0.36677 | 0.58575 | 1.02209 | 40.89% |
| Four lower limits | 205 | 0.37165 | 0.59244 | 1.03139 | 40.66% |
| Both sets of limits | 205 | 0.36713 | 0.58594 | 1.02172 | 40.78% |
| Both sets plus two upper limits | 207 | 0.36694 | 0.58545 | 1.02045 | 40.75% |
| Six upper limits, lower readings at face value | 207 | 0.36689 | 0.58562 | 1.02130 | 40.88% |

The [outer share](rings.csv) uses the integral over the final annulus divided by that over the whole median map. The edge is the largest sampled radius in the equal-area coordinates. Inside it, angular coverage still leaves a [239° gap](../ledger/README.md). The six similar shares all depend on the same regional continuation. Their agreement cannot validate it.

## Which readings matter here?

Changing just the four upper limits reduced the integral by 1.1924%. Restoring the four lower limits alone reduced it by 0.0634%. When the upper limits were already in place, restoring the lower limits **increased** the integral by 0.03295%. The [log interaction](interaction.csv) was +0.00096383. These are small conditional changes at one numerical setting. No [predeclared contrast](contrasts.csv) reached the 10% trigger for repetition at power 13. No inference of a reliably positive effect follows from the small reversal.

Fitting the four minima at their thresholds, as in the public convention, instead of conditioning on the lower limits changes the 205-site signed integral by −0.03294%. At 207 sites the corresponding change is +0.02906%. The [builder](../../../../../benchmarks/wrapped_angular/calbuco_qualifiers.py) checks the numerical equivalence of those treatments to the designated reference arms, including reversal of the fitting representation using the recorded minima.

Adding V-Cz.18 and V-CAL002 as **upper limits** reduces the signed integral by 0.08343%. A [legacy stress test](../../../../../data/audits/calbuco-2015/SENSITIVITY.md) saw +41.61% on adding both as 1 cm **points**. In that comparison the other eight observations also had different treatment. The estimates do not isolate the effect of a single report. A [registered follow-up](pair/PLAN.md) crosses omission, limit and point at each position on the same background. The point cases stress a transcription choice. They have no support as exact measurements.

## Why the smooth field can disagree with the report

![Threshold directions and smooth-field quartiles for eight signed sites and two additional limits](limits.svg)

[All thresholds and predictions](probes.csv). In the signed case the three stations V-Cz.19, V-Cz.n.a.1 and V-CAL022 report less than the lower end of their smooth field bands. All four lower-limit stations report more than the upper end. The same seven differ in all six fits when compared against the original signs. At V-Cz.9 the report exceeds 3 cm and the signed smooth median is 0.305 cm. At V-Cz.19 the report is below 0.01 cm and the smooth median is 0.174 cm. These comparisons were made **after** seeing the profiles. They are descriptive, with no held-out prediction or test of sampling frequency.

The [regional likelihood](../../../../../src/empirical_isopach/models/wrapped_angular/regional.py) allows local spatial variation and independent scatter around the regional field. Conditioning respects the bounds on a completed **report**. The [smooth map](../../../../../src/empirical_isopach/models/wrapped_angular/field.py) excludes those observation terms. The completed reports passed the limits in both scrambles of every applicable fit. Changing a fitted limit need not force the smooth field through it. Whether the variation in this model is a credible explanation for the observed discrepancies remains open.

A second problem is comparability in the field. The [station audit](../ledger/README.md) places V-Cz.n.a.2 (>1 cm on 30 April) and V-CAL022 (<0.05 cm on 2 July) 6.382 km apart. They differ in collection date and surface information. Even on 30 April the limits at V-Cz.19 and V-Cz.n.a.2 imply a contrast above 100-fold over 32.708 km if interpreted as error-free comparable depths. The signs have evidence. The stability of a single continuous deposit over the sampling period is a separate question.

On the [three fixed bearings](historical.csv) the last sampled 0.1 cm exceedance toward Junín moves from 480 km to 475 km in every upper-limit case. None of the five other distances changes. This is one 5 km grid step on a ray. It gives no precision within that step and tells us nothing directly about unsampled directions.

## Check the evidence

**Contains data supplied by UKRI.** [UKRI attribution, access and source hashes](../sources/). The [design](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8ee04d9887054e13127c0e947df9244714adaeaf/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/PLAN.md) preceded the six fits. Results use the [fixed driver](https://github.com/siyulai21/tephra-fallout-isopachs/tree/eeca15a8f34c62d2734b0b65a08aab02f477b0bc) and matching dependencies. Each [record](fits/) contains its method and input hashes, fit diagnostics, integration, completion checks and site summaries. There is no need for private logs or original workbooks to check these calculations.

~~~sh
python -IS benchmarks/calbuco_signed_results.py
~~~

The [independent calculation](../../../../../benchmarks/calbuco_signed_results.py) uses standard Python and decimal arithmetic. It checks both checksums per fit, the six case definitions, convergence quantities, ordered quartiles, ring sums, the archived control, [summary table](cases.csv), derived tables and figure. The non-ray replay differences stay below 3.18 × 10⁻¹³ relative. The six distances match exactly. Across the six fits the minimum retained screening mass exceeds 0.99999, the recorded maximum residual is below 3 × 10⁻⁶, the lowest relative effective sample size exceeds 0.9994, log-evidence differences are below 0.000196 and the largest relative integration change is below 1.34 × 10⁻⁶. These checks address the specified numerical approximations. They cannot bound the contribution of omitted components to field volume or settle field preservation. For a new fit follow the [replay instructions](REPLAY.md).
