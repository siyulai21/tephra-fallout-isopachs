# How much does choosing the seven sites matter at Calbuco?

**Searching all eight sites made seven disagreements about 105 times as likely as requiring them at the seven named sites.** Even with that freedom, the fitted model gave only about four chances in a trillion. This describes hypothetical surveys where every site reports a sign at a fixed threshold. We could not establish that anyone surveyed Calbuco this way.

[Design](PLAN.md) · [Source readings](READINGS.md) · [Calculation and checks](REPLAY.md) · [Earlier map comparison](../README.md) · [Earlier prediction](../withheld/README.md)

## What counted as a disagreement?

The deposit is the mapped 22–23 April 2015 fallout. At Cz.n.a.2, for example, Table S3 gives **more than 1 cm**. The [signed map](../probes.csv) puts the middle half of smooth thickness between 0.16 and 0.24 cm there. The map disagrees. A measurement can differ from that regional surface because the local deposit varies and the observation has additional scatter.

At each site, ask whether the refitted smooth field gives less than a one-in-four chance of lying on the reported side. The seven sites meeting this rule in the original comparison were chosen after seeing the map. We then treated their identities as fixed and compared two ways of evaluating **the same simulated surveys**. One requires all seven named sites to disagree. The other lets the analyst choose any seven disagreements after fitting.

We held 197 background reports fixed and enumerated every possible combination of above and below at the remaining thresholds. The eight-site study uses the signed historical roster. The ten-site study restores Cz.18 and CAL002 as well. Each combination gets a probability and a new posterior map, using all its signs together. A second calculation keeps the background map fixed. The map updates changed no disagreement classifications here. They can change classifications in [other examples](../../../../../../tests/test_calbuco_selection.py).

| Eligible sites | Surveys counted | Named seven | At least seven anywhere | Ratio |
|---|---|---:|---:|---:|
| 8 | All | 3.81 × 10⁻¹⁴ | 3.99 × 10⁻¹² | 104.6 |
| 8 | Exactly four above | 1.64 × 10⁻¹³ | 1.49 × 10⁻¹¹ | 90.5 |
| 10 | All | 3.81 × 10⁻¹⁴ | 1.76 × 10⁻¹¹ | 462.3 |
| 10 | Exactly four above | 1.62 × 10⁻¹³ | 2.74 × 10⁻¹¹ | 168.9 |

The four-above rows condition on the observed number of lower bounds. The remaining signs are free in the all-survey rows. The [previous prediction](../withheld/README.md) instead held Cz.17 below 1 cm and required seven specific directions. Its numerical similarity to the first named probability does not make these the same event.

## Why can the ratio exceed eight?

The seven named sites form an unusually difficult set for this model. **One other set accounts for 85% of the probability of seven or more disagreements.** It leaves Cz.n.a.2 in agreement and brings Cz.17 into disagreement. Both have a 1 cm threshold. Another 13% comes from leaving Cz.19 in agreement. Arbitrary sets of seven have very different chances of disagreeing.

| Only site agreeing among the eight | Pattern number | Share of the probability of seven or more disagreements |
|---|---:|---:|
| Cz.n.a.2 | 195 | 84.90% |
| Cz.19 | 215 | 12.86% |
| Cz.17, as observed | 209 | 0.95% |
| Cz.n.a.1 | 219 | 0.84% |
| CAL022, Cz.9, CAL044 or CAL039 | 243, 210, 83, 147 | 0.44% |
| None | 211 | 0.005% |

Two **exploratory** comparisons put this in perspective.

* Draw seven sites uniformly before seeing any reports. Relative to this random panel, searching all eight raises the probability **8.00 times**. Searching all ten gives **119 times** the random-panel probability. In a survey with eight disagreements, all eight seven-site panels succeed. With exactly seven, only one succeeds.
* The ten-site roster also changes the geometry used to set the prior. To isolate the search alone, keep those same ten reports and the same refitted maps. Allow selection among the first eight, then among all ten. The probability rises from 3.99 × 10⁻¹² to 1.76 × 10⁻¹¹, a factor of **4.41**. The two additional sites are needed to reach seven in 77.3% of that latter probability.

## Decision

The effect exceeds the prespecified factor of two in every scenario. Searching these sites matters considerably and still leaves the pattern hard to reproduce. This does not establish a probability of field error, a correction factor for other surveys or a reason to remove particular reports. Selecting the **roster itself**, varying the thresholds after seeing depths, preservation over two months, local changes in deposition and an inadequate spatial model remain possible explanations. The background inherits uncertain ranges and the CAL093 scale conflict.

Close this conditional comparison. Reopen field selection with a dated itinerary including misses, site and threshold assignments, observer instructions and a crosswalk to the reports. Reserve new observations for prospective checks. Keep the [two-site assignment experiment](../pair/PLAN.md) separate. No accepted data, fitted maps, volume estimates or default rules change.

**Contains data supplied by UKRI.** [Van Eaton et al. sources and Open Government Licence](../../sources/README.md) · [Mingari et al. v1, CC BY 4.0 and transformations](../../ledger/REPLAY.md)
