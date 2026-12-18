# Why a 28 cm fall bed can fit a 16 cm isopach field

**Pinatubo, 15 June 1991.** The [Marella survey](EVIDENCE.md) reports 28 cm of preserved climactic fall at section 3. Around its approximate position, the published model gives a regional median of 15.5–16.0 cm and a median for a new bed of 20.6–21.7 cm. The chance of recording at least 28 cm is 23–27%. The observation warrants checking how the model separates local variation from deposition. It gives little reason on its own to move the isopachs.

**Keep the current field and flag its sensitivity.** Removing spatial correlation in local bed variation raises the nominal sector's mapped median by 36–45% with all sites present. That alternative predicts five nearby measured beds better when only their neighbourhood is withheld. It loses at those same beds when the whole southwest quadrant is withheld. Neither experiment determines the original thickness independently.

[Field record and search](EVIDENCE.md) · [Initial plan](PLAN.md) · [Exploratory comparisons](FOLLOWUP.md) · [Checks and replay](CHECKS.md) · [Published eruption](../../../../eruptions/pinatubo-1991-layer-c/README.md)

![A graph of field and bed medians near Marella and the reversal from a local score gain of 0.132 to a loss of 0.166 at the same five beds with the southwest quadrant omitted.](comparison.svg)

## Is the reported thickness surprising?

The source gives about 12 km on the southwest flank. For a nominal window use 11–13 km and bearings 202.5–247.5° around the registered vent. These are ranges of predictions over 95 locations. The endpoints describe sensitivity to location. No probability is assigned to any location. Section 3 enters **none** of the fits as a new record.

| Training sites | Regional median, cm | New bed median, cm | P(bed ≥28 cm) | P(bed ≥31 cm) |
|---|---:|---:|---:|---:|
| All 235 | 15.48–16.02 | 20.62–21.73 | 22.7–26.5% | 15.9–18.9% |
| Omit two possible matches | 15.51–16.06 | 20.63–21.78 | 22.8–26.8% | 16.0–19.2% |
| Omit all eight nearby reports | 16.06–16.92 | 21.49–22.95 | 26.5–32.0% | 19.2–24.0% |

No default treatment approaches the planned 5% or 95% tail criterion. Even in the outer 8–16 km, 180–270° window, the lowest probability for 28 cm is 14.2%. The 31 cm scenario asks about possible erosion. No restoration was applied. Removing eight reports changes the nominal regional median by +3.8 to +5.7%. The five measured beds (17–33 cm) all fall within their respective 90% prediction intervals after removal. Those intervals are wide, spanning roughly 11 to 43–48 cm. At the three reported minima, exceedance probabilities are 63% at 20 cm and about 91% at both 13 cm sites. These are separate event checks.

[Locations](roster.csv) · [Ranges](ranges.csv) · [All nodes](nodes.csv) · [Relative changes](changes.csv) · [Omitted readings](withheld.csv)

## Where does the gap come from?

The [wrapped model](../../../../docs/methods/wrapped-angular-covariance.md) allows nearby readings to share departures from the regional log thickness. Conditioning on nearby beds can shift the expected log reading at a new site. The map uses only the regional component. Local variation could represent preservation, unresolved fallout structure or a common survey effect.

The default fits place about 99.4% of retained weight on the 30 km residual scale. That is a model choice among discrete alternatives. It supplies no measured distance for a physical process. The exploratory comparison rebuilt the entire fit under the option of independent bed scatter. This matters because that option has negligible retained weight in the original screen.

With all sites present, the field to bed median gap shrinks from 4.94–6.04 cm to under 0.03 cm. With eight removed it shrinks from 5.18–6.33 cm to under 0.061 cm. The regional median rises by 39–50% in the latter comparison. The bed median changes by less than 14% in both nominal comparisons. The data can support quite similar bed forecasts with materially different regional fields. A volume change cannot be inferred from a local median shift.

[Component weights](fits.csv) · [Gap test](gaps.csv) · [Precision](precision.csv)

## Can the local score gain travel?

Compare the independent fit with the default, in natural-log score per held reading. Positive values favour independent scatter. Each measurement uses a density on log thickness. A minimum uses the probability of reaching the stated thickness, an upper bound uses the probability below it and a range uses probability between its limits. Training retains the [published point treatment of minima](../../../../docs/methods/reported-minimum-fitting.md).

| Omission | Beds scored | Mean change | Improved | Minima scored | Mean change | Improved |
|---|---:|---:|---:|---:|---:|---:|
| Eight local sites, 227 retained | 5 | +0.132 | 5 | 3 | +0.053 | 3 |
| Southwest quadrant, 156 retained, same eight scored | 5 | −0.166 | 1 | 3 | +0.013 | 1 |
| Entire geographic design | 147 | −0.133 | 39 | 31 | −0.012 | 17 |
| Entire quadrant design | 147 | −0.155 | 32 | 31 | −0.380 | 6 |
| Distal quarter | 26 | −0.005 | 17 | 3 | −0.013 | 1 |

The same-eight comparison came after the wider test. It holds the evaluation sites fixed. For example, K-27 (17 cm) changes from a small gain of +0.015 to a loss of −0.377. The alternative's median increases from 23.2 to 25.0 cm while the default moves from 22.5 to 21.6 cm. Nearby training coverage, the distribution of distances and the inferred model weights can change together.

Across the nine published groups, three of four geographic groups and all four quadrants show mean measured losses beyond 0.01 at both integration powers. The remaining geographic group and the distal test are within the decision margin. **Do not pool these designs.** Each of the first two complete designs tests the same 235 sites once. The distal set overlaps them. Whole-design means weight reports equally within kind.

The largest opposing measured effects are in quadrant 0. [Two Figure 7 readings](../../../../data/audits/Pinatubo-1991/visual/p7-01.png) 13 km apart give 4.5 cm at P7-005 and 0.5 cm at P7-008. The independent bed medians move to 1.01 and 0.59 cm from 4.01 and 2.40 cm, with score changes −1.60 and +2.00. Even leaving out its single largest loss from scoring, each of the seven clear losing groups still loses by at least 0.03 at power 13. This arithmetic check keeps the fitted training data fixed.

[Per reading](events.csv) · [All folds and reported kinds](folds.csv) · [Numerical qualifications](CHECKS.md#which-scores-remain-sensitive)

## Decision

This is development evidence. The survey, earlier forecasts and local results were visible before designing the broader challenge. The field paper may revisit existing sites. Keep the 28 cm reading available for geographic sensitivity, with no extra fitted row and no reinterpretation as a whole-eruption total. At a new survey, predefine a comparison of the same measured walls across widening omissions. Seek nearby repeats with measured contacts, known exposure time and independently assessed preservation to separate primary structure from local variation.
