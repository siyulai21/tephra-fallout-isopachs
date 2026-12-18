# Taal, January 2020 · How much ground is inside each contour?

**The published map supports adding the area entries. The published volume plot uses them individually.** At 0.5 mm the map encloses roughly 8,400–8,700 km². The seven [table entries](levels.csv) sum to 8,605 km², the extent given in the text. The fitting plot places that same level at about 3,865 km², the last entry alone. This matters because a thickness–area curve requires all the ground inside each contour. A table of individual strips must first be accumulated from thick to thin.

[Read the field evidence](EVIDENCE.md) · [Check the arithmetic and source graphics](CHECKS.md) · [Download the estimates](results/volumes.csv) · [Other comparisons](../README.md)

![Taal map areas agree with cumulative entries for all three outer contours. At the tabulated 45 cm, the three volume estimates increase with cumulative areas. Capping the Weibull at one metre instead reduces its volume.](comparison.svg)

## Two decisions change the answer

**1. Which area?** For all three outer contours the scale bar and coordinate ticks each give areas within 3% of running sums. A second reading at another resolution supports this result. In the separate fit plot all seven x positions lie within 1.2 pixels of the square roots of individual entries. The outer point would move 180 pixels for the running sum. This is strong evidence for a mismatch in the published record. The original polygons, masks and fitting file would establish exactly where it arose. Keep both interpretations until those are available.

| Bulk fallout, km³ | Entries as printed | Running sums | Change |
|---|---:|---:|---:|
| Two exponential segments | 0.05679 | 0.07804 | +37% |
| Truncated power law | 0.04148 | 0.05580 | +35% |
| Weibull | 0.09040 | 0.14148 | +57% |
| Same Weibull capped at 1 m | 0.05205 | 0.07697 | +48% |

**2. How thick inside the first contour?** The 45 cm contour encloses 22.90 km². The fitted Weibull puts **62%** of its volume inside that area using the printed entries and **59%** using running sums. This implies mean depths there of 2.46 and 3.65 m. Both curves rise without limit towards zero area. Limiting thickness to 1 m after fitting removes 42% and 46% of the volumes while leaving every prediction at the seven levels unchanged. A reported observation of about 1 m near the rim motivates this test. It cannot establish a maximum or mean. The power law instead leaves out the very centre. These conventions answer different questions.

The paper gives three readings of the innermost level. The tables use 45 cm, the map shows 40 cm and the text says 40 mm. Only the first two preserve contour order. Taking 40–50 cm at fixed area gives Weibull volumes of 0.087–0.093 km³ using individual entries and 0.117–0.159 km³ using sums. Neither the mapped line nor the photographed boat is an independent check on a 45 cm measurement.

## What can we conclude?

- **The seven contours do not settle a 0.100 km³ comparison.** Even with a hypothetical 1 m cap and no deposit beyond 16,900 km², two continuous monotone curves through the exact printed pairs give 0.07367 and 0.10967 km³. The [counterexamples](results/alternatives.csv) establish mathematical freedom. They do not select a preferred geology.
- **Surge addition requires separate evidence.** On the published central Weibull estimate, a fully additional 0.019 km³ surge already takes the sum above 0.100 km³. The exposures do not establish that separation. We give no new eruption classification, preferred fall volume or estimate of the whole unrest period.
- **Distances also need a units check.** Along the labeled downwind axis of Fig. 5 the distal curve halves in about 16.8 km. The text gives 9.49 km. Dividing by √π reconciles all four plotted spans with the text within 2%. That operation converts √area to equivalent circular radius. It needs a separate justification for directional distance.
- **Keep the survey as a recovery lead.** Talisay has a photographed 40 mm section with four layers. Tagaytay reportedly lacks the basal layer. These are promising tests for a joint phase model once section identities, coverage and dates can be matched. No station was inferred from a contour and no catalogue input, released fit or default method changed.

This is a **publication audit and method development** on shared evidence. The map, article and model output are related products. None provides independent validation of the mapped deposit. The [initial plan](PLAN.md), [numerical follow-up](FOLLOWUP.md), [area question](AREA.md) and [direction check](DIRECTION.md) record what was already known at each decision. Close this replay. For other published contours, first compare the outer footprint with both the last entry and the sum, then check how the curve treats the unmeasured interior. For Taal, the highest-value next evidence is the [original area definition and dated field records](EVIDENCE.md#what-would-resolve-it).

Source quantities © [Balangue-Tarriela et al. (2022)](https://doi.org/10.1007/s00445-022-01534-y) and [Lagmay et al. (2021)](https://doi.org/10.1038/s41598-021-94866-2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our traces, fits and chart are new.
