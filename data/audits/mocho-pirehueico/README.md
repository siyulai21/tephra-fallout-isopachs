# Pirehueico · MC5

## Local section coverage

**mocho-pirehueico** · Of the previously undecided sections, 23 were judged complete and 0 partial. Rawson SD6 reports the bulk MC5 fall at these exposures. Treat those thicknesses and the undivided lake markers as local inventories, with the original uncertainty in unit boundaries.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

See the [section audit](../../sources/mocho-choshuenco/README.md#airfall-across-phases) and [phase table](../../inputs/mocho-pirehueico-phases.csv) for the other airfall units and the evidence for local completeness. This page describes the signed survey.

[Case and maps](../../../eruptions/mocho-pirehueico/) · [Source search, bibliography and crosswalk](../../sources/mocho-choshuenco/) · [All 45 decisions](localities.csv) · [Coverage](coverage.csv) · [Source hashes](provenance.json)

The target is the Plinian fall sequence at 11,549–8,828 cal yr BP. Rawson et al. §3.2.1.2 and Table 6 give a 2.0 km³ fall estimate. Of 31 workbook records and 14 additional checks, 30 positions have usable bed thickness. All are east of the source. Western contours and the near-vent field have little direct support.

## Resolving the section totals

At type column E (SD6-109, 130114-1), Table 3 separates four primary pumice beds A, C, D and F. Their thicknesses sum to 60 + 62 + 80 + 18 = **220 cm**. B and E are 10 and 9 cm ash beds of uncertain emplacement. Accept **220–239 cm** at the published minute position. The workbook's 145 cm total is inconsistent with the enumerated components. It remains in the ledger and a separate refit. Keep the underlying unrelated scoria out of the sum. Composite column F records the unit with no separable local total. The later HT 07-04.1 sample represents the same area.

The 3 m exposure at SD6-105 includes a 25 cm bomb. Only the bed is a thickness observation. At SD6-107 both coordinate fields read −39.924129. Table A.6 places a reported 1,400 cm at 39.92° S, 71.53° W, far east of the reported 3 m maximum. No independent section supports either the extreme value there or a decimal correction. Retain the unresolved pair only as a stress test. At SD6-110 and 121 the outcrop identifiers match two other unit registers each, allowing a coordinate repair. The second retains a >50 cm qualification.

## Argentine transect

Cottet describes six separate correlated profiles at Cu1, Cu2, Cu8, Cu3, Cu5 and Cu15. Keep their local thicknesses, including the 8–12 cm range at Cu2 and the 42 and 75 cm beds at Cu5 and Cu15. Cu7 does not expose the target reliably. Cu18's weathered host has no intact, quantified fallout contacts. C-T13 gives 10.2 cm of primary fallout at Carirriñe, LT-1A0 gives 1–1.5 cm and Rawson records 27 cm near Junín. The core can be affected by focusing. Cottet describes sharp but irregular contacts at LT-1A0 and correlates it with the later LT-120515 visit north of Lanín. The local 1–1.5 cm thickness is distinct from the 0.2 cm maximum particle size, the underlying unit and the tentative contour on Figure 134. The weaker 1.5 cm ceiling discards the measured lower endpoint solely for a sensitivity test.

Refits test removal of E, its 145 cm workbook value, its 220 cm minimum, omission of both repaired positions, omission of Cottet's sections, omission of LT-1A0, its upper endpoint alone and the disputed 14 m reading at the appendix coordinate.

The [refits](wrapped-sensitivity.csv) give 2.908 km³ for the accepted survey and 2.885–2.910 km³ for the three alternatives at E. The estimated reach of 4 cm along 94.1° remains 180 km in those four fits. Removing Cottet’s data shortens it to 140 km and lowers the integral to 1.950 km³. Removing LT-1A0 alone or retaining only its upper bound gives 2.352 and 2.355 km³ respectively. Both contacts matter to the distal constraint. Admitting the disputed 14 m reading at the appendix position raises the integral to 3.303 km³. The original field evidence governs the decision to exclude it.

## Replay

The [archive inventory](archive-sites.json) records 14 located checks outside the likelihood. The ledger also retains duplicate and unlocated records where applicable. A minimum enters the fit at its endpoint and counts as a one-sided event when held out. Any range retains both endpoints. The [sensitivity refits](wrapped-sensitivity.csv) use independent whole-Earth quadrature, four fixed prediction sites and a 5 km sampling interval on the bearing to the last site. Small differences from the published grid integrals can arise from quadrature.

```sh
python -m benchmarks.mocho_airfall mocho-pirehueico --verify
python -m benchmarks.wrapped_angular.survey_sensitivity mocho-pirehueico --verify
```
