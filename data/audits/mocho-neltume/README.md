# Neltume · MC4C

## Local section coverage

**mocho-neltume** · Of the previously undecided sections, 1 were judged complete and 0 partial. The two Palguín descriptions refer to the same MC4 fall. Use their bracket as one whole local deposit. No second station or sum is implied.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

See the [section audit](../../sources/mocho-choshuenco/README.md#airfall-across-phases) and [phase table](../../inputs/mocho-neltume-phases.csv) for the other airfall units and the evidence for local completeness. This page describes the signed survey.

[Case and maps](../../../eruptions/mocho-neltume/) · [Source search, bibliography and crosswalk](../../sources/mocho-choshuenco/) · [All 105 decisions](localities.csv) · [Coverage](coverage.csv) · [Source hashes](provenance.json)

Rawson et al. §3.2.1.1 describes a zoned Plinian pumice fall. Its 12,393–10,389 cal yr BP age and 5.3 km³ fall estimate come from Table 6. There are 87 workbook entries and 18 additional checks. Of 63 accepted sites, 33 are north of the source and 16 northeast. Southern contours rely on continuation across the unsurveyed sector.

## Outcrops and incomplete sections

- The 8 m bed at 160114-1 (SD6-092) is explicit in the text. A separate section 28 m away has different thickness and clast measurements. Keep the separate logs. Rows 25 and 89 are lower limits of 450 and 160 cm. Row 41 gives the full local range of 450–600 cm.
- SD6-036 records 11 cm at 030114-4. Seven centimetres of basal colour zoning is part of that bed. At B, the 300 cm type reading and MP/ML pair match row 9. Do not assign another 300 cm to the rounded type position or to the 3.3 cm clast at row 88. The text confirms 63 cm near Villarrica, 27 cm near Lanín and a separate 7 cm exposure at Curarrehue. Preserve the conflicts in names and coordinates.
- The [regional site crosswalk](../../sources/mocho-choshuenco/fontijn/) and [Palguín contact readings](../../sources/mocho-choshuenco/fontijn/sections.md) distinguish repeat samples from thicknesses. Use 32–39 cm for the two logs at one Palguín site. Glass sampling depths at Las Ranas and Villarrica leave the top or base unconstrained.
- At Carirriñe C-T1 the basal recovery ends within the bed. It preserves at least 1.2 cm. Cu1-5 gives 12–15 cm. Cottet's remaining named profiles offer incomplete exposure or uncertain correlation. The [Liquiñe terrace](../../sources/mocho-choshuenco/liquine/) contains reworked lenses in sand. Neither the terrace thickness nor a blank log bounds primary fallout.

The refits omit the maximum, the three minima, the Argentine profile and core together, and the Palguín log separately. One further check uses only the basal 7 cm as a minimum at SD6-036.

## Replay

The [archive inventory](archive-sites.json) records 39 located checks outside the likelihood. The ledger also retains duplicate and unlocated records where applicable. A minimum enters the fit at its endpoint and counts as a one-sided event when held out. Any range retains both endpoints. The [sensitivity refits](wrapped-sensitivity.csv) use independent whole-Earth quadrature, four fixed prediction sites and a 5 km sampling interval on the bearing to the last site. Small differences from the published grid integrals can arise from quadrature.

```sh
python -m benchmarks.mocho_airfall mocho-neltume --verify
python -m benchmarks.wrapped_angular.survey_sensitivity mocho-neltume --verify
```
