# Huilo · MC9A

See the [section audit](../../sources/mocho-choshuenco/README.md#airfall-across-phases) and [phase table](../../inputs/mocho-huilo-phases.csv) for the other airfall units and the evidence for local completeness. This page describes the signed survey.

[Case and maps](../../../eruptions/mocho-huilo/) · [Source search, bibliography and crosswalk](../../sources/mocho-choshuenco/) · [All 49 decisions](localities.csv) · [Coverage](coverage.csv) · [Source hashes](provenance.json)

The main pumice fell 8,422–7,982 cal yr BP. Rawson et al. §3.2.1.3 and Table 6 give 2.2 km³. Exclude the overlying MC9B scoria. The 43 workbook entries and six additional checks yield 37 fitted sites. SD6-136 records 13 cm on the western flank. SD6-174 gives a 40 cm ceiling north of the vent, 0.65 km west of its meridian.

## Thick flank beds and mixed deposits

Column C separates 166 cm of pumice from 10 cm of scoria. The field account reports 330 cm in the reserve. Both SD6 and Table A.6 also record 5–10 m and 9 m on the high flank (rows 140–141). These are closely spaced but individually logged outcrops. The text's reserve measurement and the reported 25 cm clast supply no upper bound there. Keep both thick deposits and test their joint leverage. Use column E's published minute position for SD6-138. Row 174 gives a genuine <40 cm local limit. At row 170 the inequalities apply to clasts alone.

At [Liquiñe T2](../../sources/mocho-choshuenco/liquine/) use the reported 10 cm pumice over a palaeosol. Only the position needed registration. At Carirriñe C-T17, the published contacts at 595.8 and 593 cm imply 2.8 cm while Table 4 gives 3.1 cm. The bed mixes scoria and pumice. No reliable boundary isolates MC9A and the full local preservation of that component is uncertain. Keep the core as a contextual record. The <20 cm in the later HT 08-03.1 description refers to another component.

Refits remove the two thick sites together, E, Liquiñe or SD6-174 (historical scenario ID `without-western-ceiling`). A separate scenario assumes that the complete local fall fits within the larger 3.1 cm host at C-T17. That assumption is unverified.

## Replay

The [archive inventory](archive-sites.json) records 12 located checks outside the likelihood. The ledger also retains duplicate and unlocated records where applicable. A minimum enters the fit at its endpoint and counts as a one-sided event when held out. Any range retains both endpoints. The [sensitivity refits](wrapped-sensitivity.csv) use independent whole-Earth quadrature, four fixed prediction sites and a 5 km sampling interval on the bearing to the last site. Small differences from the published grid integrals can arise from quadrature.

```sh
python -m benchmarks.mocho_airfall mocho-huilo --verify
python -m benchmarks.wrapped_angular.survey_sensitivity mocho-huilo --verify
```
