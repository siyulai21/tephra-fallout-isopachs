# Enco · MC15C

See the [section audit](../../sources/mocho-choshuenco/README.md#airfall-across-phases) and [phase table](../../inputs/mocho-enco-phases.csv) for the other airfall units and the evidence for local completeness. This page describes the signed survey.

[Case and maps](../../../eruptions/mocho-enco/) · [Source search, bibliography and crosswalk](../../sources/mocho-choshuenco/) · [All 63 decisions](localities.csv) · [Coverage](coverage.csv) · [Source hashes](provenance.json)

The sub-Plinian scoria fall dates to 1,695–1,465 cal yr BP. Rawson et al. §3.2.1.5 and Table 6 give 0.7 km³ of fall and 1.0 km³ of current deposits. [Cottet, p. 211](https://doi.org/10.35537/10915/100076) explicitly assigns VEI 5 to the eruption. [Feignon et al.](https://doi.org/10.1007/s00445-022-01550-y) discuss the 1.7 km³ event and sample VMJ32 from the current deposit. Its clasts supply no extra MC15C measurement.

Of 53 workbook records and ten additional checks, 42 have usable bed values. All are east of the reference point. The 28 northeastern sites have large leverage. Erosion beneath density currents, relief and short exposures limit what the other sectors can tell us.

## Isolating the scoria fall

At type section K (SD6-184), 12 cm of MC15C is distinct from earlier falls and a separate 110 cm current. The text confirms 2.1 m of fall at row 215. The 13 cm bomb there describes grain size. Both thickness registers place the >150 cm reading at row 228. The SD1 photo O identifies MC18 at another latitude. Retain the shared position of the thickness registers with an explicit omission check.

MC15D valley fills, erosive contacts, ballistics, lahars and the Refugio photograph fail to delimit intact MC15C sections. At [Lago Riñihue](../../sources/mocho-choshuenco/fontijn/) glass analyses support correlation but cannot resolve a primary bed thickness. Carirriñe C-T53 is 19.5 cm in total. The individual primary components and completeness of MC15C are unresolved. A ceiling on the whole preserved host would require complete capture of the target.

The refits omit row 228, the 2.1 m maximum or the entries flagged as lacking chemistry. A final scenario treats C-T53 as a 19.5 cm ceiling under the additional complete-capture assumption.

## Replay

The [archive inventory](archive-sites.json) records 18 located checks outside the likelihood. The ledger also retains duplicate and unlocated records where applicable. A minimum enters the fit at its endpoint and counts as a one-sided event when held out. Any range retains both endpoints. The [sensitivity refits](wrapped-sensitivity.csv) use independent whole-Earth quadrature, four fixed prediction sites and a 5 km sampling interval on the bearing to the last site. Small differences from the published grid integrals can arise from quadrature.

```sh
python -m benchmarks.mocho_airfall mocho-enco --verify
python -m benchmarks.wrapped_angular.survey_sensitivity mocho-enco --verify
```
