# La Soufrière, St Vincent, April 2021

## Local section coverage

**soufriere-st-vincent-2021** · Of the previously undecided sections, 0 were judged complete and 17 partial. At the 16 numbered sites the disjoint measured beds fall short of the independent total in the Cole locality survey. For example SVG-08 records 2.5 cm of the 3 cm deposit. Keep these subsets and tentative XA partial. The eight verified stacks retain their original classification.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

**Principal edition.** [Preserved sequence and inclusion decisions](AIRFALL.md) · [All 73 observations](https://siyulai21.github.io/tephra-fallout-isopachs/#soufriere-st-vincent-2021) · [Reconstruction and limits](../../../eruptions/soufriere-st-vincent-2021/README.md)

## Phase register

The [companion CSV](../../inputs/soufriere-st-vincent-2021-phases.csv) has **161 readings at 75 locations**. The 73-site [principal survey](AIRFALL.md) still represents the preserved sequence. Use the two editions separately. Adding a sequence depth or minimum to its components would count the same fallout twice.

| Evidence | Decision |
|---|---|
| [Constantinescu et al. Table S1](https://doi.org/10.6084/m9.figshare.23507363.v1) | Keep 59 U1 and 71 U2 depths in cm at the original metre positions. A measured component can be complete for that component while giving only a minimum for the event. At S1-28 use Cole Fig. 10a's 4 mm (0.4 cm) for U1. The printed 4 cm exceeds even the local total of 20 mm. Retain the [existing exclusions](localities.csv) at 43, 44, 46, 47, 73 and both Barbados samples. |
| [Cole et al. Fig. 10c](figures/C10c.svg) | Keep 16 U3 doublet depths. The value covers the mapped unit, including the ash between lapilli beds where present. No extra L1 or L2 term. |
| [Fig. 10d](figures/C10d.svg) | Keep 12 combined U4–7 measurements as one field named `U4_7`. Units 6 and 7 have restricted occurrence. Panel d cannot establish which of the four beds survive at a site. Never give the combined value to each bed. |
| [Fig. 10e](figures/C10e.svg) | Keep XA once as a tentative 5 mm deposit with unknown phase coverage. At the other locations prefer the resolved units for this register. The 25 original preserved totals remain available in the principal edition. No measured residual follows from their differences. |

The [paper](https://doi.org/10.1144/SP539-2022-292), manuscript lines 125–167, 324–333 and 871–873, distinguishes field measurements in mm, ground currents and offshore contour interpretation. Read the **station numerals** in c and d and divide by ten. Check the [original transcript](../../sources/soufriere-st-vincent-2021/cole-figure10.csv) against the [crosswalk](sequence/panels.csv). Use the same S1 exposure only where the survey link, early-unit pattern and [registration checks](MAPS.md) support it. The nearest-neighbour test alone cannot resolve label swaps.

* Include clear positive late labels at S1 2, 3, 5, 6, 9, 10, 12–15, 20, 21, 28, 30, 33, 35, 38 and 51. At 9 the four parts yield 5 cm in total. At 38 they give 15.5 cm. Neither check adds a fifth observation. At 10 the early pair agrees across sources and c and d are legible. The competing 120 mm total near 50 remains unused.
* Hold the shared 2 at 8/28, exchanges at 7/27 and 11/16, and the [component conflicts](sequence/README.md) at 17, 25–27, 29, 34, 39 and 50. At 36, 37, 40 and 41 the dots fail the positional separation test. Do not use tentatively read, obscured, zero or blank late numerals. Preserve the possible ties for follow-up. Exclude density-current deposits and uncertain crater-rim mixtures.

### Observations reported on 10 April

Item 5 of the [UWI Seismic Research Centre update reproduced by NEMO](https://gregg784.com/2021/04/10/la-soufriere-eruptionscientific-update/) at 18:00 AST, also [reported locally](https://www.stvincenttimes.com/uwi-ash-thickness-grain-size-increased-from-kingstown-northwards/), gives **less than 1 mm at Colonaire and 10–15 mm at Rabacca** over the preceding 24 hours. This preserves an upper limit of 0.1 cm and a range of 1.0–1.5 cm. The nominal window ends at 22:00 UTC on 10 April, crossing the [late U1, U2 and early U3 chronology](CHRONOLOGY.md). The report does not specify exact collections, contacts or lag to deposition. Keep both outside the named phase fit.

* [Colonaire](https://www.caribank.org/sites/default/files/publication-resources/LBA_Colonaire_Mar2.pdf#page=15) is also spelled Colonarie. Its whole-minute coordinates plot in water. The [police station](https://mapcarta.com/W386060379) gives a land proxy at 12.56 km from the PEST vent versus about 12.5 km reported. S1-24 and 26 are each about 1.43 km away.
* Use [Rabacca Bridge](https://mapcarta.com/N5484659221) as a locality proxy at 7.85 km versus about 7.4 km reported. S1-9 lies 120 m away. The update may overlap nearby field visits, including [Horwell SV_01](survey-overlap.csv). Neither proxy identifies the actual collecting surface. Both fall on non-water cells in the [2020 and 2021 checks](COAST.md).

The 23 December 2026 search covered the 2021 SVG sequence, all seven units, Barbados, Saint Lucia, lake and marine cores, coral exposure, field logs, cendres, retombées and ceniza. The [Barbados traps](BARBADOS.md) supply loading, and regional ash descriptions give no new site-specific depth. Keep the offshore gap open. Station sheets and individual late-unit thicknesses would help resolve the remaining ties.

Replay with `python -m benchmarks.st_vincent_sequence`. For the [development joint model](../../../docs/methods/joint-phases.md), use `tephra-isopachs joint soufriere-st-vincent-2021 --phases U1 U2 U3 U4_7 --output results/svg-phases` in a fresh folder. This selects 158 measurements and holds XA and the two 24-hour records apart. The late samples are concentrated in accessible areas. Their support does not establish offshore reach.

## Separate early-unit studies

[U1 · basal lapilli-rich fallout](u1/README.md) · [U2 · overlying ash-rich fallout](u2/README.md) · [Prefit record](PROTOCOL.md) · [Search record](SEARCH.md) · [Holdout geography](geographic/README.md) · [Matched southwest comparisons](geographic/southwest/README.md) · [Sources and replay](../../sources/soufriere-st-vincent-2021/README.md)

The two surveys reconstruct **different early fallout units of one explosive sequence**. They share sites, campaigns and source decisions. Their agreement cannot count as independent replication across eruptions. Their volumes omit the later fallout units, flows and material retained in the crater. Each measurement is preserved bulk thickness in centimetres, conditional on the field attribution. Fresh, uncompacted depth is unobserved.

| Observation | U1 | U2 |
|---|---:|---:|
| Candidate records including ancillary probes | [84](u1/localities.csv) | [83](u2/localities.csv) |
| Positive field depths printed in Table S1 | 64 | 76 |
| Printed zero in the depth column | 15 | 1 |
| Loading only, depth printed as a dash | 0 | 2 |
| Possible repeats linked to retained rows | 4 | 4 |
| Positive with disputed position, S1-73 | 1 | 1 |
| Accepted measurements at distinct positions | [59](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/soufriere-st-vincent-2021-u1-table-s1-observations.csv) | [71](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/soufriere-st-vincent-2021-u2-table-s1-observations.csv) |
| Additional archive records, no likelihood term | [21](u1/archive-sites.json) | [8](u2/archive-sites.json) |
| Source alternatives fixed before fitting | [14](u1/scenarios.json) | [18](u2/scenarios.json) |

## What the table counts mean

The [early-unit prediction study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/st-vincent/README.md) matches 58 accepted pairs by S1 ID. It uses different masks on the same sections to test forecasts of U1 + U2 across gaps. The [source checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/st-vincent/CHECKS.md) trace the distinction between that subtotal and a whole section, including the influence of the disputed U1 reading at 28. This study leaves the separate unit fits unchanged.

[Constantinescu et al.](https://doi.org/10.1144/SP539-2023-38) §4 reports 64 and 78 measurements. The [supplement](https://doi.org/10.6084/m9.figshare.23507363.v1) Table S1 caption says 64 and 79 and Figure S2 says 14 sites identified only U2. We use the [literal cells](../../sources/soufriere-st-vincent-2021/constantinescu-s1.csv). Among the 77 St Vincent coordinates, 63 have positive depths for both units, one for U1 only (69), and 13 for U2 only. Two more rows in Barbados supply positive **loadings** for U2, without measured depths. Thus 78 is the number of positive U2 mass records, 79 is the table length, and neither is the number of U2 thickness measurements. The 14-site statement is not reproduced by the positive cells. No reassignment was made to force agreement.

The 79 integer UTM coordinate pairs are distinct. At local sites each loading equals 15 times the corresponding depth in cm under the declared 1,500 kg/m³ conversion. The [inversion inputs](../../sources/soufriere-st-vincent-2021/inversion-check.json) independently preserve the numerical workflow but reuse this survey. They contain a factor-of-ten conflict in two U2 CSVs, a 24-site synthetic zero set and the same numerical origin across seven files. See the [file-by-file interpretation](../../sources/soufriere-st-vincent-2021/README.md#inversion-archive).

## Decisions that change the fit

1. **Correct one U1 depth conditionally.** Table S1 gives 4 cm at row 28. The separate station numeral in [Cole et al.](https://doi.org/10.1144/SP539-2022-292) Fig. 10a is 4 mm. The Fig. 10e total there is 20 mm, smaller than the uncorrected U1 alone. Use 0.4 cm. Preserve the supplied number, its dependent load and the opposing evidence from Fig. S2. [Reading and assignment checks](MAPS.md#why-change-28)
2. **Hold one position in both surveys.** The printed 73 is unsupported on two locator maps but repeated in Fig. S2. Two northern alternatives are viable, with no unique correction. [Map check and keying tests](MAPS.md#why-hold-73)
3. **Link four possible grain-sample repeats.** Starred 43, 44, 46 and 47 are 8–46 m from 36, 37, 40 and 41 respectively. U2 is identical within each pair. U1 differs only in 37/44, with 0.05 versus 0.1 cm. Cole Fig. 2 has no separately resolved station for any second member. Keep the unstarred thickness record once and retain the alternate values. Other [near pairs](near-pairs.csv) can have materially different bed sequences. In particular 53/54 and 61/63 are 22 and 15 m apart respectively, with different U1 depths and no grain-sample flag. Retain both. Shared local errors remain possible.
4. **Leave printed zeros unresolved.** Identification, local detection threshold and bed preservation are not established. None of these zeros defines a positive censoring limit. None of the additional map, archive or airport reports establishes a second independent early-unit measurement. The raw `reading` in the localities ledger is prose. Release archive files use categorical `reading` codes with the same prose in `inspection`. The prefit archive correction changes no accepted input or alternative.

The complete [station lookup and reading sheets](figures/README.md) cover locator marks, section drawings, all five depth panels and both colour plots. Observational uncertainty cannot be inferred from the number of decimal places in a loading conversion, point registration residuals or variation among readings of the same drawing. We assign no site-specific log standard deviation on that basis.

## Where inference is weakest

Both principal fields lack a measured bearing in the 115° sector crossing northwest between about 264° and 19° clockwise from north. U1 ends at 11.4 km, U2 at 14.9 km. No principal depth is measured over the sea. Sparse coverage, differences in burial history, dense proximal clusters and long extrapolations may all affect a volume. Holding out locations can reveal local failure within the island. It cannot measure predictive skill in the unseen sector or over the intervening sea.

- [Whole sections and map totals](sequence/README.md) tests station identities and whether the surviving units account for the measured sequence.
- [Specimens, locations and density](specimens/README.md) traces independent and shared samples on Barbados and La Palma and checks the basis of published oxide conversions.
- [Timing and preservation](CHRONOLOGY.md) links eruption units, uncertain time assignments, sample surfaces, rainfall, lahars and wet-season exposure.
- [Seismic and satellite timing](timing/README.md) compares the 40 seismic pulses with 35 plume windows, dry collection times and disputed unit boundaries.
- [Radiosonde winds](soundings/README.md) checks regional vertical shear in 61 profiles from three islands and the time available for transport to sample sites.
- [Origin check](ORIGIN.md) compares the numerical source to terrain-matched radar annotations, the effusive dome and later Sentinel-2 views.
- [Shoreline check](COAST.md) documents two doubtful western positions, differences among grids, coastal change and river-mouth imagery.
- [Barbados and regional evidence](BARBADOS.md) distinguishes actual mass per area, aliquots, local rainfall, phase uncertainty and hypothetical conversions.
- [Map audit](MAPS.md) includes the units, conflicting assignments, calibration checks and the explicit evidence for shifting no accepted station.

## Reproduce the station editions

From the repository root, after installing the project dependencies, run the following offline checks. The [source instructions](../../sources/soufriere-st-vincent-2021/README.md) also recover the external originals and verify all archived table extracts. The [optical replay](ORIGIN.md#reproduction) uses a separate public range cache.

```sh
python -m benchmarks.st_vincent_panels
python -m benchmarks.st_vincent_evidence
python -m benchmarks.st_vincent_identity
python -m benchmarks.st_vincent_airfall
python -m benchmarks.st_vincent_cards
python -m benchmarks.st_vincent_summit
python -m benchmarks.st_vincent_timing
python -m benchmarks.st_vincent_soundings
python -m benchmarks.st_vincent_scenarios --export results/st-vincent-scenarios
python -m pytest -q tests/test_st_vincent_*.py
```

Each accepted CSV is also the effective fitting edition, with all observations recorded as measurements. The [U1 receipt](u1/provenance.json) and [U2 receipt](u2/provenance.json) bind those bytes to the source directory and its [upstream register](../../sources/soufriere-st-vincent-2021/upstream.csv). Later visual, terrain and position checks do not silently change the frozen inputs. The [prefit record](PROTOCOL.md) describes the one-change-at-a-time alternatives.
