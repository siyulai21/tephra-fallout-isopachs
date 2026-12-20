# La Soufrière, St Vincent, April 2021

**Principal edition.** [Preserved sequence and inclusion decisions](AIRFALL.md) · [All 73 observations](../../../eruptions/soufriere-st-vincent-2021/observations/README.md) · [Reconstruction and limits](../../../eruptions/soufriere-st-vincent-2021/README.md)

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
| Accepted measurements at distinct positions | [59](../../inputs/soufriere-st-vincent-2021-u1-table-s1-observations.csv) | [71](../../inputs/soufriere-st-vincent-2021-u2-table-s1-observations.csv) |
| Additional archive records, no likelihood term | [21](u1/archive-sites.json) | [8](u2/archive-sites.json) |
| Source alternatives fixed before fitting | [14](u1/scenarios.json) | [18](u2/scenarios.json) |

## What the table counts mean

The [early-unit prediction study](../../../comparisons/phase-fields/st-vincent/README.md) matches 58 accepted pairs by S1 ID. It uses different masks on the same sections to test forecasts of U1 + U2 across gaps. The [source checks](../../../comparisons/phase-fields/st-vincent/CHECKS.md) trace the distinction between that subtotal and a whole section, including the influence of the disputed U1 reading at 28. This study leaves the separate unit fits unchanged.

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
