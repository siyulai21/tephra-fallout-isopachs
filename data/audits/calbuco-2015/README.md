# Calbuco, 22–23 April 2015

**First edition, retained for replay.** See the [revised primary survey](primary/README.md) for the current 205 sites. This earlier edition also combines the first two explosive pulses. The [accepted table](../../inputs/calbuco-2015-two-pulses-observations.csv) has 205 distinct locations, with 145 thickness measurements or estimates and 60 ranges. The target is bulk primary airfall. Density-current deposits, lahars, later remobilization and the smaller 30 April event fall outside that definition. Some sites sampled weeks or years later cannot isolate every contribution from later minor ash. Compaction, loss of fines and sediment focusing can also change the observed thickness. This edition applies no uniform correction for these processes.

[Source tables and register](../../sources/calbuco-2015/README.md) · [Locality ledger](localities.csv) · [Close pairs](near-pairs.csv) · [Coverage](coverage.csv) · [Lakes and terrestrial sections](WATER.md) · [Archive sites](archive-sites.json) · [Provenance](provenance.json) · [Search and remaining gaps](SEARCH_AND_GAPS.md)

**Why the first edition changed.** The [recovered Table S3](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md) gives eight fitted depths as inequalities and three fitted ranges with an additional > qualifier. CAL052 has a single number in that table. The input and summaries below retain the original feed interpretation so that the [earlier 14 scenarios](SENSITIVITY.md) and the [original fit](https://github.com/siyulai21/tephra-fallout-isopachs/tree/386a8fb7f7222a65d96ef79d29ab0f33e3f326d0/eruptions/calbuco-2015/results/wrapped-angular-covariance) remain reproducible. The [completed refits](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/README.md) isolate sign effects. The 207-site comparison still includes CAL020 and CAL087, described as non-primary in the companion workbook, and leaves the tenfold CAL093 conflict open. Use it for sensitivity only. [BGS accession 114389](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md). Contains data supplied by UKRI. See the [cross-workbook decisions](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/ledger/README.md), [regional fit controls](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/CONTROLS.md) and the [separate evaluation of the 204-station split](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/compiler/README.md).

## Coverage and accounting

Use WGS84 and the vent at 72.618° W, 41.330° S, consistent with `calbuco.inp` in the source ZIP and [Global Volcanism Program 358020](https://volcano.si.edu/volcano.cfm?vn=358020). The closest accepted station is R-C4, 58 cm at 6.13 km. The farthest is R-C11, 0.03 cm at 509.10 km. In 45° sectors centered on the compass points, 27 locations lie north, 160 northeast and 18 east. The **239° unsampled arc** runs clockwise from V-Chile_n.a.9 at 102.94° to V-627 at 341.91°. Ash was reported southwest at R-C18, but the report supplies no secure amount. Interpret contours and integrated volume in light of the missing bearings and sparse distal observations.

| Ledger IDs and source | Reviewed | Point | Range | Archive probe | Other or linked |
|---|---:|---:|---:|---:|---:|
| V- • Van Eaton feed | 163 | 97 | 59 | 6 | 1 |
| R-C • Reckziegel feed | 45 | 35 | 0 | 9 | 1 |
| RT2- • Reckziegel Table 2 | 24 | 1 | 0 | 1 | 22 |
| R-T • Reckziegel Table 1 | 13 | 0 | 0 | 10 | 3 |
| M- • McNamara | 14 | 9 | 0 | 2 | 3 |
| S- • Salgado | 6 | 2 | 1 | 2 | 1 |
| RO- • Romero | 66 | 1 | 0 | 0 | 65 |
| H- • Hayes | 4 | 0 | 0 | 0 | 4 |
| **Total** | **335** | **145** | **60** | **30** | **100** |

These counts distinguish source records from sites. In the ledger, `kind` identifies a quantitative entry, `reading` an unquantified map probe, and `linked_record` a relationship that needs to be kept when rebuilding. Several source rows can lead to one `accepted_id`. The probes supply no likelihood terms. No site-specific measurement error was established. A reported range enters with both endpoints in cm. A recorded point may be approximate.

The earlier nested-reach benchmark at revision `7708ecae30f743a011a2cf5d2050f4c16df753eb`, `comparisons/nested-reach/field-surveys/calbuco-2015/row-decisions.csv`, kept 159 training and 43 validation readings from the two feeds after five zeros and one duplicate. This edition pools the accepted field evidence. It sets aside eight more possible trace codes from the feeds, two ambiguous readings and one possible repeat. It adds 14 readings from other primary tables or descriptions. The old split remains a historical experiment. Once both surveys have informed development they cannot serve as an untouched external test.

## Two source feeds and a printed station list

[Mingari et al.](https://doi.org/10.5194/gmd-16-3459-2023) §3 reports 160 and 44 measurements. Figure 2 and Table 1 give 163 and 45 locations. The [data release](https://doi.org/10.5281/zenodo.7259531) contains 163 and 45 rows, including five zeros. Each of the 208 pairs of coordinates, survey labels and arithmetic midpoints agrees with the derived `deposit.csv`. The numerical discrepancy in the text alone cannot identify exclusions. We read the two input files by column name because their endpoint columns change order.

* `POST_DATA/clustering.py` lines 48–50 name Cz.18 and CAL002 as ambiguous. The test on the assimilation key follows the loop over both feeds. Both 1 cm numbers survive in the derived table. Table S3 rows 20 and 27 report **less than 1 cm**. They remain probes in the 205-site edition. The historical sensitivity using 1 cm points was a stress test.
* The five zeros give no local inspection protocol or visible-bed threshold. The assumed error floor and random treatment of zeros in Mingari's assimilation procedure, including Eq. 23, give no field basis for a 1 mm ceiling.
* [Reckziegel et al.](https://doi.org/10.1016/j.jvolgeores.2016.04.033) Table 2 prints the longitude and latitude headings in reverse. Its c2 pair agrees exactly with Table 1 T13 after swapping the headings. All 22 rows c3–c24 then match unique archive stations to within 0.0001° per axis, at most 14.1 m geodesically, with identical **measured** amounts. The builder verifies the matches and lists them in the ledger. Keep each once, at the archive position. The modeled column plays no part.
* Two Table 2 rows have no match in the later 45-row feed. Lowercase c1 is a 0.2 cm measurement at 40.7631° S, 71.6401° W near Villa La Angostura. Uppercase C1 is a different 18 cm station. Lowercase c2 is a trace candidate, over 7.5 km from c12 / C26. Grain samples T1, T2 and T13 are at or adjacent to C2, C5 and c2 respectively. The other ten provide occurrences. The 35 samples in §4 and 37 entries across both tables need not count unique stations. Grain-size fractions and sample dates cannot establish a whole-fall thickness.
* R-C11 and R-C22 have the same location and reading. Only the first contributes. V-CAL026 has the same 0.3 cm as R-C41 / c23 only 8 m away. Retain C41 once and test CAL026 as a separate reading. The [150 m screen](near-pairs.csv) contains 13 pairs in which both members contribute, involving 23 records. For example V-Cz.7 and R-C30 differ at 13 m separation, with 2–3 cm and 1.3 cm respectively. V-CAL111, R-C5 and M-KAL-12 report 11, 16 and 15 cm within 79 m. Proximity alone cannot disentangle nearby observations, different survey dates or repeat readings. Preserve the differing records and test removal of the whole group.

## What a tenth of a millimetre means

Mingari's Figure 2 describes the September 2020 communication from Reckziegel as a separate survey and §3.1 calls the [Romero et al.](https://doi.org/10.1016/j.jvolgeores.2016.02.027) map a third independent dataset. Reckziegel §6.1 attributes the 24 comparison locations to Romero. The 22 repeated rows provide direct evidence of shared locations. The map and the archive therefore do not provide demonstrably independent confirmation of each other.

Romero §4.1, manuscript lines 254–256, explicitly assigns 0.1 mm to traces. The seven printed 0.01 cm records c2, c3, c7, c9, c10, c12 and c13 enter as occurrences. Two more in the same 45-row feed, R-C23 and R-C42, have no Table 2 match. They carry a separate `possible-trace` flag because the coding convention at these two stations is unconfirmed. Test all nine nominal values together. The Van Eaton feed supplies two nominal 0.01 cm points to this edition. Table S3 rows 21–22 give explicit upper limits of 0.01 cm at V-Cz.19 and V-Cz.n.a.1. Neither sets a threshold for the nine Reckziegel sites.

A nominal value provides no numerical threshold for a positive deposit. A thin, sometimes discontinuous film and estimated maxima of 0.1–1 mm near named cities (Romero lines 261–263) cannot be assigned to individual stations without a location crosswalk and a common measurement footprint. The mean density of 997.3 kg/m³ comes from four samples (lines 339–340). It cannot recover a thickness from grain-size fractions or establish local sampling resolution. No independent mass loading at these nine sites was identified.

## Additional field constraints

**McNamara et al.** [Table 1 and Figure 1](https://doi.org/10.1007/s00445-019-1270-4) give three located land sections and eight gravity cores taken in March 2017, plus the disputed pit EN02. Convert degrees and decimal minutes once, with negative signs for south and west. Use the direct total thickness column before subsampling. Subsample spans sometimes disagree, for example 6 versus 5 cm at KAL-06, 10 versus 8 at LPT05 and 6 versus 5 at TLS03.

* LQ02 and LQ03 are separate 13 cm beds 67 m apart, compared with an approximate 50 m in the description. TLS03 contributes its upper 5 cm bed only. No older bed is added.
* LPT01 and LPT05 each give 8 cm despite a possible position reversal in the narrative. LPT06 gives 7 cm. Contacts and grading after accounting for mud support primary deposition, with mud admixture and focusing still possible. Check both a ceiling interpretation for those three and omission of all six accepted cores. LPT07 and LPT08 at the river inlet preserve 12 and 10 cm in disturbed sequences with evidence of fluvial transport. Both addition and erosion are possible. The disturbed thicknesses supply no secure bound.
* EN02 has a 13 cm complete sequence, but its printed position is over 2 km from the paired cores versus about 200 m WNW in the text. The stated relationship with KAL-12 also conflicts. Keep the original pair in the profile pending correction. KAL-26 has 30 cm at a reported distance of about 5.5 km, with no bearing and an apparent discrepancy with Figure 1. EN01 lacks a separate amount. No coordinates were inferred from those symbols.

**Salgado et al.** [Tables 1 and 3C](https://doi.org/10.30909/vol.06.02.173200), §3.3 and Supplement 1 §§S.2.2 and S.3 identify three port-scale readings. Convert DMS south and west, then divide mm by ten. Puerto Canoa gives about 3 mm, Puerto San Martín 7–12 mm measured around the port, and Puerto Traful about 5 mm. The landing identifies the locality, with the exact observation surface and time uncertain. A pooled estimate near Villa La Angostura cannot be assigned separately to Muelle La Flecha and Puerto Modesta Victoria. An eastern lakeshore maximum of 15 mm also lacks a unique port assignment.

**Romero et al.** The 65 distinct Figure 1 labels and a possible alias KAL22 in the Figure 3 inset are accounted for. DF07 is the one defensible polar location. Sections 1, 4.1 and 5.1 give an origin of 41°20′ S, 72°37′ W, range 13 km and bearing 62°. A WGS84 direct calculation gives about 41.2783° S, 72.4797° W. The additional decimals in the table preserve the calculation only. The common modeling vent is slightly different. Varying the printed origin by half a minute on each axis, range by half a kilometre and bearing by half a degree moves the point by up to 1.66 km among the 16 corner combinations. This illustrates sensitivity to rounding, with no claim that these are formal error bounds. The crosswind text calls 19 cm the total and Figure 3 gives that total over A, B, B1, C and D. An earlier sentence assigns 19 cm to A alone. Use the whole sequence once and test omission.

**Hayes et al.** [Table 3 and community descriptions](https://doi.org/10.1186/s13617-019-0087-3) compare different places and dates. The community extrema cannot be added as site ranges. At Villa La Angostura the 2 cm outskirts estimates of 29 April contrast with a 0.2 cm town reading and the authors' inability to find more than 1 cm nearby. At San Martín de los Andes, 0.5 cm in town contrasts with 2–3 cm along Route 40. Junín de los Andes has reports of at least 3 cm of fresh fall. [Van Eaton et al.](https://doi.org/10.1002/2016GL068076) §2 places the secondary maximum about 150 km downwind, while V-Cz.9 lies 202 km from the model vent, consistent with Hayes's town distance. Its feed endpoints both equal 3. Table S3 row 11 supplies direct evidence of a lower limit above 3 cm at V-Cz.9. Use the station’s own qualifier independently of the town account.

## Reproduce

From the repository root with the project environment active, verify the source fingerprints, rebuild the audit in memory and check it against the published bytes.

```sh
python -m benchmarks.andes_calbuco --verify
python -m pytest -q tests/test_andes_calbuco.py
```

Omitting `--verify` rewrites the accepted CSV, ledger, archive, coverage, provenance and pair screen. The [audit builder](../../../benchmarks/andes_calbuco.py) and [field sensitivity definitions](../../../benchmarks/andes_calbuco_sensitivity.py) preserve the data choices separately from model fitting.
