# Re-examining the evidence for Fuji's Hōei opening fallout

The 1707 eruption produced a sequence of deposits. **Ho-Ia**, later called **A**, is the opening white pumice fall. Reconstructing that phase requires separating observations of the same exposure, checking units of measurement and testing whether the lowest preserved layer actually represents the first fallout. These comparisons use the [earlier 4 cm edition](../fuji-1707/README.md). The [current reconstruction](../fuji-1707/speedway/README.md) adopts the tabulated 3.5 cm at Speedway and retains the original vent and site membership.

[New source readings](../../sources/fuji-hoei-revision/README.md) · [Existing station matrix](../fuji-1707/layer-table.csv) · [Original source files](../../sources/fuji-1707/README.md)

## Evidence to check before a refit

* [Miyaji and Magill survey correspondence](magill-review/README.md). Measured plot axes help resolve the centimetre convention despite inconsistent KML labels. The [whole-sequence check](whole-check/README.md) finds close numerical matches for TKGH01 and ASAH02 in two older sections. The group boundaries conflict. Preserve the possible links without assigning missing phases.
* [Miyaji 1984 survey](miyaji-review/README.md). The marks include 75 local and eight regional readings assigned to Ho-Ia, 44 surviving whole deposits, qualitative occurrences and particle observations. These are counts of marks before checking repetition or stratigraphy.
* [Dainichido and Speedway](nihon-review/README.md). Direct section data give 17 and 3.5 cm of A. The latter corrects a rounded 4 cm. Several later phase allocations conflict between the reference table and loading plots.
* [GSJ logs](gsj-review/README.md). Nine candidate depths and seven alternatives need checks against illustrated sections, mixed horizons and positions. A maximum clast length or the thickness of an entire composite bed cannot substitute for A.
* [Station registration](station-registration/README.md) and [regional checks](regional-registration/README.md). Position, thickness, facies and survey lineage must be considered jointly. Numerical agreement used to fit a transformation cannot then independently prove site identity.
* [Makuiwa forest](makuiwa/README.md) and [Baba et al. 2022](baba-2022/README.md). The 60 and 7 cm measurements reflect within-site variability. The evidence for correlating the MK-2, 4 and 5 lower pumice with Ho-Ib changes the question of which layer those measurements represent. Keep the original attribution testable. An inferred opening vent and later shifts between craters also challenge a single source for the full sequence.
* [Independent opening position](opening-relief/README.md). Two relief matches agree within about 5 m on the star's location. The nearest of the three mapped crater centres is about 224 m away. Geological source choice remains a separate problem.
* [Midono 1986](midono-1986/README.md) and [Tsuya 1955](tsuya-1955/README.md). The reported 270 cm section and 33 numbered historical records help to check the wider sequence. None isolates the thickness of Ho-Ia. Retain alternative map and arithmetic interpretations with the measurements.
* [Grouped labels](grouped-labels/README.md) and [1984 profiles](miyaji-columns/README.md). A range of letters can span multiple files and overlap a measured phase. Two drawings probably share one section. Do not count sections twice or assign them to named stations by numerical agreement alone.
* [Hongō excavation](hongo-2002/README.md). The probable position shifts by 278 m. Distinguish about 2 mm of A from 2 cm of the whole deposit. [Southern trenches](southern-trenches/README.md) and [Yubune Castle](yubune-2019/README.md) preserve longer intervals without an isolated A depth.
* [Makuiwa assignments](makuiwa-assignment/README.md). The link of B067 to MK-2 in the earlier ledger is disputed. Both read 50 cm. A comparison with local registration ties withheld favours a different location, and the phase at B067 is uncertain.

## Source candidate and matched predictions

The [98-site candidate](opening-candidate/README.md) reconciles 378 source records. Of 83 map readings for the early bed only 23 enter as additional measurements. Use the [reading guide](miyaji-visual/README.md) to find all 470 candidate marks across ten panels, including rejected symbols and quantities other than thickness.

The [comparison protocol](opening-study/PROTOCOL.md) fixes attribution, location and vent alternatives, with 63 unchanged geographic test sites. Preserve the release and the candidate separately. All 98 sites lie in three adjoining compass sectors, and only five are beyond 50 km.

The [paired predictions](opening-study/README.md) favour the revised survey relative to the released 69. Moving only the assumed vent for those 69 gives a similar gain. The [regional check](opening-study/REGIONS.md) finds no consistent difference between 69 and 93 with the vent fixed at the opening. The [spatial profiles](opening-profiles/README.md) put 58% of the 93-site median-map integral inside the first station. Retain the historical release and the source alternatives. These station decisions supply no replacement volume estimate.

## Offline replay

Run from the repository root in the project environment. For the optional native checks and figures, consult each linked review. In ordinary verification mode all inputs come from the checkout.

```sh
python -m benchmarks.pacific_hoei_magill --verify
python -m benchmarks.pacific_hoei_miyaji --verify
python -m benchmarks.pacific_hoei_makuiwa --verify
python -m benchmarks.pacific_hoei_nihon --verify
python -m benchmarks.pacific_hoei_gsj --verify
python -m benchmarks.pacific_hoei_registration --verify
python -m benchmarks.pacific_hoei_regional --verify
python -m benchmarks.pacific_hoei_baba_map --verify
python -m benchmarks.pacific_hoei_baba --verify
python -m benchmarks.pacific_hoei_midono --verify
python -m benchmarks.pacific_hoei_midono_map --verify
python -m benchmarks.pacific_hoei_tsuya --verify
python -m benchmarks.pacific_hoei_tsuya_area --verify
python -m benchmarks.pacific_opening_relief --verify
python -m benchmarks.pacific_hoei_groups --verify
python -m benchmarks.pacific_hoei_columns --verify
python -m benchmarks.pacific_hoei_totals --verify
python -m benchmarks.pacific_hoei_contacts --verify
python -m benchmarks.pacific_hoei_hongo --verify
python -m benchmarks.pacific_hoei_southern --verify
python -m benchmarks.pacific_hoei_yubune --verify
python -m benchmarks.pacific_hoei_assignment --verify
python -m benchmarks.pacific_hoei_candidate --verify
python -m benchmarks.pacific_hoei_variants --verify
python -m benchmarks.pacific_hoei_folds --verify
python -m benchmarks.pacific_hoei_plates --verify
python -m pytest -q tests/test_pacific_hoei*.py tests/test_pacific_opening_relief.py
```

The tests check station joins, map controls, printed measurements, unit conversions, unresolved cases and deterministic regenerated tables. Agreement with the archived calculations can establish repeatability. It cannot make an uncertain contact or a geographically displaced symbol an independent measurement.
