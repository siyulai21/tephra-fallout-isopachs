# Re-examining the evidence for Fuji's Hōei opening fallout

The 1707 eruption produced a sequence of deposits. **Ho-Ia**, later called **A**, is the opening white pumice fall. Reconstructing that phase requires separating observations of the same exposure, checking units of measurement and testing whether the lowest preserved layer actually represents the first fallout. The [earlier signed case](../fuji-1707/README.md) remains available unchanged while these questions are reviewed.

[New source readings](../../sources/fuji-hoei-revision/README.md) · [Existing station matrix](../fuji-1707/layer-table.csv) · [Original source files](../../sources/fuji-1707/README.md)

## Evidence to check before a refit

* [Miyaji and Magill survey correspondence](magill-review/README.md). Measured plot axes resolve the centimetre convention despite inconsistent KML labels. Whole-sequence values require a separate check. The original matrix mixes individual phases, aggregates, incomplete totals and occurrence symbols.
* [Miyaji 1984 survey](miyaji-review/README.md). The marks include 75 local and eight regional readings assigned to Ho-Ia, 44 surviving whole deposits, qualitative occurrences and particle observations. These are counts of marks before checking repetition or stratigraphy.
* [Dainichido and Speedway](nihon-review/README.md). Direct section data give 17 and 3.5 cm of A. The latter corrects a rounded 4 cm. Several later phase allocations conflict between the reference table and loading plots.
* [GSJ logs](gsj-review/README.md). Nine candidate depths and seven alternatives need checks against illustrated sections, mixed horizons and positions. A maximum clast length or the thickness of an entire composite bed cannot substitute for A.
* [Station registration](station-registration/README.md) and [regional checks](regional-registration/README.md). Position, thickness, facies and survey lineage must be considered jointly. Numerical agreement used to fit a transformation cannot then independently prove site identity.
* [Makuiwa forest](makuiwa/README.md) and [Baba et al. 2022](baba-2022/README.md). The 60 and 7 cm measurements reflect within-site variability. The evidence for correlating the MK-2, 4 and 5 lower pumice with Ho-Ib changes the question of which layer those measurements represent. Keep the original attribution testable. An inferred opening vent and later shifts between craters also challenge a single source for the full sequence.
* [Independent opening position](opening-relief/README.md). Two relief matches agree within about 5 m on the star's location. The nearest of the three mapped crater centres is about 224 m away. Geological source choice remains a separate problem.
* [Midono 1986](midono-1986/README.md) and [Tsuya 1955](tsuya-1955/README.md). The reported 270 cm section and 33 numbered historical records help to check the wider sequence. None isolates the thickness of Ho-Ia. Retain alternative map and arithmetic interpretations with the measurements.
* [Grouped labels](grouped-labels/PROTOCOL.md). Test the correspondence of the two lettering systems before adding amounts across layers. The prior asymmetric search is disclosed in the plan.

This stage preserves the evidence and the competing interpretations. It makes no replacement volume estimate. The identity decisions for named and unnamed exposures, exclusions, choices under uncertainty and distinct sensitivity datasets must be documented before a new fit is evaluated.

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
python -m pytest -q tests/test_pacific_hoei*.py tests/test_pacific_opening_relief.py
```

The tests check station joins, map controls, printed measurements, unit conversions, unresolved cases and deterministic regenerated tables. Agreement with the archived calculations can establish repeatability. It cannot make an uncertain contact or a geographically displaced symbol an independent measurement.
