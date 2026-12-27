# Tajogaite 2021 · field evidence and reconstruction

## Local section coverage

**tajogaite-2021** · Of the previously undecided sections, 2 were judged complete and 1 partial. LP5 and LP68 give ranges for bulk outcrop deposits. Use them as estimates of local fallout. The roof sequence at DSLP-6 has a conflicting sum. Allow for an incomplete record even though it spans multiple mapped units.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

[Expanded survey, phase assignments and holdout results](PHASES.md) · The original survey below remains available for comparison.

[Reported observations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/tajogaite-2021-field-surveys-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/tajogaite-2021-field-surveys-fitting.csv) · [Decision ledger](localities.csv) · [Provenance](provenance.json) · [Sources, rights and replay](../../sources/tajogaite-2021/README.md)

**282 distinct locations** document the September–December 2021 eruption on La Palma. The target is bulk thickness of accumulated ash and lapilli fallout from this eruption, in centimetres. There are 262 preserved totals and 20 early sums interpreted as conditional minima. This compilation is strongest for comparisons on the island. The extraordinary density of measurements close to the source coexists with the absence of positive thickness readings beyond 21 km. The series of inspections extends to 25.31 km, including field zeros. Most of the current whole-Earth model integral lies beyond that radius. Treat it as a diagnostic extrapolation. The [matched-area and sensitivity analysis](SENSITIVITY.md) separates the island, the distal prediction and published estimates.

### A later exposure and a test of nearby predictions

A [100 cm section at Las Manchas](las-manchas/README.md) supplies a separate post-eruption record. Its proximity to an earlier lower limit and its exposure history complicate interpretation. A [four-way comparison](las-manchas/RESULTS.md) found that including the section changed the regional median there from 21.76 to 21.92 cm. The forecast for another preserved bed was much higher because the fitted local residual is spatially correlated.

[Withholding all six measured beds and four early reports](las-manchas/cluster/RESULTS.md) within 500 m of the section preserved part of this predictive advantage. Every median still fell below the measurement. These related exposures give no independent estimate of the share of that local signal that belongs in a regional fallout volume. The 282-site release above stays fixed for this comparison.

## Primary compilation

| Evidence | Reviewed | Totals | Lower limits | Primary location and reading audit |
|---|---:|---:|---:|---|
| Shatto et al. | 481 | 253 | 0 | [All original field and raster values](shatto-points.csv) · [Raster reconstruction](RASTER.md) |
| Bonadonna et al. | 64 | 9 | 0 | [58 printed locations and nine readings](FIGURES.md) · [154 later specimens](grain-size-records.csv) |
| Romero et al. | 21 | 0 | 20 | [Component table](romero-components.csv) · [Locations and time limits](ROMERO.md) |
| Trays, lapilli samples, lava specimens and other candidates | 18 | 0 | 0 | [Search and exclusion decisions](SEARCH.md) |
| **Total** | **584** | **262** | **20** | [579 anchored positions](placement.csv) · [Sector counts](coverage.csv) |

The [archived sites](archive-sites.json) retain 218 geolocated probes outside the likelihood, comprising 151 reported field zeros, 29 unresolved and 38 occurrence-only locations. Unanchored observations, unresolved duplicate rows and non-field height estimates remain visible in the ledger. The 18 [forest plots](FOREST.md), the [three later section curves](CORAZONCILLO.md), the [19 ash samples](ruggieri-samples.csv) and all [early-map components](romero-symbols.csv) are separate cross-checks. At LP5, LP68 and LP75 the later Biass curves update the numerical evidence beyond the original Bonadonna screen. They do not inflate the 584-row inventory. All quoted uncertainties below concern the survey or the stated check. They do not include every source of uncertainty in deposition.

## Eruption and spatial reference

The [PEVOLCA scientific committee's 25 December 2021 bulletin](https://www3.gobiernodecanarias.org/noticias/wp-content/uploads/2021/12/251221-INFORME-Comit%C3%A9-Cient%C3%ADfico-PDF.pdf), pp. 1–2, places onset at 19 September 14:11 UTC and end at 13 December 22:21 UTC. On 25 December the authorities declared the eruption finished. See also [Global Volcanism Program, La Palma 383010](https://doi.org/10.5479/si.GVP.BGVN202202-383010). The eruption is variously indexed as Tajogaite, Cumbre Vieja and La Palma.

PEVOLCA reports six craters and a 557 m main alignment trending N130°E. [Bonadonna et al. (2022)](https://doi.org/10.1029/2022JB025302) describe a roughly 0.5 km evolving NW–SE fissure, with southeastern vents important for tephra plumes. [Civico et al. (2026)](https://doi.org/10.1007/s00445-026-02012-5) describe 650 m. The 11 Copernicus vent point features and the six craters count different mapped objects. A common model origin represents the survey distance reference. It cannot resolve a migrating source through all eruptive phases. PEVOLCA also documents large ballistic clasts as far as 1.5 km. At 37 totals and five partials within 1.5 km, occasional incorporation of that material and near-cone accumulation remain concerns. No measured clast fraction allows a blanket subtraction.

**Adopted origin** −17.8647°, 28.6126° in WGS84 longitude, latitude. This derives from the [later specimen workbook](https://doi.org/10.3389/feart.2023.1166073.s001) without using thickness. The [calculation](../../../benchmarks/tajogaite_outcrops.py) uses a single radius per coordinate and site identifier, selecting the greatest reported precision when distances agree within 0.005 km. Fit the differences between WGS84 geodesic ranges and the 33 reported radii with a soft L1 loss at 5 m scale, approximately half the 0.01 km reporting increment. [Solution and stability checks](diagnostics.json) give −17.8647441°, 28.6126228° and a 3.24 m median absolute residual. The very small residual describes a shared computational reference. It should not be read as geological precision.

- [LP1 and LP2](survey-distances.csv) have residuals of −133.8 and +2,105.0 m. The LP2 radius repeats the printed LP26 radius. The cause is unresolved. Omitting both or changing the loss scale to 1 or 20 m keeps all solutions within 10 m of the adopted coordinate.
- Copernicus MONIT63 [vent features](../../sources/tajogaite-2021/emsr546-vents.csv) 0, 1 and 2 are about 61, 78 and 75 m away in the SE part of the alignment. This independent map supports the vent neighbourhood. The rounded point was left unsnapped. Ecological plots can use a different distance reference, as [their own radii suggest](FOREST.md).
- A [separate 19-sample study](SEARCH.md#testing-an-alternative-vent-and-the-distal-record) explicitly uses the first opening vent, 469 m NW and 22.7 m from Copernicus feature 3. Its own distances agree closely with that origin. A first opening, later explosive vents and a computational centre need not coincide.

## Shatto field series

[Dataset](https://doi.org/10.5281/zenodo.8338991) · [Methods §§3–4](https://doi.org/10.1016/j.dib.2023.109949) · [Weiser dissertation, manuscript 3 §2.2, p. 92](https://doi.org/10.15495/epub_ubt_00007189)

The data paper describes a spade and tape survey of flat, undisturbed ground to bedrock or the older oxidised surface. Weathering, colour and litter distinguish 1949 tephra. The abstract refers to five months from initial eruption, while §4.2 describes sampling several months after eruption end. The dissertation specifies **30 March–20 April 2022** for the corresponding 415 field measurements with the same count, protocol, older horizon, depth limit and 66-site augmentation. Use that as the best campaign window. Exact dates and contacts by record are unavailable. Wind, water, cleaning, compaction and vegetation can alter the preserved deposit even when an excavated section looks undisturbed.

The [reader](../../../benchmarks/tajogaite_airfall.py) joins the little-endian PointZ records, index and DBF by physical order, checking the one-based `fid` at each step. S identifiers use that field. The coordinate system is EPSG:32628. Read the text `ash_field` in centimetres. Preserve all text, including the question mark. Ignore `ash_idw` for bed depth. The PointZ vertical coordinate has no reliable elevation or thickness convention. See the [recording and terrain review](POSITION.md).

### Separating observations from height differences

The sources give **415 ground and 66 drone-derived** points without a row-level method flag. The adopted division is an inference.

- S001–415 extend to 25.31 km. There are 379 integer readings, 34 one-decimal readings, one two-decimal reading and one questioned integer. The 253 included depths span 0.1–140 cm. The closest is S263 at 338.7 m with 136 cm.
- S416–481 comprise exactly 66 non-integers within 92–1,236 m, 63 with three decimal places, two with two and one with one. Their 71.245–691.219 cm range, distribution and abrupt precision change support a separate source. Keep all 66 outside the field fit.
- Shatto et al. selected differences between a drone surface and the 2015 2 m terrain model, in forest gaps and away from the cone. They discuss an alternative Copernicus EMSN119 change product. [Civico et al. (2022)](https://doi.org/10.1038/s41597-022-01551-8) date the [drone surface](https://doi.org/10.5069/G96971S8) to 24–28 January 2022. Height differences can include deformation, structures, canopy and changes to the land surface. Both data paper and thesis describe a roughly 3 m selection threshold, yet 40/66 inferred samples are below 300 cm and 12 below 150 cm. This conflict remains unresolved.

### Duplicate, doubtful and zero readings

| Records | Source evidence and decision |
|---|---|
| S145/166, S146/167, S398/403, S399/405, S402/404 | Exact-coordinate equal pairs at 0, 0.5, 23, 22 and 86 cm respectively. Keep the first once. |
| S183/186, S197/211 | Coincident 0 and 2 cm, 8.5 and 0 cm. No correction flag or visit chronology. Keep one unresolved location from each pair. No likelihood term. |
| S248, S321 | `45?` and 45 cm, 3.975 m apart. S248 has a null interpolation field. Preserve it once as a rejected candidate and use the unqualified S321 reading. The [published raster treats the former like zero](RASTER.md). |
| S254 | 163 cm exceeds the stated maximum digging depth of 150 cm. Nearby S252 and S253 give 120 and 130 cm, and LP27 gives 190 cm. A deeper exposed section is physically possible. No documentation resolves the contacts. Hold as unclear and test 163 cm in a separate fit. |
| 154 raw zeros | After one exact repeat and the two conflicting positions, 151 remain. S289 and S327 are 6.55 geodesic m apart and both retained for inspection. The survey provides no spatially constant detection limit or cap on initial fallout. Do not substitute 0.1 cm or a map threshold. |

The field team sought thick sites near the digging limit to aid interpolation. These positives form a selected sample. Keeping zero reports visible without fitting them protects against an arbitrary threshold and leaves the positive-only field weakly constrained in the north.

## Bonadonna sections

[Original reading index](FIGURES.md) · [Map registration](outcrop-registration.csv) · [Printed totals and pixels](../../sources/tajogaite-2021/bonadonna-totals.csv) · [Specimen crosswalk](grain-size-records.csv)

Bonadonna et al. (2022), §§3–4, report October–November 2021, February and May 2022 campaigns, with some trenches revisited or newly excavated. They note partial uppermost reworking. The text describes 45 investigated outcrops. Fig. 1 has 58 readable named positions after reconciling the main panel and inset. The exact 45-site subset and the site-specific visit dates remain unresolved. [Table S1 has not been recovered](SEARCH.md). Do not manufacture values for the rest from modelled contours.

The 2023 workbook's `GSD data` sheet supplies 154 specimen rows for 33 sites. The other 13 worksheets repeat site and unit records. Check their coordinates before grouping, retaining layer identifiers even where several units, partials and the total are reported for a single exposure. Twenty-seven names match the earlier map. LP2, LP9, LP10, LP16, LP19 and LP20 are further labels in the workbook. LP2/38, LP16/40 and LP10/49 lie within symbol precision despite different identifiers. The older unmeasured labels add no separate probe in those cases.

Fig. 4a, p. 10, gives nine named section totals. Follow paired labels and symbols. Neighbouring thickness contours carry no site readings. Read the decimal point at LP45 carefully. One optical text extraction lost it. The printed value is 4.5 cm. The nine values and corresponding plotted positions were checked independently a second time.

| Position source | Named total thicknesses in cm |
|---|---|
| Later coordinates, checked against Fig. 1 | LP24 6, LP26 54, LP27 190, LP34 64, LP35 182, LP45 4.5 |
| Fig. 1 main frame, checked against Fig. 4a | LP31 12, LP42 0.6, LP55 2 |

Pixel indices are native JPEG centres from the upper left. The main north-up UTM 28N conversion uses three easting and four northing ticks. Independent checks at 14 named workbook positions give errors of about 1–7 m. The scale is 8.907 m/px. LP31 at (891.5, 507) converts to 221997.3 E, 3169432.5 N and −17.8433230°, 28.6221696°. The fitted point is rounded to five decimal places. The physical mark is much larger than a rounding unit.

Inset 1c uses 12 matching positions, excluding LP35, with leave-one-out errors ≤3.2 m. Its scale is about 3.06 m/px. The northeast dot of the LP35/64 pair, (570.5, 1894), projects to 218684.9 E, 3167962.4 N. This agrees with the withheld LP35 workbook position within 1.1 m. The alternative lies 66.9 m away. A separate registration of Fig. 4a on LP24, LP26, LP27, LP34 and LP45 puts LP35 within 11.3 m. That same check gives discrepancies of 12.0, 34.4 and 18.6 m for LP31, LP42 and LP55. These checks constrain identification. Dot sizes and correlated choices between maps still limit precision.

[Da Mommio et al. (2025)](https://doi.org/10.1007/s00445-025-01829-w), Fig. 1c, confirm the 182 cm LP35 section. It lies only 10.6 m from the final mapped flow. The [147 cm San Nicolás comparison](ROMERO.md) and separate LP35 omission are especially important there. LP45, 4.5 cm, lies 31.0 m from S343, 6 cm. Distinct coordinates, reading, protocol and publication support keeping both. Local correlation and possible shared ground remain plausible.

## Coverage and use

The [sector counts](coverage.csv) show all eight near sectors represented. The eruption was multimodal. Bonadonna et al. identify NE and SW axes and more southerly phases. The island and its roads constrain which locations could be observed. The model's distal support, near-source smoothing and possible local mixtures need independent checks. [Results](SENSITIVITY.md) include omission of all 20 early sums, all nine Bonadonna totals, the three tick-only locations, LP35 alone, the alternative section reading, the disputed S254 value and the four [built-position overlaps](POSITION.md). The public fitting input applies the project convention of treating lower limits as points at their reported minima. Preserve the reported CSV for analyses that can propagate censored information.

For an offline check from the repository root, run the [source workflow](../../sources/tajogaite-2021/README.md). To materialise the contrast inputs and verify the principal ledger run the following.

~~~sh
python -m benchmarks.tajogaite_airfall --sensitivities results/tajogaite-sources/inputs
python -m benchmarks.tajogaite_airfall --verify --sensitivities results/tajogaite-sources/inputs
python -m pytest -q tests/test_tajogaite_airfall.py
~~~

The first command regenerates the fixed principal exports as well as the scenario inputs. Check changes before publishing. The [design and hashes](sensitivity-design.json) specify each contrast.
