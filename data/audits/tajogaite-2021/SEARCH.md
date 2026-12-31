# Sources beyond the three field series

[Return to the audit](README.md) · [Retrieval ledger with hashes](literature.csv) · [18 additional candidates in the original screen](localities.csv) · [Section cross-checks](CORAZONCILLO.md) · [Forest surveys](FOREST.md)

The initial 584-record survey includes the three field series plus seven collection trays, four lapilli and two lava localities, and five other candidates. Subsequent checks of the same sites and additional papers are kept separately to make clear which information was available when the 282-site principal input was selected. The 2021 event can be indexed as *La Palma*, *Cumbre Vieja* or *Tajogaite*. Searches covered English and Spanish literature on tephra stratigraphy, *espesor de cenizas*, roofs and erosion, laboratory samples, soil burial, effects on vegetation, shores and marine sediment. The [source table](literature.csv) gives the material inspected, identifier, retrieval URL and SHA-256. Archive API responses and WMS images can change. The search remains open.

## The most valuable missing table

[Bonadonna et al. (2022)](https://doi.org/10.1029/2022JB025302), Figs 1 and 4, §§3 and 4, point to **Table S1, Supporting Information S1** for detailed outcrops and unit depths. The supporting material was not retrievable in this review. Checks included the publisher, [Geneva](https://archive-ouverte.unige.ch/unige:165389), [CSIC](https://hdl.handle.net/10261/305910), [Turin](https://hdl.handle.net/2318/1958290), [Pisa](https://hdl.handle.net/11568/1160546) and the [Zenodo record](https://doi.org/10.5281/zenodo.7241538). The article PDFs checked do not contain the table. The Zenodo thinning sheet reports contour areas. Its first seven numerical pairs are used in the [contour comparison](SENSITIVITY.md). The identically numbered supplementary tables of the 2023 article concern a different dataset.

On 31 December 2026 the [paper desk verified the structure of Table S1](https://github.com/siyulai21/tephra-fallout-isopachs/issues/506#issuecomment-8239769542) on supporting PDF p. 8. Its 59 LP rows give geographic coordinates (EPSG:4326) and centimetre columns for LU1, LU2, LU, MU1, MU5, MU, UU and the deposit. LP74 has a middle unit entry but no deposit total. Dashes remain unresolved and visit dates are absent. The [open main article](https://hdl.handle.net/10261/305910), p. 8 and Fig. 4a on p. 10, confirms the unit order and the nine printed totals. The paper desk's summary contains no individual depths or coordinates. Keep the printed totals until the station rows can be checked directly. Bar colours establish stratigraphic order but substituting rounded graphical fractions would lose the measured precision of the section totals.

For a station-level revision, use each LU, MU or UU subtotal only once, keeping subordinate units out of the same sum. Resolve the 45 investigated sections versus 58 map labels, cross-reference the 33 later workbook sites, registration and label changes, record the dates and substrate of revisits, and reconcile the measured totals with the [nine printed logs](FIGURES.md) and [three additional traces](CORAZONCILLO.md). Keep layer, unit and total rows linked so that overlapping components never count twice. Confirm what blank, absent and unmeasured mean before interpreting any zero or minimum.

## Specimens, nominal thicknesses and trays

[Bonadonna et al. (2023)](https://doi.org/10.3389/feart.2023.1166073) describe 154 outcrop samples and 28 tray samples. [Data Sheet 1](https://doi.org/10.3389/feart.2023.1166073.s001) supplies the [154 specimen rows](grain-size-records.csv) in the GSD sheet and 13 specific component sheets. `TOT`, `LU`, `MU` and `UU` denote the full sequence and its lower, middle and upper units. Other rows include layers and sublayers. Repeated labels at different scales record sampled materials. F1 is the percentage finer than 1 mm. It is neither a field depth nor a new site. Fig. 9 discusses combinations from weighted averages. Recovering a mixture of grain-size spectra would not establish the absolute thickness.

[Supplementary Table S6](https://doi.org/10.3389/feart.2023.1166073.s015) relates fragmentation to thickness at 10% of the estimated maximum in a Walker classification. The square brackets may identify local thicknesses selected near the target. Several differ from one tenth of the fitted value. The table does not clearly separate observed readings, rounding, interpolation and a classification target at individual locations.

| Trace | S6 gives | Other evidence | Decision |
|---|---|---|---|
| LP26 NE total | 53 cm at F 67.8% | The three-segment maximum 534.4 cm gives 53.44 cm at one tenth. GSD row 39 has F1 67.886% and Fig. 4a prints 54 cm. | Keep the direct 54 cm. |
| LP26 units | 26, 24 and 4.5 cm | Sum 54.5 cm. Corresponding F1 values in rows 40–42 agree closely. | Evidence of possible local depths. No extra total. |
| LP66 SW total | 53 cm at F 67.3% | GSD row 129 gives 54.923%. The printed 67.3% also occurs for LP34 MU, 67.276% in row 88. | Ambiguous association. Neither value supplies a new accepted total. |
| LP34 SW LU and MU | 29 and 28 cm | Rows 87–88 reproduce F. Full section 64 cm in Fig. 4a. | Do not add to the total or use as independent minima. |
| LP67 SW MU | 40 cm | Row 130 gives F1 75.859%, agreeing with 75.9%. | Plausible component. Await a direct depth table and field context. |
| LP69 SW UU | 4 cm | Rows 137–141 contain no UU sample. | Unit, location and derivation need checking. |

[Table S3](https://doi.org/10.3389/feart.2023.1166073.s012) gives [T1–T7](../../sources/tajogaite-2021/bonadonna-trays.csv) in **kg/m²**, for 29–31 October and 31 October–4 November. §3.4 reports actual collection intervals of 43.6–50.6 h and 95.5–98.3 h, normalisation for the eruption-rate calculation and a middle-unit bulk density of 1,386 kg/m³ to convert mass to volume. Using one density for short sampling periods would give estimated deposit equivalents. The trays have neither complete time coverage nor measured in-place bulk thickness. Tables S1, S2, S4 and S5 supply no additional point totals. In particular the outer zero-mass lines of Table S4 are boundaries for grain-size integration.

[Da Mommio et al. (2025)](https://doi.org/10.1007/s00445-025-01829-w), Fig. 1c and its caption, corroborate LP35 at 182 cm. The four accompanying electronic supplements were also screened. [Romero et al. (2022)](https://doi.org/10.1016/j.jvolgeores.2022.107642), supplement 1 §1.4, report a port sample collected on 30 September, attributed to ash of 25 September. Its depth and exact position are unresolved. Two further candidate readings, San Nicolás and Llano del Jable, are [cross-checked against the earlier logs](ROMERO.md) before any use. [Bonechi et al. (2024)](https://doi.org/10.30909/vol.07.01.5165) focus on particle characteristics in mid-November, including samples of 15, 17 and 18 November. Particle sizes cannot measure accumulated depth.

## Testing an alternative vent and the distal record

[Sample table](ruggieri-samples.csv) · [Origin diagnostics](ruggieri-ranges.json) · [Reader](../../../benchmarks/tajogaite_ranges.py)

[Ruggieri et al. (2023)](https://doi.org/10.1016/j.scitotenv.2023.167103), §2.1 and Table 1 p. 5, explicitly measure from the **first opening vent**, 28°36′54.17″ N, 17°52′07.00″ W. This location is 468.9 m toward 305.3° from the adopted effective centre. It lies 22.7 m from Copernicus MONIT63 vent feature 3. For the 14 distinct positions of the 19 specimens, WGS84 geodesic distances from this first opening have median absolute discrepancy 5.9 m and maximum 50.9 m relative to the printed distances. The corresponding discrepancies from the adopted origin are 346.6 and 471.6 m. Distances over 10 km are printed to 0.1 km. This check supports treating the two references separately. It does not locate the source of every plume or preclude activity at other vents.

The transcription keeps minutes and seconds and reads O as *oeste*. IRB samples came from roadsides a few hours after deposition. Some PDG pairs represent layers at one location. December material was often collected in public containers emptied every two or three days, potentially with ash brought from different gardens and roofs. Three PDG samples were wet. EAP alone is explicitly described as collected during fallout. The table lists PDG-04 and PDG-18 at Los Sauces, 23.1 km from the first opening, on different dates. The nearest Shatto zero is 1.87 km away. At Fuencaliente, PDG-16 and PDG-17 are 105 m from S138, also an archived zero. Neither comparison establishes co-located positive ground thickness or refutes a later inspection. Mixing, movement, clearance, timing and visibility all matter. None of the 19 records gives a thickness.

## Two substantial profiles with inadequate point control

[Label positions, sensitivity and hashes](profile-locations.json) · [Registration code](../../../benchmarks/tajogaite_profiles_map.py) · [Source ledger](literature.csv)

[Parés et al. (2022)](https://doi.org/10.3390/geosciences12070271), Table 1, give [four lapilli and two lava sample localities](../../sources/tajogaite-2021/pares-samples.csv). They do not give accumulated bed depths. The later [Parés et al. (2025)](https://doi.org/10.1029/2025GL116443) paper §3 describes about **350 cm** directly on a house terrace <1 km from the centre, with 78 specimens at intervals of about 5 cm. [The magnetic data](https://doi.org/10.5281/zenodo.15681191) include sample heights to 365 cm. The discrepancy does not justify treating either number as a precise measured total. Fig. 1 compares this profile with a Romero log. The authors infer the LU–MU transition near 200 cm in their profile. The two logs have different scales and need not have identical boundaries. A terrace may preserve a sequence yet also shelter, shed or concentrate ash. Its contributing area, parapets, cleaning history and full unit coverage remain unresolved.

[Gutiérrez-Patricio et al. (2026)](https://doi.org/10.5194/bg-23-8319-2026), §2 and Fig. 1, describe **20 cm** above pre-eruptive soil at Las Manchas. The buried O horizon provides evidence of stratigraphic contact. Two years later they describe moss colonisation and a biofilm. Five subsamples per type were pooled, near fumaroles. The stated thickness describes the local burial, without an unambiguous point or separate reading per subsample. The [ENA study](https://www.ebi.ac.uk/ena/browser/view/PRJNA1192049) supplies a 2023 collection year but a coarse 28.0° N, 15.4° W position outside La Palma. Wind, erosion, soil alteration and settlement since eruption end remain possible.

**Geographic test.** We located the *symbols* independently of the model. The centre of each red marker comes from its native JPEG in the original paper. Results use EPSG:32628, WGS84 geodesic ranges from the adopted origin, and the [Copernicus EMSR546 final footprint](POSITION.md). The images were inspected locally. Only numerical checks are published.

| Locality | Registered range and azimuth | Red mark width × height | Nominal margin outside flow | Flow fraction of 250 m disk |
|---|---|---|---|---|
| Terrace | 751–761 m at 248.5–248.6° | 40 × 39 px, about 460 × 450 m | 16–18 m | 41–42% |
| Las Manchas | 3,084–3,102 m at 267.3–267.7° | 32 × 34 px, about 500 × 520 m | 27–49 m | 75–77% |

- Terrace Fig. 1a uses a registration to the lava boundary. Extract the mapped colour classes, close gaps by 3, 5 or 7 pixels, and omit the 36 pixels surrounding the red star from edge selection. Fit a translation, rotation and one scale to the final exterior by iterative reweighting of nearest-edge matches. Four starting transforms per closing size give 12 checks, with median edge residuals of 8.9–9.9 m and 90th percentiles of 28.1–41.5 m. The fit and margin use a common geometry. Local flow-edge disagreements are not independent control errors.
- Las Manchas Fig. 1A uses contrast-normalised image tiles matched to a 2024 PNOA reference at 15.625 m/px. A harbour and the cone initialise orientation. Omit tile centres within 70 pixels of the marker, reject weak or search-edge optima, then fit robust affine transforms. Four tile sizes of 64–104 pixels and uniform or locally weighted fits give 24–69 controls. Leaving out each of the six nearest controls in turn gives 2.7–64 m residuals across eight fits. Adjacent imagery and controls are correlated. These ranges are diagnostic.
- The original 900 m orthophoto views from 2021 and 2024 show a changing flow margin and multiple possible surfaces. The disk approximates symbol size. It provides no probability distribution over sites. Pixel registration alone cannot identify a terrace or pit. To reuse these readings, seek the excavation coordinate and its support, photographs establishing surrounding ground, substrate, changes since deposition and the complete unit log. Neither provisional marker position enters the field inventory.

## Buildings, commercial samples and offshore coverage

The [building survey](CORAZONCILLO.md) recovered three additional section curves after the principal survey was fixed. The implications of cleanup, roofs, lava and shortened stratigraphy need site-specific review. [Reyes-Hardy et al. (2024)](https://doi.org/10.3389/feart.2023.1303330), §§3.1–3.2 and [Fig. S2](https://doi.org/10.3389/feart.2023.1303330.s001), compare observed and interpolated **kPa** at 14 positions. The graph uses unit colours but lacks site identifiers and complete section-depth pairs. Their spatial interpolation uses Bonadonna contours. [Dominguez et al. (2025)](https://doi.org/10.5194/nhess-25-4815-2025) also use reconstructed thickness surfaces for road impacts. The [hazard archive](https://doi.org/10.5281/zenodo.17543235) layer inspected contains 45 polygons. It does not provide new station observations.

[de Damborenea et al. (2026)](https://doi.org/10.1038/s41529-026-00893-7), Methods, report bulk sampling of the upper 0–30 cm at Puerto Naos and Tacande in late January 2022. The approximately 2 kg samples per locality mix horizons, with neither precise stations nor evidence that 30 cm is a lower bound on an undisturbed fallout bed. [Ecological plot studies](FOREST.md) provide better local constraints on land cover and possible survey overlap.

No offshore bed-thickness series was recovered. Searches included *La Palma sediment traps ash*, *Cumbre Vieja marine sediment tephra fallout*, *cenizas volcánicas océano sedimento* and tephra on neighbouring islands. Satellite plumes, air concentrations and material collected from the sea surface do not establish final bed thickness. A high-value independent check would pair shelf or neighbouring-island observations with collection intervals, density or measured depth, first deposition versus remobilisation, sediment mixing and detection limits.

## Replay

The following offline checks use the reviewed transcription, stored numerical results and public crop. The second sequence checks the actual PDF hashes, full figures and original IGN WMS responses. Obtain the [Ruggieri et al. PDF](https://zenodo.org/records/18998633) for the optional Table 1 identity check.

~~~sh
python -m benchmarks.tajogaite_ranges --verify
python -m benchmarks.tajogaite_profiles_map --verify
python -m benchmarks.tajogaite_corazoncillo --verify

cache=results/tajogaite-sources
python -m benchmarks.tajogaite_ranges --paper "$cache/risk.pdf" --verify
python -m benchmarks.tajogaite_profiles_map --cache "$cache" --download --verify
python -m benchmarks.tajogaite_corazoncillo --cache "$cache" --download --verify
~~~

The earlier Bonadonna article is [CC BY-NC-ND](https://creativecommons.org/licenses/by-nc-nd/4.0/). The public [position diagrams](FIGURES.md) use numeric readings only. A local, hash-checked original can be inspected alongside the published diagrams with the optional command there. Keep that working directory outside version control.

## Follow-up on 31 December 2026

The [DSLP-7 log](CORAZONCILLO.md#buried-section-at-dslp-7) supplies one new site from the property inventory. Searching for the supplementary PDF by DOI and the names *Bonadonna*, *Cumbre Vieja* and *Tajogaite* in the available library returned no Table S1. The Wiley article and XML endpoints returned 403, Geneva returned 503 and the CSIC, Pisa and Turin records listed article PDFs without the separate supplement. The [paper desk summary](https://github.com/siyulai21/tephra-fallout-isopachs/issues/506#issuecomment-8239769542) supports retaining LP74 as a middle-unit occurrence. It supplies no numeric depth.

OpenAlex searches for *espesor cenizas Tajogaite*, *tefra Cumbre Vieja espesor* and *tephra thickness Tajogaite* led to [Díez-Herrero et al. (2024)](https://doi.org/10.7203/cguv.112.29566). The [Valencia repository copy](https://roderic.uv.es/bitstreams/acaf52b0-10ab-490a-9b70-e13f988bce3c/download) has SHA-256 `b4bbf9f0074c4c133e3453d1e66cb43b85e2c4a6c9965c9e7108b8433d775292`. Pages 238–239 locate the small plots broadly in Las Manchas and near the El Pilar astronomical viewpoint. Page 243 gives campaign windows of 16–19 October 2021, December 2021 and April 2024. The two *Espesor (cm)* columns on p. 244 give eight runoff records (1, 2, 6–8, 10, 14, 16) and thirteen infiltration records (3–5, 8–15, 17–18). IDs 8, 10 and 14 recur, leaving 18 distinct numbers for 18 stated tests. For 14 the printed depths disagree (34 and 0.37 cm). The paper supplies no per-test positions, dates or proof of whole primary columns. Fig. 4 on p. 240 locates the separate BT trials at Barranco de Tamanca. Do not assign the small plots to those symbols or sum paired ash and lapilli tests. Seek the original plot sheets and surveyed columns.
