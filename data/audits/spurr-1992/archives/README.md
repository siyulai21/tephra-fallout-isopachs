# Can the Alaska archives locate the missing Crater Peak sections?

[Survey overview](../) · [Earlier search](../SEARCH.md) · [Station decisions](../REVIEW.md) · [Sources and checksums](sources.csv)

**No extra event-specific input is justified by this review.** A 17 cm September bed photographed on snow could be a new site. A later map and a geochemical archive give clues to its identity, but neither establishes a unique link. An August symbol on the same map lies almost 3 km closer to the vent than the stated range of a photographed 16 cm bed. A separate 5 cm bed preserved in tundra is assigned to 1992 as a whole.

![Positions of the Gardner symbols, the published August and September stations, the disputed S3 plate marker and the possible ranges of the photographed sections](sections.png)

The gold arcs use the reported ranges and compass directions in [Neal and colleagues (1995), USGS Bulletin 2139](https://doi.org/10.3133/b2139), chapter 7, figures 3 and 4, pp. 70–71. The red diamonds come from a **different paper**, [Gardner, Cashman and Neal (1998)](https://doi.org/10.1007/s004450050208), figure 4, preserved in an [Alaska DGGS geodatabase](https://doi.org/10.14509/29847). A, J and S on that figure distinguish the three mapped positions. The article's full site account was unavailable in this review. Gardner and Neal contributed to both papers. A new figure alone cannot establish a new observation.

## The strongest case for adding a bed, and the counterevidence

The [placement table](placements.csv) and [nearby stations](photo-comparisons.csv) use the [mapped vent](../vent.json). Distances to photographs are the shortest distances to arcs at 6.4 km east or 7.2 km northeast in the local plane, allowing a full 45° compass sector. This conventional interpretation gives the photographs no exact bearing. The word *approximately* leaves the radial uncertainty unspecified. Neither arc delineates a confidence region. The site comparison lists all numbered positions within 12 km, including stations missing depth.

| Candidate | Evidence for a match | What could go wrong |
|---|---|---|
| September, S | With the mapped vent and printed scale the symbol lies at 7.373 km and 46.94°, just 173 m from the 7.2 km arc. The closest numbered [table point](../station-positions.csv) is S5 at 3.54 km from the symbol. The photographed 17 cm section rests on snow. | Page 71 describes the basal sand A′ at one locality 6.5 km from the vent. The caption identifies A′ in the photograph at about 7.2 km. The text could refer to the same section, or another. The shorter range closely matches the [disputed inset position of S3](../plates/#checks-against-terrain-and-other-records) at 6.48 km. |
| August, A | At 3.424 km and 102.65°, the symbol falls 560 m from A2 and 639 m from A1. The August [field 35](../august/localities.csv) at A1 and the 35 series below are a possible link. | This marker falls 2.98 km short of the 6.4 km photo arc. The caption places **16 cm on older Redoubt ash**. A9 and A10 have 16 cm readings at 7.00 and 8.39 km. The geographically close A7 has only 3–4 cm. A1 is a loading on a glacier with no thickness. |
| June, J | The symbol at 12.39 km and 356.63° is closest to [J2](../REVIEW.md#june) across four interpretable placements. | Even the printed scale gives a 1.65 km separation. J2 falls near the limit of the whole-symbol check. A month label does not identify the field number. |

S3 illustrates why both distance and field evidence matter. Its table position is 9.45 km from the vent. The station description places it on the east side of Straight Creek Glacier, at 4,100 ft, in better agreement with that table location than the inset. Its reported **5–11 cm** conflicts with 17 cm. Registering the Gardner symbols to the vent and Mount Spurr summit places S 2.17 km from the S3 inset point. The 2.68 km displacement allowed by our deliberately broad symbol test for that registration cannot rule out the same vicinity. These alternatives leave both duplicate sampling and a geographically distinct section plausible.

A secure tie would need the original annotated sampling map, photograph metadata with field numbers, or text linking a named exposure to coordinates or an identifiable feature. Until then, adding 17 cm at S would import both an assumed position and an assumed independence. Any sensitivity using such a placement should compare addition with replacement of a possible duplicate, keep the estimated position visible and exclude the case from validation claims about the original survey.

## Why the geodatabase alone would misplace S

Mulliken, Schaefer and Cameron (2018), Alaska Division of Geological & Geophysical Surveys (DGGS) [Miscellaneous Publication 164](https://doi.org/10.14509/29847), describe uncertainty in manually georeferenced small illustrations. Their `alaska_tephra_contours` contains open line features 644–646 for `Spurr 1992`, citation 128, figure 4. None specifies isopach thickness, loading or clast diameter. The [six endpoints](mp164-endpoints.csv) and the associated 662 × 662 pixel JPEG let us test this registration without assuming that any numbered site matches a symbol.

1. Identify the two exits of each line at the map edge. Preserve [the manual readings](gardner-pixels.csv) in native pixels, origin upper left. Use only the observed terminal strokes for broken lines. Each attached copy of `Gardner_fig4.jpg` has the same SHA-256. The archive lists the first line as June, the second as September and the third as August.
2. Transform NAD83 Alaska Albers metres (EPSG:3338) to geographic NAD83, treated as coincident with WGS 84 here. Compute east and north as geodesic range times sine and cosine of azimuth about the mapped vent. Fit one scale, rotation and translation from east-right, north-up image coordinates. The visual assignments minimize the root mean square distance among all 720 endpoint permutations, **101 m** compared with 4,147 m for the next best. [Leave-one-endpoint-out errors](endpoint-tests.csv) are 52–225 m.
3. Apply that transform to the two mapped peaks. The [resulting source](alignment.json) lies **1.65 km east and 5.90 km south of the vent**. The gap of 6.12 km persists with an affine transform (6.06 km) and after omitting both ends of any one fan (5.98–6.17 km). The inferred Mount Spurr marker misses the [GNIS summit](../../../sources/spurr-1992/gnis.csv) by 5.57 km. A transform that reproduces the line geometry can still displace the source. The `mp164-check` row for S consequently gives an eastward bearing of 95.88°, incompatible with the northeast photograph.

These discrepancies apply to three specific interpreted features and the implied registration. Other MP 164 contours have different source figures. No geodatabase coordinate is corrected or silently substituted.

### Alternative registration without the archived lines

For `vent-bar`, centre the Crater Peak symbol on the mapped vent. Use the scale of 110 pixels for 5 km and north upward. For `peak-bar`, anchor that symbol to GNIS Crater Peak summit 1412855 instead. For `vent-summits` and `peak-summits`, replace the scale and north arrow by a two-point similarity with the indicated origin and the Mount Spurr symbol tied to GNIS 1414051. The four S centres span **6.68–7.91 km at 41.73–48.74°** relative to the vent. Their agreement in general direction is informative despite their common image.

The `mark_test_m` field is a deterministic upper bound for a reading challenge in projected metres. Allow shifts by the visible mark radii, 7 pixels for a station, 12 for the crater symbol and 6 for the summit cross. Allow 1 pixel at each scale-bar end and north-arrow end. If the station-to-crater vector is `z` and the complex multiplier `k` represents rotation and scale, the change in `kz` is bounded by `max|k| × 19 + max|Δk| × |z|`. For the scale bar use the shortest allowed length of 108 pixels and the rotation from shifting the 36-pixel arrow by up to 2 pixels. For the second-anchor transform, shorten the baseline by up to 18 pixels and use the reciprocal-baseline change. This bound neglects field error, terrain change, map generalization and ambiguity in the actual location represented by each symbol. It describes a perturbation of drawings, with no probability model.

## Sample identity across two public releases

The [MP 164 sample extract](mp164-samples.csv) joins the December 2017 GeoDIVA snapshot on station and sample identifiers. `Crater Peak 1992` is the sample filter, distinct from the contour filter. The 21 records include 10 station IDs. The `mentions_thickness` field simply tests whether the sample description contains “thick”. The decisions below also use the original publications.

- The four 19B records (citation 2125) have distinct station IDs at identical coordinates. In [Bulletin 2139](https://doi.org/10.3133/b2139), chapter 12, pp. 132–134, Swanson, Harbin and Riehle describe a single bulk sample 110 km downwind, with four glass populations. Their 0.5 mm value refers to maximum grain size. A tempting correlation to [September field 19](../../../sources/spurr-1992/samples.csv) at station 14 is unproved. Its porch and roof readings come from 97 km away and no matching observer or site name appears.
- The SS-2 analyses from Manley Hot Springs corroborate [the named June site](../REVIEW.md#june). For proximal lapilli, the text calls JB-4B2 “JBS-4B2” on p. 133. The JB-4 series and Harbin and colleagues' 92JBS-04 series (citation 2099, chapter 13, p. 140) have parallel suffixes, clast types and pairs of light and dark glass populations. Their analytical means differ. Overlap is likely. The geodatabase gives JB-4 an explicitly arbitrary location and 92JBS04 the Mount Spurr reference coordinates. One centimetre in the latter description is a clast diameter.
- AVO-PAT comprises different analyses associated with timed Anchorage collections. UA2619 (citation 10771) has generic Anchorage coordinates and a sample comment calling the site proximal. Neither record identifies a new thickness or proves a tie to A47. [OFR 01-370, figure 14](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) independently depicts a car in Anchorage with 3 mm. The exact exposure remains unknown.
- The one explicit bed thickness in the extract belongs to Wallace (citation 3405). See the site analysis below.

[Coombs and colleagues (2025), DGGS Raw Data File 2025-2](https://doi.org/10.14509/31455), report 20 Mount Spurr analyses in the introduction and table 1 but describe 21 in the Mount Spurr subsection. The [workbook subset](rdf-whole-rock.csv) contains **20** rows, 442–461. An independent spreadsheet import and a direct reading of the archived worksheet both found the same 20 and the same six tephra-fall samples. Columns E and F give **volcano** coordinates common to all 20 rows. The dictionary explicitly reserves L and M for **sample** coordinates. Only six rows have these populated, and none of them is coded Tephra Fall.

| Workbook rows | Evidence | Consequence |
|---|---|---|
| 444–446 | Gardner, `921005-3A`, `3B` and `3BB`, September, year only. Dark upper, tan lower, dark lower. | An October 5 reading of the prefix is plausible given the campaign, but the recorded date gives only 1992. No coordinates, section depth or unique link to S. |
| 459–461 | Neal, `NS(2)-92-35A`, `35B` and `35BB`, August, year only. Dark upper, tan lower, tan lower. | Field 35 in the August survey is one possible connection. A suffix A here belongs to the upper sample. In the 1995 stratigraphy, A is the lower main layer. Joining by suffix could reverse the sequence. |
| 443 and 452–453 | `920924-4` at 4,600 ft on Kidazgeni Glacier, linked to Stop 35. August material `92AMm111` has the same position. | Harbin and colleagues' Stop 35, p. 140, is a September andesite at 1,402 m (4,600 ft). August survey field 35 is a different context at a reported 2,300 ft. A number or shared coordinates cannot unite these samples across eruptions. |
| 449–451 | `92AMm102` collected August 21. The archive questions the airfall interpretation. | The positions describe material classified as Other. No bed depth or event assignment accompanies those analyses. |

The USGS [field tables](../../../sources/spurr-1992/samples.csv) distinguish published station numbers from field identifiers. In OFR 01-370 table 3, **field 35 is station A1**. The 5,792 g collected from 0.0225 m² yield 257,422 g/m². The thickness cell is empty. Table 5 gives **field 56N for S3**, with 50–110 mm. The “3” in Gardner’s identifier cannot by itself tie the September samples to that field stop or the photographed bed.

The workbook includes years and numerical date serials in the same column. Both the original value and the calendar rendering are retained. A January 1 date could encode only the year. Collection dates alone cannot assign eruption dates.

## An annual bed at pit CP5

Kristi Wallace's [2003 thesis](https://avo.alaska.edu/explore/reference/3405), [PDF](https://avo.alaska.edu/pdfs/Wallace.thesis_reduced.pdf), table 1 (PDF p. 22), section 2.2.4 (PDF p. 37), figure 9 and appendix A (PDF p. 124), places **5 cm** of well-sorted coarse lapilli at the surface, pit 2 unit a. AT-210 (`01KW-CP2-1`) and AT-251 (`01KW-CP5-1`) represent this same unit. The next 5 cm layer, unit b, belongs to 1953 and lies below a thin organic separation. Wallace identifies 1992 by colour, clast density and inflated granitic xenoliths. The three eruptions within 1992 were not separated.

[Table 1 GPS values](wallace-table-1.csv) and the [archived station positions](mp164-wallace.csv) allow a check on the pit location. Wallace does not specify a datum there. [Using NAD83](wallace-checks.csv) puts CP5 just 2.4 m from the archive point and 7.387 km from the mapped vent. NAD27 with the survey shift gives a 131 m gap and range 7.302 km. Both exceed the quoted 6 km. The other three thesis locations also exceed their stated ranges by 1.37–2.26 km for either GPS interpretation. Datum choice alone cannot resolve the differences. The archived position gives 3,061 ft in the [modern elevation grid](../../../sources/spurr-1992/), with 2,948–3,178 ft within 250 m, compared with the 2,500 ft bench description on PDF p. 43.

August deposition fits the broad geography. The archived pit is 493 m from A4 (4–5 cm) and 815 m from A5 (3 cm). However, similarity to the measured thickness cannot decide the event and also serve as independent verification. The later vegetated surface, bioturbation and variable thickness reported by Wallace are additional cautions. Compare the three `CP5-annual` rows as alternative associations of one pit. A forward check would combine predictions from all three eruptions once at CP5, explicitly allowing uncertain preservation. No phase is assigned from an interpreted footprint.

### Can the glass analyses date the 5 cm bed?

Wallace (PDF p. 40) attributes the CP5 deposits to fallout from the eruption cloud. Table 6d (PDF pp. 61–62) distinguishes two glass populations **within AT 210**. A and B average 61.37 and 76.70 wt% SiO₂. The plus sign marks analysis of glass in a juvenile lapillus. The prose on p. 69 describes a single rhyolitic composition in a clast, while §4.2.1.a.4 describes bimodal populations at CP5 and Fig. 18a compares 14 andesitic analyses within AT 210. These observations give no vertical boundary or separate depth for either population.

The [thesis comparison](https://avo.alaska.edu/pdfs/Wallace.thesis_reduced.pdf#page=165) of independently dated material illustrates the ambiguity. Andesite glass from June and August proximal lapilli (92JBS01 and 92AMm111B) has a similarity coefficient of 0.93. The August and September distal samples (AVO-PAT and 19B) give 0.97. Neither pair includes CP5. Keep [CP92-CP5](../../../inputs/spurr-1992-phases.csv) once as an incomplete 1992 record. The minimum assumes local preservation without net concentration in tundra. The pit log and chemistry leave both the month and the number of eruptions represented unresolved.

## Sources, transformations and verification

The [source ledger](sources.csv) identifies the DGGS archives, reports, map attachment and thesis by URL and SHA-256. The [survey source ledger](../../../sources/spurr-1992/files.csv) identifies the USGS reports, GNIS and 3DEP sources. This project selected factual metadata, joined records, converted dates and coordinates, read marks and compared locations. These interpretations are the project's own. The State of Alaska, Department of Natural Resources and DGGS have not endorsed these changes. No journal image or thesis page is reproduced here.

The [offline diagnostic](../../../../benchmarks/spurr_1992_archive.py) reads the compact extracts and original survey ledgers. The [map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/spurr_1992_archive_map.py) uses the calculated positions. Tests include a separate trigonometric check from native mark centres. From the repository root run

```sh
python -m benchmarks.spurr_1992_archive --verify
python -m benchmarks.spurr_1992_archive_map --output /tmp/spurr-sections.png
python -m pytest -q tests/test_spurr_1992_archive.py
```

For optional [source re-extraction](../../../../benchmarks/spurr_1992_archive_sources.py), use the exact ZIP files in the ledger and GDAL `ogr2ogr` with OpenFileGDB support (tested with GDAL 3.10.3). This verifies the associated image hash without distributing the image. Independently inspect the manually transcribed coordinates in table 1 and mark centres in the identified JPEG when re-evaluating the interpretation.

```sh
python -m benchmarks.spurr_1992_archive_sources --verify \
  --mp164 /path/to/mp164_tephra-distribution-database.zip \
  --rdf /path/to/rdf2025_002_whole-rock-geochemical-data.zip
```
