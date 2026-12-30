# Buried Taupō Pumice on the Kaingaroa Plateau

[31 sections and pixel readings](pullar.csv) · [3–22](pullar-1.png) · [27–92](pullar-2.png) · [Full numbered profiles, Fig. 8](https://digitallibrary.landcareresearch.co.nz/digital/api/collection/p20022coll2/id/165/download#page=48) · [Section register](../../inputs/taupo-232-phases.csv)

[W. A. Pullar (1980), *Tephra and loess cover deposits on Kaingaroa Plateau including detailed lithology of Upper Taupo Pumice*, NZ Soil Bureau Scientific Report 44](https://doi.org/10.7931/DL1-SBSR-44), pp. 12, 16–17, 22, 48–65. The two sheets of extracts from Fig. 8 retain the printed numbers and labels. I rendered the scan in grey, cropped it and added separate margin marks and text. The source and excerpts are available under [CC BY-NC 3.0 NZ](https://creativecommons.org/licenses/by-nc/3.0/nz/). [Scan digest and earlier input hashes](hikurangi-provenance.json).

## What a ceiling means

I used the interval marked Tp between younger Kaharoa (Ka) and older Whakatane (Wk), Waimihia (Wm) or Mapara (Mp). Both contacts occur within the same exposure. Their order and the younger cover support retention. Pullar reports no post-Rerewhakaaitu erosion comparable to that of the late glacial period, while noting local gullying in the southern thick flows. The accepted sections lie in the north and east. The capped formation spans the local event. Its internal fall sequence remains unresolved.

* The paleosol belongs to its underlying formation (pp. 14–16). Stars, including those at 3, 4 and 7, identify measured paleosols. The 25 cm note on p. 22 describes the unit generally. Do not add or subtract it. At 6 and 19 even the entire interval is thinner. A star gives no evidence that the whole soil is ash.
* The unit can contain Hatepe lapilli, putty ash, Rotongaio ash, Taupō lapilli, blocks and flow material (pp. 22 and 64). No member thickness follows by difference. Count the **maximum enclosing width** once as an interpreted ceiling. Soil, later ash or flow material can fill part of it. It gives no positive numerical floor for fallout alone. The logged width in `Host_cm` is a reading aid, never a fitted point.
* For retained fraction `f` and ratio `r` of fresh to surviving fall bulk density on a dry mass basis, the preserved share of original fall `T` occupies `f r T`. A host of thickness `H` implies `T ≤ H/(f r)`. The registered limit assumes full local retention and compatible field packing, or enough nonfall material and rounding allowance to cover any deficit. Burial and the high porosity of these pumice soils support that interpretation. Pullar pp. 64–69 and Table 4 describe very soft fine ash in the northeast, with hard pans and compact block deposits elsewhere. R. Q. Packard (1957), [Table 3](https://digitallibrary.landcareresearch.co.nz/digital/collection/p20022coll20/id/222), reports dry bulk densities of 0.36–0.75 g/cm³ in the regional pumice soils. These are context only. Neither spade tests nor regional densities measure `r` at these cuts. Significant loss, dense packing or truncation could invalidate the ceiling. Test `f r = 0.5`, omit 6 and 19 together, omit the Bonisch group 84–88 and omit the entire series. None of these alternatives determines a site correction.

## Reading and location checks, 30 December 2026 UTC

The Manaaki Whenua catalogue search used Rotongaio, Hatepe, Taupo lapilli and Taupo pumice. The original measurements are omitted on the isopach plates (p. 16). Tables 3–5 give chemistry, classes and selected soil horizons. I found no matching register of complete Tp widths. The Fig. 8 logs alone supply both the individual grid references and scaled formation contacts. Part II's upper member and shallow soil profiles cannot be substituted for the complete logged formation or uniquely joined to these cuts. No contour supplied a reading.

Use the PDF leaf matching the printed page, rendered in PyMuPDF at scale `1600 / page.rect.width` with no further resizing. In pixels from top left, use the middle of each stroke **inside** the column. Metre guides between columns can cross a bed. Only the lower parts of the deep sections switch to annotated depths (pp. 17, 48). All selected contacts lie in the scaled upper 3 m. For top `a` and base `b`, and local panel guides `z` and `d` at zero and two metres, take `200 (b−a)/(d−z)` cm. Allow three pixels each way per pick for ink, skew and reading. Round `200 (b−a+6)/(d−z−6)` up to the next multiple of five cm. At 6 that gives `200 × 20 / 254 = 15.75`, hence ≤20 cm. No observation uncertainty is inferred from the drawing tolerance.

A second reader checked the 31 headers and centre-window contacts within one pixel. Fig. 8 repeats crossroads on different traverses. Here are the two span readings in pixels, each pair counted once.

| Section | First page and span | Second page and span |
|---|---|---|
| 9 | 49 · 44 | 62 · 41 |
| 20 | 50 · 68 | 60 · 67 |
| 22 | 50 · 36 | 62 · 38 |
| 27 | 51 · 118 | 60 · 116 |
| 31 | 51 · 72 | 62 · 75 |
| 35 | 52 · 142 | 60 · 138 |
| 37 | 52 · 86 | 63 · 86 |

Use the first drawing except for the wider thin bed at 22. There the second ruler spans 263 px, giving `200 × 44 / 257 = 34.24` cm, hence ≤35 cm. Test 40 cm for a shorter common ruler. Section 31 rounds to 65 cm on both drawings.

Use North Island Grid yards (NZMS 1 N86), `400000 + 100 × NNN` north. East is `300000 + 100 × EEE` west of the wrap (9xx), otherwise `400000 + 100 × EEE`. Apply EPSG:27291 inverse and NZGD49 to WGS84 (2), as at [Rijkse 4](RIJKSE.md). A grid step is 91.44 m. Coordinates carry conversion precision. Position and route sequence agree with the [location diagram](https://digitallibrary.landcareresearch.co.nz/digital/api/collection/p20022coll2/id/165/download#page=47). The closest pair 84–85 differs by two steps on each axis, about 260 m, at 3.0 and 3.5 km along the route. Separate IDs and contacts distinguish them. The nearest earlier section is Galatea School, 3.03 km from 91. Screening Smith, Wilson & Walker and Tapscott including nonnumeric sites found no duplicates.

## Remaining numbered sections

| Fig. 8 IDs | Reason to hold |
|---|---|
| 1, 68 | Okaro Breccia immediately above. No demonstrated intact fall surface under breccia. |
| 2 | Tp under Rotomahana Mud directly, without the older Kaharoa seal. The longer open interval and soil survival need checking. |
| 10–12, 66, 69 | No secure Tp pair. No zero or detection threshold follows. |
| 16 | The Will pit has internal contacts and rooting detail. The pan at 90 cm depth (pp. 69, 73) is unsuitable as a thickness. |
| 26, 71 | Explicit tephra flow. |
| 13–14, 17, 23–25, 32–34, 36, 38–65, 67, 70, 72–76, 79–83, 93–98 | Surface logs lack the younger cap. Upper contacts, fill or recovery remain uncertain. |

Earlier accounts also need separation. [Baumgart (1954)](https://digitallibrary.landcareresearch.co.nz/digital/collection/p20022coll20/id/131), pp. 456–457, describes 9 inches of Rotongaio and 20 inches of Hatepe lapilli at the quarry 1.2 miles southeast of the Terraces Hotel. The variable lapilli above reach 5 ft. Page 463 gives a much thicker coastal stack immediately south of Waitahanui. Hold both pending a crosswalk of the historic quarry and cliff exposures to the later numbered logs and a check for local erosion or infill. Neither the village nor the hotel fixes the face.
