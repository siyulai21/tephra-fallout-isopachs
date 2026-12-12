# Taupō Rn-C primary records

[Case](../../../eruptions/taupo-232/README.md) · [Audit](../../audits/taupo-232/README.md) · [Upstream identifiers and digests](upstream.json) · [Local digests](SHA256SUMS)

R. T. Smith (1998), *Eruptive and depositional models for units 3 and 4 of the 1.85 ka Taupo eruption*. University of Canterbury doctoral thesis, [DOI 10.26021/8504](https://doi.org/10.26021/8504), [repository record](https://hdl.handle.net/10092/5928), [original PDF](https://ir.canterbury.ac.nz/server/api/core/bitstreams/f00f516b-5e66-41f3-8798-c0c925a68db6/content). The title uses the historical age estimate. The recovered `smith_thesis.pdf` matches the University's 36,882,230-byte original and MD5. Its SHA-256 is `2e8bb5f9eed5526cea38ad9663b4a1d1ab76085f31ab2558e1544e9f53bbc51b`.

## Field register

| Printed pages | Material checked |
| --- | --- |
| [310](smith-p310.png), [311](smith-p311.png) | Survey extent, omitted entries, logging, grade and NZMS 260 coordinate conventions |
| [312](smith-p312.png), [313](smith-p313.png), [314](smith-p314.png) | Full 198-section register with Rotongaio and Hatepe subunit thicknesses and clast sizes |
| [139](smith-p139.png) | Fig. 4.5A section logs, including the Rn-C correlation at Rotopuha Road |
| [154](smith-p154.png), [157](smith-p157.png) | Field grade screen, Rn-C dispersal, vent and volume discussion |
| [162](smith-fig4-14.png) | Fig. 4.14 with a phase vent, reference grid, subunit C site readings in millimetres, contours and legend |

These PNGs contain the native bitonal scans extracted with Poppler, without a PDF rasterizer, rescaling or OCR substitutions. For a printed page `p`, run `pdfimages -png -f "$((p+17))" -l "$((p+17))" smith_thesis.pdf page` and take the full-page `page-000.png`. Figure 4.14 is 3,413 × 2,330 pixels. The academic source retains its original authorship and rights. The PNGs are limited to the evidence needed for the review.

[Appendix transcription](smith-appendix1.csv) includes every section, road or nearest feature, sheet, two three-digit grid fields, the original C entry and any shared section qualification. Road spacing and punctuation are normalized for display. Read `easting` and `northing` as fixed-width strings. There are separate columns headed **C** under Rotongaio and Hatepe. This transcription uses Rotongaio C in **Subunit Thicknesses (mm)**, between B and D. The MC, MP and ML columns give clast dimensions. All adjacent cells can be checked on the native sheets.

[Figure readings](smith-figure4-14.csv) preserve the marker inventory, first reading and same-reviewer check on a fresh series of extracts. The numbers refer to the red or blue callouts on the [numbered copy](../../audits/taupo-232/numbered.png). [Grid picks](smith-grid.csv) use the 10 km grid crosses, the vent star and the reef triangle on the unmarked scan. [Visual checks](../../audits/taupo-232/visual-check.md) connect each field row to its own crop.

## Search for the missing fields

Checked 12 December 2026. Smith provides the 198 original localities. The remaining search concerned a numerical vent, direct local measurements omitted from the table, and independent reconstructions of the same bed.

- In Smith, I checked the section catalogue, stratigraphic transects and clast descriptions in chapter 4, subunit maps including Figs. 4.14–15, the primary grades and lake sections in chapter 5, and the vent synthesis in chapter 6. The missing measurements at the adjacent Kakapo and Rotopuha sections remain ambiguous. The C value at locality 165 survives on the map. The other subunits in the same appendix give no missing C entries by subtraction.
- The [Smith and Houghton (1995) abstract](https://doi.org/10.1007/BF00300987) identifies the phase-4 source on the northeastern part of the fissure. The publisher supplied a subscription preview. No separate section workbook was linked there, and the full article was unavailable through that route. The later thesis provides the original investigator’s complete printed field list.
- DataCite searches for `"Rotongaio" "Smith"`, `"Rn-C" Rotongaio`, `"Waiwhiowhio" "Taupo" ash` and `"Hatepe" thickness data` found the thesis but no independent station register for this bed. OpenAlex searches using Taupo, Rn-C, Rotongaio, Y4 and dispersal did not recover a second quantitative Rn-C list. The Zenodo API search returned HTTP 403. Archive catalogues for the IAVCEI dispersal project showed no Taupō dataset. These searches leave open unpublished field notebooks and earlier survey versions.
- The [GVP Taupo catalogue](https://volcano.si.edu/volcano.cfm?vn=241070) supplies event identity and VEI. Its generic crater and named feature coordinates do not identify the Rn-C vent. [Piva et al. (2023)](https://doi.org/10.1038/s41598-023-42602-3) corroborate the eruption age with Antarctic ice, but that glass identification has no separate Rn-C bed measurement. Distant Unit Y glass occurrences and total Taupō tephra do not isolate Rn-C.
