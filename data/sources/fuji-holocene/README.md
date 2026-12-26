# Mount Fuji Holocene fallout sources

These records support the separate [Ōsawa](../../audits/fuji-osawa/README.md), [S-18](../../audits/fuji-s18/README.md) and [S-22](../../audits/fuji-s22/README.md) reconstructions. Each survey follows a named stratigraphic unit. Cross-correlation of the summit, flanks and outlying archives is a scientific assumption tested separately for each unit. The names of summit facies serve as lookup keys.

The [source receipt](upstream.json) gives public locators, byte counts and SHA-256 digests for the original reports, extracted members, original figure streams and related papers inspected on 13 December 2026. The [historical evidence guide](history/README.md) covers additional sections, chronology, map registrations, excavation reports, omitted sites and successive revisions. The open-file links below go to the Geological Survey of Japan (GSJ), AIST. A site number means the number in its own publication.

## Report inventory

| GSJ open file | Material retained | Use |
|---|---|---|
| [601](https://www.gsj.jp/publications/pub/openfile/openfile0601.html) | [Eastern sections](gsj_openfile_601.xlsx) | Yamamoto’s 22 logs matched individually to OFR 732 |
| [626](https://www.gsj.jp/publications/pub/openfile/openfile0626.html) | [Original summit profiles](https://www.gsj.jp/data/openfile/no0626/gsj_openfile_626.pdf) and [transcription](summit-sections.csv) | All 23 pages, with component and unit columns, including unmeasured beds |
| [691](https://www.gsj.jp/publications/pub/openfile/openfile0691.html) | [File 2](https://www.gsj.jp/data/openfile/no0691/gsj_openfile_691.zip) | Hōei crater exposure also in OFR 626 p. 23. The locality name refers to the later crater |
| [702](https://www.gsj.jp/publications/pub/openfile/openfile0702.html) | [Sites](gsj_openfile_702_1.xlsx), [published volume analysis](gsj_openfile_702_2.xlsx), [external samples](gsj_openfile_702_3.xlsx), [summit samples](gsj_openfile_702_4.xlsx) | Register of 233 localities and independent checks on labels, assignments and published comparisons |
| [732](https://www.gsj.jp/publications/pub/openfile/openfile0732.html) | [Stratigraphy](gsj_openfile_732_1.xlsx), [station register](gsj_openfile_732_2.xlsx), [profiles](gsj_openfile_732_3.xlsx) | Yamamoto’s revised and expanded 62 sections. The log identifiers, positions, cumulative depths and subbeds can be checked independently |
| [777](https://www.gsj.jp/publications/pub/openfile/openfile0777.html) | [Crater polygons](Fuji_craters.zip) and [event workbook](OpenFile_Fuji_Craters_Eruptions.xlsx) | Present crater and named cone geometry used for geographic proxies |

The station table in OFR 702 is the starting inventory. Its longitude header says `W`. The coordinates are positive east. OFR 732 explicitly labels them °E, and the overlapping registers place the stations at Fuji. We preserve the source positive values. The following pairs are thickness and mean maximum clast diameter in OFR 702 Table 1. Only the first column in a pair measures bed thickness. A diameter can establish a lead for an unmeasured occurrence. The original authors’ volume estimates in Table 2 and all chemistry samples are excluded from the observation count.

| Unit | Table 1 thickness / diameter | OFR 732 Table 1 row | Summit key | Approximate age used |
|---|---|---:|---|---|
| Ōsawa (Os, A-9) | I / J | 48 | Syk | 1400 BCE |
| S-18 | AI / AJ | 34 | Msd | 550 BCE |
| S-22 (Yu-2) | AS / AT | 29 | Kng | 300 BCE |

These are the rounded compilation ages in the GSJ stratigraphic scheme. The [chronology register](history/chronology.csv) preserves radiocarbon determinations, measured versus corrected ages, context, duplicated identifiers and reported calibration results. The case audits discuss conflicting correlations. The [2020 synthesis](https://doi.org/10.9795/bullgsj.71.517) gives the stratigraphic interpretation, maps and table references.

The [seven-panel map index](plate-review/README.md) links native GSJ figures, numbered maps and enlarged reading cards for the Ōsawa, S-18, S-19 and S-22 station checks.

## From sections to observations

The [reader](../../../benchmarks/pacific_fuji_sources.py) follows the workbook’s internal sheet relationships and reads cells without opening or resaving the spreadsheets. It joins the site code inside each log to the register, allowing two distinct worksheet title errors (`03225-3` and `191211-02`). The old `031029-4` identifier maps to `031030-4` with identical coordinates. The [crosswalk](history/exposure-crosswalk.csv) compares the same physical beds across editions, including reassignments. The revised Takizawa identifier `181113-2` is another view of Loc. 175, checked by four sample IDs and unit thicknesses. The [field decisions](field-review.csv) retain the source literal, preferred interpretation and reason for exceptions.

For OFR 601 and 732 units the replay locates contiguous named rows, compares their individual cm values with the reported total and checks bounding cumulative depths where available. There are two important exceptions.

* At Dainichidō the S-18 sum is **91 cm**. In `031101-1`, D36 calculates `B36+B37+B38+B39*B40+B41+B42` and caches 82. Both the sum of B36:B42 and A42 minus A35 give 91. The same multiplication occurs one row lower in the earlier 大日堂 sheet. The seven subbeds share one assignment and are bounded by soil. The [cell audit](../../audits/fuji-s18/source-checks.json) preserves both formulae. The printed 82 is tested separately.
* At `090913-4` the OFR 601 柴怒田 sheet, row 16, gives a cumulative depth span of 96–120 cm for S-18. OFR 732, row 15, gives 134–159 cm. The bed and unit columns in both sheets give **25 cm**, consistent with the later depth span.

The [trench source](https://doi.org/10.9795/bullgsj.57.329) is Takada and Kobayashi (2007). The two Figure 3 streams and each `column-*.png` preserve the common chart and the expanded sections for contact checks. The [section cards](section-review/) and [second readings](trench-recheck.csv) record where contacts could be followed. A band of mixed soil may confirm a unit without measuring its thickness. Each audit’s `section-readings.csv` and `section-controls.csv` give the accepted and rejected intervals and their scales. The stated graphical resolution describes reading the figure. It cannot quantify loss by erosion or local variation in fallout.

## Geographical assumptions and rights

The principal origin for all three units is 138.730920105° E, 35.362832811° N. This is the centroid of the present inner summit rim (OFR 777, C036, polygon 56). It is a reproducible proxy for a buried or modified source. Polygon 59 supplies an outer-rim alternative. The Ōsawa case also tests a western source. Distances and bearings use WGS 84. Reported decimal places from map registration or terrain calculations support replay and do not imply field accuracy.

Sources for the GSJ reports, sections and crater data are the Geological Survey of Japan, AIST, under the [GSJ website terms](https://www.gsj.jp/license/license.html). Workbook and PDF members listed above are unedited. Extracted figure streams, rendered sections, tabulations, translations, annotations, joins, geographic estimates, thickness corrections and interpretations are project work. The Geospatial Information Authority of Japan (GSI) supplies [elevation tiles](https://maps.gsi.go.jp/development/ichiran.html) under the [GSI terms](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html). The [Shirotsuka subset](shirotsuka-dem.csv), shoreline data and terrain controls are project extractions and calculations. Other publications retain their own rights. Local figure review commands use the cited original when redistribution is unavailable.

## Replay from the repository root

Use the project Python environment. The optional `--verify-pdf` transcription check requires Poppler `pdftotext` and local copies of OFR 626 and OFR 691 file 2 under the names in [the acquisition receipt](upstream.json). The default replay checks the signed transcription and reports absent originals.

```sh
python -m benchmarks.pacific_fuji --verify
python -m benchmarks.pacific_fuji --verify --verify-pdf
python -m benchmarks.pacific_fuji_history --verify
python -m benchmarks.pacific_fuji_east --verify
python -m pytest -q tests/test_pacific_fuji*.py
```

To regenerate every paired survey, run `python -m benchmarks.pacific_fuji --proposal-dir results/pacific` in a clean checkout. This writes the principal inputs and ledgers, the registry proposal and the alternative CSVs. Repeat with `--verify --proposal-dir results/pacific` to check the bytes. The [sensitivity runner](../../../benchmarks/pacific_fuji_sensitivity.py) treats case and scenario hashes separately and checks effective continuation on each training geometry.
