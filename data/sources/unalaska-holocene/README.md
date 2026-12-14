# Unalaska Island and neighboring tephras

This is a source archive for **event attribution and stratigraphic review**. It includes layers described as soil, sediment and flow deposits, unassigned ashes, repeated samples, laboratory data and stations without logged sections. Inclusion here implies neither a source assignment nor acceptance of a thickness.

The [sample and spot identity audit](../../audits/unalaska-holocene/identities/README.md) traces competing identifiers to specific layer rows and checks how repeated chemical analyses affect apparent population shares. Consult it before using these workbooks together.

## Citation and edition

Larsen, J.F., Schaefer, J.R., Dietterich, H.R., Vallance, J.W., Rosenkrans, H.S., Van Eaton, Alexa, Wallace, K.L., Kleiner, Wil, and Hatfield, Virginia (2026). *Stratigraphic and electron microprobe data for Holocene tephra from Makushin Volcano, Alaska, and for interbedded tephra from other volcanoes located among or near the islands of the eastern Aleutians*. Alaska Division of Geological & Geophysical Surveys (DGGS), Raw Data File 2026-12, 5 pp. [DOI 10.14509/32059](https://doi.org/10.14509/32059). The cover describes review for clarity and consistency without technical peer review.

| Public source accessed 14 December 2026 UTC | SHA-256 |
| --- | --- |
| [Data ZIP](https://dggs.alaska.gov/webpubs/data/rdf2026_012_strat-empa-data-makushin-volcano.zip) | `bdb160d2c1da75c32e385664ba8150cd0c17fc8ebc980081b822a125453adf5f` |
| [Report](https://dggs.alaska.gov/webpubs/dggs/rdf/text/rdf2026_012.pdf) | `c6cbcc71ecfef214e4e5889571ab98823e4eaec5b5ece34a19f80e528fcd77ee` |

The [catalog](https://dggs.alaska.gov/pubs/id/32059) gives **March 2026**. The archive metadata (`metadata/RDF2026-12.txt`) gives 25 March for metadata and format version. The [workbook ledger](editions.csv) distinguishes these dates from the ZIP timestamps of 15 June and the modification times in `docProps/core.xml`. The Samples and EPMA workbooks carry times on 16 June UTC. The other ten workbooks have 25 March modification times. These metadata alone cannot establish whether or how fields changed. Pin the ZIP and individual workbooks before comparing editions. [GeoDIVA](https://doi.org/10.14509/geodiva) also hosts project data according to p. 1. Repeated dissemination need not represent new observations.

## Inventory

| Worksheet | Data rows | Field guide | Use |
| --- | ---: | --- | --- |
| [Stations](stations.csv) | 164 | [7 columns](stations-dictionary.csv) | Reported station IDs and handheld GPS coordinates in NAD83, decimal degrees. Station volcano may denote field project. |
| [Samples](samples.csv) | 528 | [7 columns](samples-dictionary.csv) | Field sample ID, station, laboratory key, source, material type and text. |
| [Layers](layers.csv) | 2,344 | [35 columns](layers-dictionary.csv) | Layer descriptions, order, measurements, material, contacts and attribution fields. |
| [EPMA](epma.csv) | 2,288 | [19 columns](epma-dictionary.csv) | Single-point glass analyses, normalized oxides and original totals. |
| [EPMA standards](epma-standards.csv) | 638 | [17 columns](epma-standards-dictionary.csv) | Single-point working standards, unnormalized concentrations. |
| [Analytical conditions](analytical-conditions.csv) | 17 | [60 columns](analytical-conditions-dictionary.csv) | Session settings and calibration materials. |

The [extraction script](../../../benchmarks/unalaska_holocene_sources.py) reads all six single-sheet workbooks and their six data dictionaries. It changes the file format to UTF-8 CSV, adding one first field `row` with the **native, one-based Excel row**, where row 1 was the header. Cells retain the stored numeric text, including date serials in the Excel 1900 date system, Boolean 1 or 0, case, whitespace and embedded line feeds. Empty and absent cells both become empty strings. Empty rows and workbook styling are omitted. **Use a CSV parser to read rows.** A line number can differ from both the data record number and the original row. See [checksums](extracts.sha256) and [tests](../../../tests/test_unalaska_holocene_sources.py).

No inferred joins, coordinate conversions, unit conversions or silent corrections enter the source tables. The script checks the original ZIP before parsing, rejects formulas and merged ranges and requires expected sheet names, dimensions of nonempty data and compatible simple string, numeric and Boolean values. The Standards workbook says `Group` and `Point`, whereas its dictionary says `GroupID` and `PointID`. The other five headers agree with their dictionaries.

## Reading cautions

* The report pp. 2–3 and Fig. 2 describe 109 sections. Layers has 103 records with station metadata and 102 distinct nonempty station IDs. Rows 485 and 490 repeat `12MKJFL009`. Native row 1398 is absent between sections. Row 1924 has a sentence in the section-name field, closely matching the description in row 1912 with a spelling change. Its own layer ID, order, description and associated sample remain separate. Do not infer new sites by counting header records or distinct raw section strings.
* Measurement directions depend on the field `stratlayer_order_start_at_top`. Layer thickness uses centimeters, meters, millimeters and one `cm` string. Distinguish `thickness_typical`, `thickness_min` and `thickness_max` from depths below the surface, sample portions and grain sizes in descriptions.
* Layers has 1,403 rows explicitly typed `tephra fall`. The **official** `tephra_name` and `eruption_name` fields are empty throughout. Only 305 of all 2,344 records give a `tephra_guess`. The dictionary calls this an unofficial field name for known or assumed tephras. A named unit may be represented by more than one layer and a measured layer may include mixed falls.
* The report pp. 3–4 describes 126 EPMA samples. The EPMA sheet has 128 distinct SampleID strings, 43 points with no ATNumber and 997 points with surrounding whitespace in ATNumber. Sample row 493 has an initial line feed in that field. Multiple analytical strings may refer to the same specimen. The 2016_1 and 2016_2 analytical methods are absent from the conditions and standards sheets. The 2023_3 and 2023_4 methods occur in Conditions without corresponding Standards rows. Retain the raw identifiers when evaluating linkage.
* Glass aliquots were selected after sieving and discarding the fraction finer than 63 µm. Reported oxide wt% values are normalized to 100 for glass but not working standards. Source inference must address selection, calibration and repeated spots. A thickness cannot be divided among populations in proportion to analytical row counts.

## Replay

All retained files can be checked offline from the repository root. Supply the original archive to regenerate the CSVs in memory and compare them byte for byte. The second command needs only the retained files. The third uses the project test environment. Add `--write` to the first command only to replace generated extracts with the same pinned edition.

```sh
python -S -m benchmarks.unalaska_holocene_sources --archive results/unalaska/rdf2026_012_strat-empa-data-makushin-volcano.zip
python -S -m benchmarks.unalaska_holocene_sources
python -m pytest -q tests/test_unalaska_holocene_sources.py
```

## Conditions of use

Credit the named authors and State of Alaska Department of Natural Resources, Division of Geological & Geophysical Surveys. Consult Use Constraints, Metadata Use Constraints and Distribution Liability in the original archive's `metadata/RDF2026-12.txt`. The State makes no express or implied warranties, including merchantability or fitness for a particular purpose, and disclaims liability for incidental, indirect, special, consequential or other damages. All formatting changes, checks, annotations, linkage proposals and interpretations in this project are the project's responsibility. No State or DGGS approval is implied. Data availability does not grant field access. The authors acknowledge specific land access permissions on p. 4.
