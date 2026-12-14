# Veniaminof descriptive archive

These extracts support a [field inventory](../../audits/veniaminof-holocene/README.md) of Holocene tephra at Veniaminof. No fitted eruption or field correlation is released here.

## Editions

The two original Alaska Division of Geological & Geophysical Surveys (DGGS) releases are publicly downloadable. The reproducible extraction uses only their ZIPs. The reports supply survey and analytical context.

| Reference | Publication, file and SHA-256 |
| --- | --- |
| Wallace, Cameron, Waythomas and Perreault (2020), [RDF 2020-17](https://doi.org/10.14509/30578) | [ZIP](https://dggs.alaska.gov/webpubs/data/rdf2020_017_veniaminof-whole-rock-geochemistry.zip) `1680d4246d22e8fc6705b91921bc60445e34a34162ab0ea105b864364de923e3` |
| Same release, pp. 1–4 | [Report](https://dggs.alaska.gov/webpubs/dggs/rdf/text/rdf2020_017.pdf) `1d80a058a994f94e05a9b902f78b99ac9589f6d861f4ddf237ffa1cdf9a1bf53` |
| Lubbers, Loewen, Wallace and Coombs (2024), [RDF 2023-26](https://doi.org/10.14509/31091) | [ZIP](https://dggs.alaska.gov/webpubs/data/rdf2023_026_comps-large-tephra-eruptions.zip) `c9269e4d9c0d02ba9a2402c4e84e20a2cbdaf2f2be61eeca696aaf1379fe9c07` |
| Same release, methods and references | [Report](https://dggs.alaska.gov/webpubs/dggs/rdf/text/rdf2023_026.pdf) `95125c33d19e9ec798dad0d0f73731f53ae4d6ad40f0eac2c0f7d3bb387c6ff6` |

## What changed

[Extracts](extracts.sha256) use UTF-8, comma delimiters and one-based **data records** excluding the CSV header. Field strings preserve whitespace, qualifiers, typographic errors and supplied dates. The script checks both source hashes, accepts blank unnamed separators only if empty in every row, and rejects repeated named headers or inconsistent widths.

* [specimens.csv](specimens.csv) selects 14 fields from all 61 rows of `data/rdf2020-17-veniaminof-tephra-geochem-data.csv`. The 12 descriptive columns include the sample type and selected material. Two chemistry columns give SiO₂ wt% normalized by the original total and the original analytical total, both whole-rock XRF. The geochemistry describes selected pumice or scoria. Preserve the distinction between that selection, a clast dimension and the thickness of a host bed.
* [references.csv](references.csv) selects the four records with Volcano equal to Veniaminof in `data/rdf2023-26_Samples.csv` and joins each to `data/rdf2023-26_Stations.csv` by exact station name and UID. Both row references and original field names are retained. A default coordinate flag remains visible.
* [analytic-identifiers.csv](analytic-identifiers.csv) takes the Veniaminof label, eruption and two laboratory identifiers from `data/rdf2023-26_EPMA.csv` and `data/rdf2023-26_Laser.csv`, with SiO₂ wt% for EPMA only. These are the released glass analyses. No comparison assumes a grain-level match to whole-rock material or between methods. Blank keys and absent register links remain unresolved. Laser columns 84 and 96 are empty throughout.

Handheld GPS positions were transcribed in field notebooks. The 2020 report p. 3 and metadata describe conversion from NAD27 to **NAD83**. Individual accuracies were not retained. The data headers are `Latitude` and `Longitude` despite the dictionary suffix `_nad83`. Record 58 says the original datum was unspecified and NAD83 assumed. The field campaigns ran from 2001 to 2016. The four 2001 and 2002 dates give January 1 and the data dictionary allows years alone. Treat them as year precision unless checked.

## Replay

Download both ZIPs with their original names into `results/veniaminof/originals`. The command below reads them without extracting paths to disk. Omit `--archives` to use the checked-in extracts. Only an explicit `--write` regenerates outputs. Source-level replay verifies the retained selections and the manual [review key](../../audits/veniaminof-holocene/review.csv) remains unchanged.

```sh
python -S -m benchmarks.veniaminof_2020_inventory --archives results/veniaminof/originals
```

## Attribution and conditions

Credit the publications above and the State of Alaska Department of Natural Resources, Division of Geological & Geophysical Surveys. Consult the original archive metadata for Use Constraints, Metadata Use Constraints and Distribution Liability. The State makes no express or implied warranties of suitability, merchantability or fitness and disclaims liability for incidental, indirect, special, consequential or other damages. All selections, joins, reviews, dimensional interpretations and derived tables are the responsibility of this project. No approval of these changes by the State or DGGS is implied.
