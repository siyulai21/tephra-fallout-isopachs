# Provenance of the Iceland preservation controls

[Interpretation and exclusions](../../audits/grimsvotn-2011/README.md) · [Original filenames, persistent IDs, public retrieval URLs and SHA-256](inventory.json)

The source set covers the 2011 Grímsvötn layer and comparison beds from the same studies. These are preservation surveys. The observations do not enter an eruption fit. Files were checked on 14 December 2026 UTC. The source manifest covers the 18 files needed for the data replay. The article locators and additional hashes below identify the papers used for interpretation and the figure check.

## Credits and reuse

- Polly Thompson (2021), [*Variations in tephra stratigraphy created by small-scale surface features in sub-polar landscapes – Dataset from paper*](https://doi.org/10.7488/ds/3104), Edinburgh DataShare. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [archived licence text](https://datashare.ed.ac.uk/bitstreams/d1175bdc-5e06-426a-b91b-3fc0e10ea83e/download). Five workbooks, three CSVs and their supporting description are identified individually in the manifest. Other grain-size outputs at this DOI are outside the thickness ledger.
- Conner A. G. Morison and Richard T. Streeter (2022), [*The influence of vegetation cover on the grain-size distributions and thicknesses of two Icelandic tephra layers*, 2019](https://doi.org/10.7488/ds/3452), Edinburgh DataShare. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [archived licence text](https://datashare.ed.ac.uk/bitstreams/6d30afa6-6eaa-40b9-ad41-f6b4b95dc69b/download). Both data CSVs are included. The accompanying metadata define layer thickness as vertical, in millimetres.
- [Figure 4](boreas-figure-4.jpg), © 2021 Polly I. J. Thompson, Andrew J. Dugmore, Anthony J. Newton, Richard T. Streeter and Nick A. Cutler. *Boreas*, [doi:10.1111/bor.12557](https://doi.org/10.1111/bor.12557), John Wiley & Sons on behalf of The Boreas Collegium. Reproduced as the unmodified native image under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), also recorded at [Newcastle University archive v1](https://doi.org/10.25405/ncl.34432173.v1). The numerical image readings and conclusions are our own.

The CC BY source records retain the licences linked above. Changes consist of transcribing worksheet cells with their addresses, lossless compression, and producing the annotated audit tables. The publishers and researchers have not reviewed or endorsed this audit.

### Files retained

[worksheet-values.csv.gz](worksheet-values.csv.gz) has 1,134 rows including six worksheet headings, plus a file header. The first three columns identify the workbook, sheet and one-based row, followed by cell values A–C. Missing cells stay empty. Shared strings were resolved and numeric cell text retained, without interpreting units, rounding or filling sequences. Every cell containing a value in these five workbooks is in A–C. No formula was evaluated. The transfer omits Office properties, personal paths, formatting and other document machinery. SHA-256 of the uncompressed CSV is `1b349e7e21148db3cc119fcc2d64dd84f2d7a8c193de35e857d3f4a3e2fb35ae`.

| Key | Archived file | Content |
|---|---|---|
| GC1 | G2011 Control 1.xlsx | 400 offsets and readings |
| GC2 | G2011 Control 2.xlsx | 200 G2011 readings on Sheet1, 45 K1918 entries on Sheet2 |
| GC3 | G2011 Control 3.xlsx | 120 G2011 readings |
| HC | H1947 Control.xlsx | 320 entries for one transect |
| GC | G2011 Site C raw thickness.xlsx | 43 pairs of crest and hollow **means** |

The compressed [grain and thickness join](GC-grain.csv.gz), [numbered median grains](GC-median.csv.gz), [ambiguous mean column](GC-mean-label.csv.gz), [Morison metrics](morison-metrics.csv.gz) and [Morison size bins](morison-bins.csv.gz) each expand to the exact source bytes in the manifest. The additional source documents, licence files and publisher supplements are verified at retrieval. The publisher tables from Dugmore et al. are read locally. Their raw values and detailed local ledger are excluded from the repository.

## Independent reading and page references

| Source and use | SHA-256 of the edition inspected |
|---|---|
| Thompson et al., [*Variations in tephra stratigraphy created by small-scale surface features in sub-polar landscapes*](https://ndownloader.figshare.com/files/70319454), early online paper pp. 3–7. Table 1, site plans, methods and control sets. Figure 4 is PDF page 7, image xref 49, 1,383 × 1,611 pixels, 8-bit grayscale JPEG. | `f7311045c084e5987316c288388281b5ba96d391ad4175a5f0525b98544dc2b7` |
| Same figure, raw compressed stream only. No raster resampling or embedded page caption. | `e78f72027e82cca2223295949c38fa7bc089128a8cae6c2a68b038b041bd6cec` |
| Polly I. J. Thompson, [*Environmental controls on tephra layer morphology*](https://doi.org/10.7488/era/3343), PhD thesis, University of Edinburgh, 2022. Chapter 5 and Appendix B, Supplementary Material 1 on printed p. 261, for dates, coordinates, survey aliases and selection. | `318e2b75219ba969ce67d1b7d9e8f9b95bd019bae85523440d0da70d4f40a64d` |
| Cutler, Bailey, Hickson, Streeter and Dugmore (2016), [*Vegetation structure influences the retention of airfall tephra in a sub-Arctic landscape*](https://doi.org/10.1177/0309133316650618), *Progress in Physical Geography* 40, 661–675. [Accepted manuscript](https://www.pure.ed.ac.uk/ws/files/25701419/25684553._AAM._Cutler_et_al_2016_accepted.pdf) lines 165–172, 203–207, 262–270, 350–356, 425–429, Tables 1–2 and Fig. 6. | `51f0700c2fbbff17b409a9ccf76669b0716a86c4614343439f8d3db1db106de8` |
| Cutler, Shears, Streeter and Dugmore (2016), [*Impact of small-scale vegetation structure on tephra layer preservation*](https://doi.org/10.1038/srep37260), *Scientific Reports* 6, 37260. Fossdalur survey and methods. | `95765cffce92e522e2ea1c39dc43837d5f68b156440bf030244d61eb89fbb8cd` |
| Dugmore, Streeter and Cutler (2018), [*The role of vegetation cover and slope angle in tephra layer preservation and implications for Quaternary tephrostratigraphy*](https://doi.org/10.1016/j.palaeo.2017.10.002), *Palaeogeography, Palaeoclimatology, Palaeoecology*. [Accepted manuscript](https://hdl.handle.net/10023/16194), §§2.1–2.5, 3.1–3.5, Tables 2–4, Figs. 5–6. See the inventory for S1–S4. | `c3f4657450a8ff472e4bc2c2f8e4e831110b68705f0f7587059b5f0899a949d2` |
| Morison and Streeter (2022), [*The influence of vegetation cover on the grain-size distributions and thicknesses of two Icelandic tephra layers*](https://doi.org/10.30909/vol.05.02.227248), *Volcanica* 5, 227–248. [Article](https://www.jvolcanica.org/ojs/index.php/volcanica/article/download/117/182), §§2.1–2.2, Tables 1–3, Figs. 2–3. | `de37bb49cb7541a9ec640be1b8cd0cd4ae6519bb17cd5e1b01c249a52e3029eb` |

## Replay

Use the repository Python environment from its root. Offline checks use the retained data only.

```sh
python -m benchmarks.iceland_controls --verify
python -m benchmarks.iceland_control_boxes --verify
python -m pytest -q tests/test_iceland_controls.py
```

For original-file and slope verification use a local cache outside Git. `--fetch` retrieves missing public files and checks every digest. Omit it for an existing cache. `--write` additionally regenerates the compressed data. The optional `--local-ledger` creates `dugmore-local-ledger.csv` in the cache, retaining start and end coordinates as strings, plot means, reported SDs, slope angles and class codes.

```sh
cache=$(mktemp -d)
python -m benchmarks.iceland_control_sources "$cache" --fetch
python -m benchmarks.iceland_slopes "$cache" --local-ledger --verify
```

To check the figure against the article, use Python with PyMuPDF installed. This step verifies the PDF and figure without importing the geographic or regression routines. Omit `--verify` here to extract the exact native JPEG. Omitting `--verify` on the other analysis commands regenerates their CSVs.

```sh
curl --fail --location https://ndownloader.figshare.com/files/70319454 --output "$cache/boreas.pdf"
python -m benchmarks.iceland_control_boxes --pdf "$cache/boreas.pdf" --verify
```

Implementation links cover [source extraction](../../../benchmarks/iceland_control_sources.py), [worksheet and site analysis](../../../benchmarks/iceland_controls.py), [figure readings](../../../benchmarks/iceland_control_boxes.py) and [terrain analysis](../../../benchmarks/iceland_slopes.py). The [exploratory design](../../audits/grimsvotn-2011/DESIGN.md) is digest-checked as part of the two main analyses.
