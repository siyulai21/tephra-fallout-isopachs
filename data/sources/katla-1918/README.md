# Katla 1918 · sources for a preservation audit

[Audit and findings](../../audits/katla-1918/README.md) · [Article tables](tables.csv) · [Map labels](figure-1.csv) · [Source checker](../../../benchmarks/iceland_katla_sources.py)

## 2019 field observations

Polly I.J. Thompson, Andrew J. Dugmore, Anthony J. Newton, Nick A. Cutler and Richard T. Streeter (2023), [The influence of burial rate on variability in tephra thickness and grain size distribution in Iceland](https://doi.org/10.1016/j.catena.2023.107025), *Catena* 225, 107025. © 2023 The Authors, published by Elsevier B.V. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data availability statement on p. 11 identifies the supplementary material as the source of the data. Sources checked 14 December 2026 UTC.

- [Published article, Newcastle University archive v1](https://doi.org/10.25405/ncl.34467840.v1), [PDF](https://ndownloader.figshare.com/files/70062498). The exact PDF SHA-256 is `96937dd9bb362cfaeef09f708fa5e01120261c76a968f5d50196c61812fb9577`. [tables.csv](tables.csv) joins Table 1 on p. 3, Table 2 on p. 5 and Tables 3–4 on p. 7 by site name. Site IDs K19-01 to K19-06 follow Table 1 row order. Columns count data rows below each header. Text and accents are normalized, degrees north and west remain positive, and approximate slopes retain their qualification. The mapping columns preserve the printed thickness and signed difference, including the printed +8. See the audit for the distinction between a named site coordinate and multiple exposures.
- [Supplement 2](https://ars.els-cdn.com/content/image/1-s2.0-S0341816223001169-mmc2.csv) → [exact CSV, gzip](k1918-mmc2.csv.gz), uncompressed SHA-256 `c02cc69f33018b785df9868d270dfbb96243ef977bb964ae88bdc730ea4d93c6`. Ten soil and layer measurements per section, section means and soil accumulation rates. Preserve both runs of the repeated labels 1–5. See [long-form readings](../../audits/katla-1918/readings.csv) for source cells.
- [Supplement 1](https://ars.els-cdn.com/content/image/1-s2.0-S0341816223001169-mmc1.csv) → [exact CSV, gzip](k1918-mmc1.csv.gz), uncompressed SHA-256 `48616387f39548de987a654d8ad15386c459528a55e1ea610e8699ab769fe78d`. The 588 records are grain-size bins for sites A through U. The measurements of grain size and the corresponding thickness observations describe the same field survey.
- [Figure 1 site region](figure-1-sites.png) is a lossless extraction of the six site symbols and labels, including the original relief and portions of the red isopachs. Thompson et al. credit the isopachs to [Larsen et al. (2021)](https://doi.org/10.33799/jokull2021.71.001) and relief to [Porter et al. (2018), ArcticDEM, 2 m, Harvard Dataverse](https://doi.org/10.7910/DVN/OHHUKH). The complete figure, scale and key are on [p. 3 of the PDF](https://ndownloader.figshare.com/files/70062498#page=3). These data support a check of the **names** on a map. Every site position used in the audit comes from Table 1.
- The native Figure 1 is the 8-bit RGB stream of object 40 on page 3, 2126 × 1390 pixels. The media and crop boxes coincide at 595.276 × 793.701 pt with zero rotation. The placed image spans (42.520, 55.394) to (552.756, 388.914) pt from the upper left. The full decoded RGB SHA-256 is `60405fb37d227e8a466f8faceb00e22d79fe96e4425d9bfdbc8c61e45071c083`. The kept region begins at integer pixel (1060, 40), extends to (2050, 720) exclusive and has RGB SHA-256 `670f2e3720b48c02533e9987b39c731870eef4cf11113968d0795205ba4f7317`. No interpolation, rendering, annotation or colour adjustment. The [map cross-check](figure-1.csv) gives visually selected windows and unmodified printed names. Full-image pixel centres have integer coordinates increasing right and down, starting at (0, 0). Subtract (1060, 40) to inspect these pixels in the retained region.

## Independent place names

[IS 50V Örnefni](https://gis.lmi.is/geoserver/ows?service=WFS&version=2.0.0&request=GetCapabilities) by [Náttúrufræðistofnun](https://www.natt.is/is/midlun/opin-gogn), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Seven selected features](is50v-selected.json) retain geometry, geographic names, feature types, IDs, UUIDs and update dates. We filtered out all other records and metadata, regrouped the fields by feature ID and preserved the original projected coordinates. This is a JSON subset in **ISN93 / Lambert 1993 (EPSG:3057)**, in metres. The features are names associated with terrain. They supply no surveyed tephra thickness or station positions.

The three original [WFS](https://gis.lmi.is/geoserver/ows) queries use version 2.0.0, GetFeature, output format `application/json`, bounding box `512000,356000,539000,377500,EPSG:3057` and response CRS `EPSG:3057`. All selected feature update dates are 10 December 2026. Acquisition timestamps below refer to 14 December 2026 UTC.

| Feature type | Response time | Full response SHA-256 |
| --- | --- | --- |
| `IS_50V:ornefni_punktar` | 03:42:47.380 | `b576889875e1ed9b26ad2840b79ba562f036b533caf5754a4701af294470a409` |
| `IS_50V:ornefni_linur` | 03:42:47.813 | `c3bb3cce7650496b3775f41a807bf0c209bb443b496e7faa8c533b54081b4320` |
| `IS_50V:ornefni_flakar` | 03:42:47.878 | `ce1636663746aacc97526a45857cbcf07093f7b6e89349795b0337b45700fa43` |

Live responses include a timestamp and may gain new data over time. The original responses and a second independent download both return the same selected records, SHA-256 `33cd912631cc3c8c7ee8ec947d7d0b59f06a90b7c5359938ced95cf69283d5f1`. Reproduction checks the selection exactly and warns for a differing complete WFS response.

## Other literature consulted

These files supply interpretation or a check against another account. The publication materials here do not include copies of the following documents.

| Source | Use | Source SHA-256 |
| --- | --- | --- |
| G. Larsen, M.H. Janebo and M.T. Gudmundsson (2021), [The explosive basaltic Katla eruption in 1918, south Iceland I](https://doi.org/10.33799/jokull2021.71.001), *Jökull* 71, pp. 9–10 | Contemporary accounts, Table 1 district ranges, Fig. 7 compaction, ≈20% volume assumption | `4dd9df4ff460aa8dd63748088f635ecd4b7357c0a6ea405b45f94b2597ebd901` |
| M.T. Gudmundsson et al. (2021), [The explosive, basaltic Katla eruption in 1918, south Iceland II](https://doi.org/10.33799/jokull2021.71.021), *Jökull* 71, pp. 22–23, Figs. 1, 5 and 6 | Scope of the compilation, field positions and reconstruction of deposition on ice | `1c4949a4229e7d79c2cee022adbeec6d5f58250db66893a02323055b04546c94` |
| Polly I.J. Thompson (2022), [Environmental controls on tephra layer morphology](https://doi.org/10.7488/era/3343), University of Edinburgh PhD, Table 4.1 and Fig. 4.1, pp. 52–53 | Earlier version of the same six-site survey | `318e2b75219ba969ce67d1b7d9e8f9b95bd019bae85523440d0da70d4f40a64d` |

## Reproduction

Run from the repository root. Analysis and tests are offline and use the ordinary project environment. The optional upstream check additionally uses PyMuPDF (the `fitz` module) and Pillow. Pass an empty working folder to fetch the article, both supplements and three WFS responses. With existing files, omit `--fetch`. Add `--write` to the source checker only to regenerate the two compressed supplements, place-name subset and original-pixel region after source verification. The table and label transcriptions are pinned manual inputs. Check them directly against the PDF.

```sh
python -m benchmarks.iceland_katla --verify
python -m pytest -q tests/test_iceland_katla.py
python benchmarks/iceland_katla_sources.py results/iceland/katla-originals --fetch
```

Omit `--verify` on the first command to regenerate the nine derived CSV files. Nothing in this audit registers a catalogue case or exports a fitting input.
