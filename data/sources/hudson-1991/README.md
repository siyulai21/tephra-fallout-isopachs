# Cerro Hudson source inventory

The [audit](../../audits/hudson-1991/README.md) explains how these records support phase II, 12–15 August 1991. [Download manifest](downloads.csv) lists the upstream documents and SHA-256 digests as retrieved on 12 December 2026. The [replay receipt](../../audits/hudson-1991/provenance.json) fingerprints every local data file. Local images preserve published evidence for checking individual readings. Original rights and attributions apply.

## Original measurements in January 2020

I. T. Lawson, N. Cutler and W. Hiles (2024), [Variable preservation of the 1991 Hudson tephra in small lakes and on land, University of St Andrews](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These are the original file bytes. The two field tables give geographic coordinates, dates, identifying codes, local conditions and individual thicknesses in mm. The [ledger](../../audits/hudson-1991/localities.csv) records our interpretation.

| Archived file | St Andrews file | Scope |
|---|---|---|
| [Terrestrial measurements](terrestrial_measurements.csv) | [308151169](https://research-portal.st-andrews.ac.uk/p/file/document/308151169/terrestrial_measurements.csv) | 73 sections |
| [Lake core measurements](lake_core_measurements.csv) | [300147972](https://research-portal.st-andrews.ac.uk/p/file/document/300147972/lake_core_measurements.csv) | 40 named cores or attempts |
| [Northern grain sizes](GSDnorth.csv) | [300147966](https://research-portal.st-andrews.ac.uk/p/file/document/300147966/GSDnorth.csv) | 13 samples |
| [Southern grain sizes](GSDsouth.csv) | [300147968](https://research-portal.st-andrews.ac.uk/p/file/document/300147968/GSDsouth.csv) | 8 samples |
| [Laguna Magdalena depth](laguna_magdalena_depth.csv) | [300147970](https://research-portal.st-andrews.ac.uk/p/file/document/300147970/laguna_magdalena_depth.csv) | Sonar transect |
| [Investigator key](Readme.txt) | [300147974](https://research-portal.st-andrews.ac.uk/p/file/document/300147974/Readme.txt) | Names and units |

File [300147976](https://research-portal.st-andrews.ac.uk/p/file/document/300147976/terrestrial_measurements.csv) has a terrestrial filename but is byte-identical to 300147972. It contributes no additional measurements. Both have SHA-256 `065c25b49c7d3842880420cbe9bc1be6cacfd6023bb4a2a7037bcf9c2750b00a`.

R. T. Streeter et al. (2024), [Frontiers in Earth Science 12, 1433960](https://doi.org/10.3389/feart.2024.1433960), CC BY 4.0. [Table 2](Streeter-T2.csv) retains printed core codes alongside field aliases, thickness, mass loading, organic fraction and bulk density. [Figure 1](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) reproduces the Banks and Iven August survey in panel B. [Symbol picks](Streeter-F1b.csv) and [controls](Streeter-controls.csv) use the embedded 1982 × 2181 image. [Annotated evidence](../../audits/hudson-1991/figures/README.md) adds numbers, pointers and crops.

## Field, section and core registers

* J. A. Naranjo, H. Moreno and N. G. Banks (1993), [La erupción del volcán Hudson en 1991, Boletín 44](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896). [Table 2, printed p. 22](Naranjo-T2.png) and [transcript](Naranjo-T2.csv). Preserve decimal commas and the separate maximum particle column. The CIREN metadata says Región IX. The title page and settlements identify Aisén, Región XI.
* The [GeoNames country files](https://download.geonames.org/export/dump/) supply named locality proxies under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our extract retains stable IDs, name, feature and coordinate. Puerto Cristal uses the historical mining camp [Wikidata Q16489963, revision 2311044916](https://www.wikidata.org/w/index.php?title=Q16489963&oldid=2311044916) instead of the mine coordinate. [Chilean heritage record](https://www.monumentos.gob.cl/monumentos/monumentos-historicos/campamento-minero-puerto-cristal).
* D. J. Kratzmann (2009), [URI dissertation](https://doi.org/10.23860/diss-2317). [Appendix A p. 174](Kratzmann-A174.png) and [p. 175](Kratzmann-A175.png) list 71 locations. [Table 1.S1 p. 40](Kratzmann-S40.png) and [p. 41](Kratzmann-S41.png) resolve the 2005 phase labels. [Transcription](Kratzmann-locations.csv) retains Appendix dates and sample codes. The original key identifies n/a as not applicable in A, a dash as not sampled, and all samples as prefixed HUD in 1.S1. [Figure 3.10, p. 169](Kratzmann-F310.png) is the second section reading.
* D. J. Kratzmann et al. (2010), [Journal of Volcanology and Geothermal Research 190, 337–352](https://doi.org/10.1016/j.jvolgeores.2009.11.021), [CONICET](https://ri.conicet.gov.ar/handle/11336/68795). [Figure 10 p. 348](Kratzmann-F10.jpg) and [paired log picks](Kratzmann-F10.csv). The journal raster is 1888 × 1266. The thesis raster is 2484 × 3215. Only the latter is rotated 90 degrees clockwise for reading.
* N. Fagel et al. (2021), [Quaternary Science Reviews 269, 107134](https://doi.org/10.1016/j.quascirev.2021.107134). [Core LJe14B, §3.1 and Figs. 2–4](Fagel-E1.csv). Depth is below the sediment surface.
* H. M. Craig (2015), [Agricultural vulnerability to tephra fall impacts](https://doi.org/10.26021/6184), [Appendix B.2](Craig-B2.csv). The extract includes the complete Hudson farm block, fields used in the audit. T. Wilson et al. (2012), [Journal of Applied Volcanology 1, 2](https://doi.org/10.1186/2191-5040-1-2), [Table 2](Wilson-T2.csv). The roof reports combine snow and ash.
* [Contemporaneous reports and aliases](related-reports.csv) cover radio updates, regional estimates, transported deposits and the named Argentine endpoints in the [Smithsonian Global Volcanism Program reports](https://volcano.si.edu/volcano.cfm?vn=358057&vtab=Reports), BGVN 16(8–9), and Boletín 44. The ledger explains which reports share a locality and why a distribution-wide range provides no local endpoint.

## Source image extraction

The original PDF streams are the upstream records in [downloads.csv](downloads.csv). Reproduce the working plates with Poppler. The article figures and thesis pages are native image streams, with no rendering interpolation. Numbers denote 1-based PDF pages. Keep the sole image returned for each single-page command and the two successive images for each table.

```sh
pdfimages -f 3 -l 3 -png article.pdf streeter
pdfimages -f 12 -l 12 -j coCONICET_Digital_Nro.cb5fc87b-3fbc-4f62-ae1c-a1d4ce5e2cee_X.pdf kratz2010
pdfimages -f 186 -l 186 -png thesis.pdf kratzmann
pdfimages -f 57 -l 58 -png thesis.pdf table1
pdfimages -f 191 -l 192 -png thesis.pdf table
pdftoppm -f 23 -l 23 -scale-to 1700 -singlefile -png chilee35NARANJOETAL1993-Boletin44ErupcinHudson1.pdf pt23
```

The Naranjo table check is the unrotated crop of `pt23.png` from (50, 205) up to (1060, 710), with the right and bottom edges excluded. The image of the page number confirms 22 where the OCR reads 21.

## Argentine observations

[Streeter, Cutler and Lawson, 11 March 2020, p. 12](https://presentations.copernicus.org/EGU21/EGU21-209_presentation.pdf#page=12) supplies [Fig. 8](Streeter-2020-F8.jpg). The source PDF SHA-256 is `5676b68e0515867713bfe2546339b3c9d8c0e3aae5afadb166078308fa96a95c`. Use `pdfimages -j -f 12 -l 12 report.pdf field` to recover object 87, a 1378 × 628 JPEG. [Symbols](Streeter-2020-F8.csv) · [Controls](Argentina-controls.csv) · [Additional field reports](Argentina-records.csv) · [Original citations, decisions and visual checks](../../audits/hudson-1991/argentina/README.md). The [replay receipt](../../audits/hudson-1991/provenance.json) includes the additional files.

[Craig et al. (2016), Table 8, printed p. 14](https://link.springer.com/content/pdf/10.1186/s13617-016-0046-1.pdf#page=14), SHA-256 `3623a20febdf62189f9a653e2331297a85a2bfa9f1e862f521e9f0cc4590bf19`. Read both Hudson columns together. The [town crosswalk](../../audits/hudson-1991/argentina/README.md) compares the ashfall range with the separately reported cleanup and electricity values. The table and thesis repeat the same comparison.
