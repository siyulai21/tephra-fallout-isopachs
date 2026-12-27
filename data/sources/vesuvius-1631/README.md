# December 1631 field and map sources

[Field audit](../../audits/vesuvius-1631/README.md) · [All locality decisions](../../audits/vesuvius-1631/localities.csv) · [Case](../../../eruptions/vesuvius-1631/README.md)

## Field evidence

Mauro A. Di Vito, Ilaria Rucco, Sandro de Vita, Domenico M. Doronzo, Marina Bisson and Elena Zanella (2024), [Field data collected from pyroclastic and lahar deposits of the 472 AD (Pollena) and 1631 Vesuvius eruptions](https://doi.org/10.5281/zenodo.10814860), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use the [unchanged shared workbook and metadata](../vesuvius-pollena-472/README.md), [workbook rows](../../audits/vesuvius-pollena-472/workbook-rows.csv) and [checksums](../../audits/vesuvius-1631/provenance.json). We selected the 1631 columns I and J, transformed coordinates, converted inferred metres to cm, summed main fallout and late ash where reported and identified partial sections. See [the paper](https://doi.org/10.5194/se-15-405-2024), §§3.2 and 4.1, Figs. 6 and 10 and Appendix C.

Two additional thicknesses come from published sections. The data builder preserves their source IDs and qualifications. Papers remain with the publishers.

* [Niihori et al. (2007), p. 131, §4.5 and Appendix 4-6, p. 164](https://www.eri.u-tokyo.ac.jp/BERI/pdf/IHO82201.pdf#page=13). G3C-Af, North Wall, Somma Vesuviana. Inspected file SHA-256 `d3611e58c128d3fb692c02a6161d3bcf83791c37fe8da5c5f66f5c778742b1d9`. [Villa di Augusto, pinned place record](https://commons.wikimedia.org/w/index.php?title=Category:Villa_di_Augusto_(Somma_Vesuviana)&oldid=958134189) supplies an approximate excavation position.
* [d’Oliveira et al. (2026)](https://doi.org/10.1016/j.quascirev.2026.109873), §2.2 p. 4, Table 3 p. 8, Table B.2 p. 20 and D.1.1 p. 21. MONTI23-II, Lago Grande di Monticchio. Use the May 2023 [PANGAEA event](https://doi.org/10.1594/PANGAEA.989981) coordinates. The printed 40°55′47″ N, 15°36′21″ E agrees within a second. Keep the stated 6 m water depth separate from bed thickness.

The historical vent is uncertain. Use the same [GVP volcano location](https://volcano.si.edu/volcano.cfm?vn=211020) as the Pollena reconstruction, 40.821° N, 14.426° E.

## Lake position and terrain

The [archived observation atlas](https://github.com/siyulai21/tephra-fallout-isopachs/blob/76ca42d8c5deed89a99799d17d354f634a57b29f/eruptions/vesuvius-1631/observations/README.md) resolves Lago Grande locally. Within 15.57–15.65° E and 40.90–40.96° N, use the native 2021 [WorldCover](https://doi.org/10.5281/zenodo.7254221) class 80 for water, retaining GSHHG outside and where unclassified. Round GLO-30 posts to metres and sample bilinearly. [Cropped arrays](monticchio.npz) · [Original tile URLs and SHA-256](geography.json). With those two TIFFs in a local directory and GDAL available, run `python -m benchmarks.hunga_geography DIRECTORY --case vesuvius-1631` to compare all three arrays. The regional isopachs use the existing Vesuvius background.

At the unchanged event location both 2021 and [2020 WorldCover](https://doi.org/10.5281/zenodo.5571936) indicate water. The independent edition check used N39E015 v100, SHA-256 `326a5a344bbb328aa47e5a4bdbe2bd08cf7bd9558686d41d2abd442cc61745b8`. The nearest GLO-30 elevation of about 653 m differs from the archive's 705 m. Neither height enters the reconstruction. The terrain check addresses location only.

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. The derived masks use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Product manual §5](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PUM_V2.0.pdf#page=19).

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. Subsequent redistribution of the derived elevation arrays and imagery is subject to article 6 of the [GLO-30 licence](https://registry.opendata.aws/copernicus-dem/). [Regional terrain, licences and source records](../../../src/empirical_isopach/assets/relief/README.md).
