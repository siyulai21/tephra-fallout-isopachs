# Northeast of Hudson, 8–9 August 1991

For the revised meadow flags and their effect on the fits, see [the southern field sheets](PHASES.md#southern-field-sheets). The counts and fits below describe the northeast addition before the meadow review.

**H91-NE93 adds a 10 cm Phase I lapilli bed.** The authors place it a little over 10 km northeast of Hudson. The [earlier review](PHASES.md#the-northern-fall-and-the-august-chronology) left this reading out because the exact exposure was unknown. The field report gives both a sector and a distance for the layer itself. Use one approximate position and treat 10 cm as a conditional minimum on the entire eruption. Its position is more uncertain than the precision of the plotted coordinates suggests.

[Source reading](fissure.csv) · [Reported survey](../../inputs/hudson-1991-fissure-reported.csv) · [Fitting input](../../inputs/hudson-1991-fissure-fitting.csv) · [Phase table](../../inputs/hudson-1991-phases.csv) · [Hashes](fissure-provenance.json) · [Reconstruction](../../../eruptions/hudson-1991/README.md)

## Which deposit was measured?

[Naranjo, Moreno & Banks (1993), Boletín 44](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896), printed [p. 30](https://bibliotecadigital.ciren.cl/server/api/core/bitstreams/19af41bd-5eca-4722-9635-959f6b53d06e/content#page=31), describes the first eruption. In the last paragraph of *Distribución*, after the Chacabuco and Aisén readings, the authors give **10 cm** as the thickness of the lapilli layer. The sentence places the layer *a poco más de 10 km al noreste del volcán*. The 10 km measures horizontal distance. The 10 cm measures bed thickness. The report introduces the second eruption immediately after the first eruption's volume estimate. The scan and text agree.

* **Attribution.** The field team distinguishes the dispersed lapilli and ash from ballistic material around the western fissure and scoria flows extending about 3 km east into the caldera (pp. 6, 8 and 30, Fig. 2). This northeast site lies beyond that zone. The preceding description of bombs up to 7 cm across places those clasts north-northwest. [Banks's contemporary account](https://doi.org/10.5479/si.GVP.BGVN199108-358057) likewise distinguishes the northern basaltic fall from the much thicker southeast deposit in snow. The >2.5 m account with large bombs at 10 km, [H91-R05](../../sources/hudson-1991/related-reports.csv), concerns August 12–15 and has no exact bearing.
* **Identity.** Fig. 23 on p. 31 depicts basaltic lapilli about 10 km north of Hudson, with no measured depth or explicit link to the northeast exposure. It supplies a location alternative only. Fig. 24 shows contours. No station was located by matching a thickness to those contours. The closest of the [79 unfitted sites](archive-magdalena.json) is H91-KL-16 at 17.22 km from the proxy. The nearest prior fitted site, [H91-DB93](IBANEZ.md), lies 29.79 km away. The other Phase I stations H91-PC and H91-PA are 40.52 and 49.23 km away.
* **Coverage.** Keep the stated thickness of the layer as measured, with certain attribution to I. The description gives neither a stack through 15 August nor any separate fine-ash thickness. Mark the section partial. The bed supplies one 10 cm lower limit to the survey and one point at that minimum in the fit. The date of inspection, substrate, contacts and effects of rain, snow and local drift are unspecified. Loss might reduce the preserved bed. Local accumulation could invalidate the minimum. Omission tests the entire observation.

All numerical decisions from the [prior edition](ibanez-provenance.json) stand. The new register has 156 rows at 139 sections, 97 complete and 42 partial. Excluding the five superseded reports of 13 August gives 134 sites with 100 measurements, five intervals and 29 minima. The southeast and northeast proxy readings refer to different places and different falls.

## Position and sensitivity design

On p. 6 the authors give 45.90° S, 72.96° W as the position of Hudson and describe straight-line distances. [Naranjo (1991), first page](https://www.andeangeology.cl/index.php/revista1/article/download/V18n2-a09/2699) repeats the coordinates. For *noreste* take the compass bearing 045°. Interpret *a poco más de 10 km* as 11 km for plotting. The WGS84 direct geodesic gives 72.859895° W, 45.829976° S. Rounding to three decimals gives a location 11.55 km at 47.71° from the fixed catalogue vent (72.97° W, 45.90° S). The fissure extended several kilometres along the western rim. The source's volcano position remains the origin of the distance calculation.

Test omission, a change of radius alone, the two edges of a 45° compass sector and the northern photograph alternative. The 10 km positions approximate a limiting distance. These scenarios describe assumptions and carry no probability weights. The field report gives no upper bound on distance. Offsets are WGS84 distances from the rounded adopted proxy.

| Assumption | Longitude | Latitude | Offset, km | Elevation, m | Cover in 2020 and 2021 |
|---|---:|---:|---:|---:|---|
| 11 km NE | −72.860 | −45.830 | — | 604 | Trees |
| 10 km NE | −72.869 | −45.836 | 0.97 | 651 | Trees |
| 12 km NE | −72.851 | −45.824 | 0.97 | 579 | Trees |
| 10 km NNE | −72.911 | −45.817 | 4.22 | 1,055 | Bare or sparse |
| 12 km ENE | −72.817 | −45.859 | 4.64 | 1,049 | Snow or ice |
| 10 km N | −72.960 | −45.810 | 8.08 | 1,048 | Grassland |

Modern terrain confirms that the radial alternatives sample different settings. It cannot identify the 1991 surface. Elevations use [Terrarium 10/304/658](https://s3.amazonaws.com/elevation-tiles-prod/terrarium/10/304/658.png) and [659](https://s3.amazonaws.com/elevation-tiles-prod/terrarium/10/304/659.png) at the containing Web Mercator pixel, 256 × red + green + blue / 256 − 32768. Sample the containing pixels of S48W075 at the listed coordinates with GDAL `gdallocationinfo -wgs84 -valonly`. The [2020 v100](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_S48W075_Map.tif) and [2021 v200](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_S48W075_Map.tif) classes are 10, 10, 10, 60, 70 and 30 in table order. Contains modified Copernicus Sentinel data (2020, 2021) processed by ESA WorldCover consortium. © ESA WorldCover project [2020](https://doi.org/10.5281/zenodo.5571936) and [2021](https://doi.org/10.5281/zenodo.7254221), CC BY 4.0.

## How much does the location matter?

On the survey alone, exploratory Steered Phase Shapes refits give **4.07307 km³** with NE93 and **3.81889 km³** without it, an increase of 6.7%. Moving the point changes the estimate by at most 2.1% of the retained value in these trials. The fit is more sensitive to including a proximal northern constraint than to the precise position within the tested sector.

| Alternative | Bulk estimate, km³ |
|---|---:|
| 10 km NE | 4.01965 |
| 12 km NE | 4.15600 |
| 10 km NNE | 4.07566 |
| 12 km ENE | 3.98777 |
| 10 km N | 4.07421 |

Each refit uses 1,440 angles and 385 radial samples with the segmented estimate anchored at 2 cm. These survey diagnostics include partial sections at their minima. See the [case review](../../../eruptions/hudson-1991/README.md) for the principal reconstruction and holdout performance.

## Source checks on 28 December 2026 UTC

* Reopened the [historical ledger](localities.csv), [earlier exclusions](SEARCH.md), the searchable text of the 34-page CIREN file through Fig. 27, the 1991 field notice and the Smithsonian [July](https://doi.org/10.5479/si.GVP.BGVN199107-358057), [August](https://doi.org/10.5479/si.GVP.BGVN199108-358057), [September](https://doi.org/10.5479/si.GVP.BGVN199109-358057) and [October](https://doi.org/10.5479/si.GVP.BGVN199110-358057) reports. Checked printed pp. 6, 8 and 30–31 visually. The [hashes](fissure-provenance.json) identify the exact scan and terrain tiles. The 7 mm at Chacabuco and 5 mm at Aisén repeat the existing accounts. Santa Cruz's 0.1–11 cm range and much deeper drifts lack individual station ties. The cover of the northeast section and the sampling date remain unknown.
* Searched [CIREN](https://bibliotecadigital.ciren.cl/), CONICET Digital and Universidad de Concepción for `cenizas Hudson` and `Hudson 1991`, and CIREN for `cenizas Cerro Castillo` and `espesor cenizas volcánicas 1991`. [Stolpe, p. 71](https://bibliotecadigital.ciren.cl/handle/20.500.13082/33123) reports recent 1991 surface ash up to 50 cm in the Río Cajón–Cerro Castillo sector. Queries for `Cajón Cofré Aysén`, `Stolpe` and `Río Cajón Cerro Castillo` yielded no tie to an individual soil profile. [Reise & Venegas, p. 73](https://bibliotecadigital.ciren.cl/handle/20.500.13082/25307) describe Cuesta del Diablo in 1973. [The hazard study](https://bibliotecadigital.ciren.cl/handle/20.500.13082/16751) refers to a simulation of Hudson and maps other volcanoes. None supplies another 1991 thickness.
* Crossref and DataCite searches included `Hudson volcano northern basaltic eruption 1991 tephra` and `Hudson 1991 lapilli erupción tefra Desplayado`. Results included the [Kratzmann thesis](https://doi.org/10.23860/diss-2317) and the [southern lake and land survey](https://doi.org/10.5194/egusphere-egu21-209). The [Scasso et al.](https://doi.org/10.1007/BF00304107) publisher PDF, SERNAGEOMIN, SEGEMAR and USGS publication searches were unavailable or returned errors. A supplementary paper search yielded no missing field register. A field station or a map bearing from the Banks and Iven mission or Naranjo's photographs would supersede the northeast proxy. For the southeast fall, the unrecovered Fig. 28 and Argentine station list remain higher priorities than additional regional summaries.

Only source facts, citations and derived positions are included. The third-party scans and terrain grids remain with their providers.
