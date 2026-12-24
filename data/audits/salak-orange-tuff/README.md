# Orange Tuff of Salak, West Java

**102 mapped sections of the late Pleistocene Plinian fall.** The reconstruction uses 69 thickness readings, 29 minima and four upper limits from [Harpel et al. (2019), Fig. 5a](https://doi.org/10.1007/s00445-019-1292-y). The fieldwork covered 170 sites. The map does not identify every exposure or explain every missing thickness. Treat the positions and separation of close sites as provisional until the station register can be reconciled.

[Eruption and maps](../../../eruptions/salak-orange-tuff/README.md) · [Observation atlas](../../../eruptions/salak-orange-tuff/observations/README.md) · [Reported CSV](../../inputs/salak-orange-tuff-reported.csv) · [Fitting CSV](../../inputs/salak-orange-tuff-fitting.csv) · [Phase table](../../inputs/salak-orange-tuff-phases.csv) · [Provenance](provenance.json)

## One fall, several colours

Harpel et al., pp. 3–5 and 9, describe a mantle of moderately sorted tephra. Thin crystal-rich bands occur only in very thick sections. They record fluctuations in one sustained eruption. White and orange material can lie side by side or grade vertically into each other without changes in texture or mineralogy. The white base and pale zones around Fe/Mn concretions are consistent with leaching. The earlier two-deposit interpretation of Zaennudin (1988) and colleagues (1993) would split a single mapped unit without separate thickness measurements. Use `OT` for the entire Orange Tuff, `single_phase` once per exposure, including any white portion. No field value is a sum across symbols.

The authors measured the unit where unreworked, occasionally from a photograph with a scale. They found no associated density-current deposit even in valleys (p. 12). Exclude the older Loji sequence, debris avalanches, hydrothermal breccias, disturbed slope material and earlier composite tuff units with other lapilli beds. Thickness means preserved bulk fallout after weathering. No decompaction or density multiplier is applied.

The [eight radiocarbon dates](dates/README.md) explain why **34.3–17.2 cal ka BP** is a conditional age bracket. SK11-89 comes from underlying Loji deposits. The younger bound depends on the presumed order of the fall and avalanche and the age of the wood in the avalanche at burial. Old wood and the inverted soil ages make the younger limit uncertain. The two lake records give an even more tentative inference of emplacement before 19.6 cal ka BP.

## What survives at each section

The [ledger](marks/localities.csv), [coordinates](marks/positions.csv) and [numbered reading cards](visual/index.md) use the same IDs as the three inputs. A and B are local map keys. The original USGS sampling codes have no published crosswalk on the plate. The field dots in panel a carry the printed centimetre readings. Neither the curves nor panel b's 48 maximum-lithic inscriptions supply a thickness.

| Evidence | Decision |
|---|---|
| 69 positive unbounded readings | Record the measured OT bed. The primary field method rules out reworking but does not certify that both contacts survived. A site may be exposed by erosion (p. 4). Retain `unknown` for section coverage. |
| 29 readings marked `>` | Only a minimum is recorded at these exposures. Classify the recorded section as `partial` without assuming whether missing material is above or below. Use the printed endpoint once for fitting and score the exceedance separately. |
| A015, A021, A090, A096 | Retain `<100`, `<100`, `<53` and `<30` cm as ceilings. The paper does not say whether the field crew saw both contacts. Section coverage is `unknown`. |
| A001 and A004 | The historical squares approximate Cilebut and Bogor. Harpel et al. could not relocate the original observations. Keep the plotted 10 and 25 cm as a sensitivity test. The city reports span 15–30 cm and the authors identify a translation error in the 2–3 m account. |
| A005, A055 and A026 | `pr` at Bogor and the Banten border denotes presence alone. The printed zero has no stated meaning or detection threshold. These and the historical squares remain in the [five-site inventory](archive-sites.json), with no likelihood contribution. |
| A045 and A046 | Two labels share one resolvable centre. Retain `>230` once, which the alternative 300 cm also satisfies. A046 lacks a separate position. Test replacement and omission. |
| A061 and A062 | Keep both 500 cm marks provisionally. The elongated core and two corresponding lithic marks support separate positions about 95 m apart. Test deletion of either and both. See the [overprint review](marks/README.md#difficult-assignments) for these, A051 and A063. |

The resulting **73/102 unknown sections (71.6%)** reflect a specific gap in the source. Figure 2a shows a buried 40–50 cm bed 14 km WNW of Salak. No placed 40–50 cm mark matches that distance and direction. A003 is about 20 km away at 306°. A 14 km WNW ray only approximates the photograph, so test that interval separately. Figures 2b–c show the white unit and basal alteration. Figure 2f shows OT above the Loji unconformity. None supplies a field-dot ID. The estimated thickness of an entire conspicuous bed and the survival of its original upper surface are separate questions.

The [Table 4 soil check](marks/soils.csv) puts SK11-107 above and SK11-108 below OT at the same reported coordinates, 587 m from the nearest thickness dot, A051. They confirm a bracket there but give no bed depth. SK12-43 lies 34 m from A082, within the marker footprint. It documents the underlying paleosol only. Even a secure match would leave the top unresolved. The [Awibengkok logs](awibengkok/README.md) at BH-01, BH-02 and BH-03 resolve engineering units in a disturbed slope. Replaying the [five papers](../../sources/salak-orange-tuff/awibengkok/papers.csv) and terrain checks gives plotted intervals of 13.11, 2.23 and 5.07 m. None isolates primary fallout. The 5 m at the Garoek road cut is the width of a fault zone. A 13 m design maximum cannot be assigned to intact OT at the nearby 500 cm dots.

## Station maps

The [registration](registration/README.md) uses the underlying relief independently for each panel. The publisher PDF and extracted raster match the [source edition](../../sources/salak-orange-tuff/README.md). Replaying the registration with the original Copernicus tile reproduces the site positions. Panel a has about 31.8 m per pixel. The worst withheld terrain match is 69 m. A single 11–12 pixel dot covers about 350–380 m across. The decimal coordinates support replay. They do not imply GPS accuracy. With terrain registration, 32 distinct lithic marks have a thickness-panel partner within 75 m. The printed grids give none. Check the terrain positions against the screened graticule by moving the entire panel, including the vent.

Use the centre of the mapped southwest crater at 106.7282584° E, 6.7102770° S. The panel-b placement is 80 m away. Salak's silicic products and magnetite compositions, the coarse lithics and the lack of a comparable large crater at Cibeureum support Harpel et al.'s interpretation (pp. 9–11). The [older geothermal hypothesis](awibengkok/README.md#registering-the-earlier-source-hypothesis) is tested separately. The source was chosen before calculating volume.

[Modern relief and licence](terrain.json) · The overview uses 3″ sampling and the nine local frames use 1″ sampling from S07 E106. Regional locators use the packaged relief. GSHHG supplies the land mask. All 102 marks fall on land in the full-resolution mask. Elevations sampled at 3″ span 212–1,379 m. The topography provides geographic context and cannot reconstruct the late Pleistocene surface.

## Search on 24 December 2026 UTC

* **Original survey.** Followed the paper, [USGS release](https://doi.org/10.5066/F7SJ1JJF), DataCite and [Data.gov inventory](https://catalog.data.gov/dataset/isopach-lithic-isopleth-and-pyroxene-fe-ti-oxide-and-plagioclase-geochemistry-data-for-the). The USGS page points to the same DOI. ScienceBase item `59cadabee4b017cf3140959e`, its file service and the USGS XML metadata returned HTTP 403. Searches for the exact key, DOI, `SK11-107`, `SK11-108`, `SK12-43`, `Harpel Orange Tuff isopach isopleth`, institutional copies, Figshare, Zenodo and library holdings did not recover the station files. This is an access gap. The 108 inscriptions include two historical squares and one unplaced label. Do not infer how many of the 170 sites were measured from that difference.
* **Flanks and boreholes.** Searched `Gunung Salak tuf jingga`, `tuf oranye endapan jatuhan ketebalan`, `tufa batu apung Bogor Sukabumi`, `Awibengkok Cibeureum inti bor`, `Salak Loji` and `Gede Pangrango paleosol` in Indonesian and English. Checked the [five geothermal accounts](../../sources/salak-orange-tuff/awibengkok/README.md), including Awi 1 and 14. The proposed source, maximum pumice line, mixed road exposure and soil-design intervals do not provide another measured OT section. Searches for Mohr, `Buitenzorg`, `Tjileboet`, `oranje tuf` and `aschlaag` did not locate the historical pits. The 10 m regional maximum near Awibengkok on p. 8 has no station key.
* **Lakes, bogs and lowlands.** Followed `Rawa Danau`, `Situ Bayongbong`, `gambut`, `abu vulkanik`, `cekungan Bandung`, `lapisan tuf`, `Banten` and `West Java peat pollen LGM ash`. The intervals above the base of the two cores discussed on p. 14 have no secure macroscopic OT tie or detection threshold. Keep WK-5234, GrN-11791 and GrN-10522 as chronology evidence alone. The [Banten Tuff sequences](https://scholar.ui.ac.id/en/publications/new-insight-on-stratigraphy-and-lithofacies-of-banten-tuff-reveal/) belong to the Rawa Danau complex.
* **Marine archives.** Searched `Selat Sunda`, `Teluk Jakarta`, `Laut Jawa`, `tefra sedimen inti bor`, `Sunda Trench forearc ash layers`, `SO184`, `GeoB10042` and `GeoB10045`. [PANGAEA](https://doi.org/10.1594/PANGAEA.394410) identifies GeoB10042-1 but its linked description failed to load. Searches also returned Mentawai beds and the [Expeditions 353 and 362 data report](https://publications.iodp.org/proceedings/362/ERR/CHAPTERS/362_207.PDF) for more remote sites. No bed with a local thickness and defensible OT attribution emerged. No offshore station, absence or limit enters the fit.

The highest-value follow-up is the original field register with coordinates, measured thickness, qualifiers, cover and section notes. Reconcile it by physical exposure in both directions before replacing the map positions. A geochemically matched distal section or a located Figure 2 exposure would also justify a revision. Further repeats of the same regional mapping cannot recover those fields.


## Reproduce

Use a disposable checkout with the project dependencies. The [source archive](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) restores the original plate and the numbered overlay for the visual check. Keep the extracted files outside the commit.

```sh
mkdir -p /tmp/salak-archive
gh release download v0-data-sources-archive --pattern 'heavy-data-sources-archive-*.tar.gz' --dir /tmp/salak-archive
for part in /tmp/salak-archive/heavy-data-sources-archive-*.tar.gz
do
    tar -xzf "$part"
done
python -m benchmarks.minimum_fit_inputs --direct-sections salak-orange-tuff
python -m pytest -q tests/test_minimum_fitting.py -k salak
python -m benchmarks.principal_input_figures salak-orange-tuff --verify
python -m benchmarks.pacific_salak_registration --verify
python -m benchmarks.pacific_salak_marks --verify
python -m benchmarks.pacific_salak_visual --verify
python -m benchmarks.pacific_salak_dates --verify
python -m benchmarks.pacific_salak_awibengkok --verify
python -m pytest -q tests/test_pacific_salak_*.py
```

For the independent elevation model and source PDF follow the [registration instructions](registration/README.md#reproduce). The [chronology](dates/README.md) gives full recalibration instructions with hashes for the four curve versions. Preserve original pixels and depth relations when checking additional sources.
