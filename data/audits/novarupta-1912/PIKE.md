# Novarupta ash at Pike Lake

**SWAN-PIKE** adds one **6.5 cm** observation to the [83-station survey](SWAN.md). The [revised survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/novarupta-1912-pike-reported.csv) now has 84 stations. The [phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/novarupta-1912-phases.csv) has 168 observations at 109 physical sections.

## Identifying the bed

[Wells et al. (2021), NPS/KATM/NRR 2021/2298](https://doi.org/10.36967/nrr-2287466), Appendix O and Table O1, pp. 375–376, explicitly match soil plot `katm_osprey_02_2017` to long-term plot `KATM_2015_01_S009`. The profile description assigns the pale brown massive C horizon to Novarupta. It lies below organic Oi and Oe and above buried organic Oab1. Horizons 2–4 show very abrupt, smooth contacts. Use horizon 3 from **15.0 to 21.5 cm** once. The deeper ashy horizons beneath Oab1 belong to older material.

Appendix C, p. 148, lists the same plot and horizon 3 with 88% glass. The laboratory depth is 15–22 cm in that integer table. Preserve the field contacts in Table O1. The laboratory interval and glass fraction do not supply additional thicknesses.

The two organic contacts, discrete mineral bed and absence of a described break in the ash support a complete preserved local section. The authors describe peat mounds and redox concentrations, so uneven accumulation, compaction or local disturbance remain possible. Retain the field thickness without a bulk correction. The survey covers June 1912 Episodes I–III. This soil gives no subdivision or proof that every episode reached the site. Record a single `undifferentiated_distal` measurement with unknown phase attribution.

## Locating the soil profile · 27 December 2026 UTC

The [earlier vegetation register](https://irma.nps.gov/DataStore/DownloadFile/744150?Reference=2315057) gives three plots called Pike Lake and no coordinates. A search of [GNIS Alaska](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_AK_Text.zip) for “Pike Lake”, “Pike Lakes” and “Osprey” gave no direct plot tie. The Lake and Peninsula features 1407957, 1407958 and 1407960 do not identify this station.

The earlier register links to a new [NPS data package, Hannam et al. (2026)](https://doi.org/10.57830/2316909). Of 193 rows in [SWAN_Veg_Plot.csv](https://irma.nps.gov/DataStore/DownloadFile/755948?Reference=2316909), the exact identifier occurs once at line 63, `plot_PrimaryKey` **184**. Its NAD83 pair (EPSG 4269) is **58.999359° N, 155.741665° W**. The elevation of 177.033 m, east aspect, 8° slope and stream-terrace setting agree with the prior key. The other Pike Lake plots S015 and S039 lie 4.21 and 7.79 km away. The nearest earlier accepted station, Coville, is 24.23 km away. Keys 11 and 18 confirm the existing Naknek and Hammersly positions to within a metre. Count none of these again.

Wells et al., p. 30, placed soil plot centres at least 10 m southwest of the southwest monitoring plot corner on similar landforms with similar vegetation. Use the published monitoring position as a **proxy**. The exact offset of the soil pit is unknown. The datum difference is small at this scale. The extra decimal digits in the output reproduce the source convention.

The [field crosswalk](pike.csv) preserves the IDs, logged contacts and position. The NPS data package is CC0. Retain only derived field facts and public citations in the repository. The [Wells field report](https://irma.nps.gov/DataStore/FileSource/Get/2287466?filename=WellsA_etal_2021_KATM_els_soils_NRR_final.pdf) has SHA-256 `1ad9a8848ca81aacaba83733c06cad199cc4e0b4cefa2514370f185c4f5720ba`. The 2026 plot CSV has SHA-256 `9835a0bef8675240775711c27a9c04eab33fa2fdfc383de6d3b7d5ac4bed3012`. The earlier ZIP has SHA-256 `2f5dda8ffe638a29c7f08561b4b4eaebd7b7d4e564cb2f35ecb251577ea8c623`.

Rechecking the other five profiles in Appendices J–N leaves the [earlier decisions](SWAN.md#vegetation-monitoring-sites) intact. The new coordinates do not resolve the interrupted or mixed beds in M and N. The parallel soil-series search found the same [Devilpaw position conflict and Chiniak alluvium](LAYERS.md). Pasagshak and Salonie reference Kizhuyak's 1912 ash as a comparison. Neither gives a new measured 1912 horizon. No isopach values enter.

## Survey sensitivity · 27 December 2026

The map gives 3.20 cm at the monitoring plot against 6.5 cm in the adjacent profile. The published volume increases from 27.27 to 27.46 km³. Omitting SWAN-PIKE gives 27.25 km³ in an exploratory SPS refit against 27.45 with it. Measured log loss falls from 1.522, 1.738 and 1.332 to 1.518, 1.729 and 1.323 for geographic blocks, quadrants and the outer band.

See the [published holdouts](../../../eruptions/novarupta-1912/results/steered-phase-shapes/README.md). Lower log loss is better. Splits can change with the survey. For the local comparisons, omit the specified IDs from the current fitting data and refit Steered Phase Shapes. Use its native median with 1,440 angles, 385 radii and the segmented tail. Small numerical differences from the publication grid are expected.
