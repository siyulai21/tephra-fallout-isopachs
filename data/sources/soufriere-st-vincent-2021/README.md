# La Soufrière, St Vincent, April 2021

The [registered sequence](../../audits/soufriere-st-vincent-2021/AIRFALL.md) combines Cole et al. Fig. 10e site readings and Fig. 3 captions, Frey et al. Table S1 totals and Constantinescu et al. Table S1 partial depths. Adaptations include station matching, conversion of mm to cm, adding disjoint observed layers at a site and preserving attribution and limits. Run `python -m benchmarks.st_vincent_sequence` for the offline replay.

For the two separate early-unit studies, the field source is the printed thickness column in Table S1. The [prefit protocol](../../audits/soufriere-st-vincent-2021/PROTOCOL.md) traces exceptions, partial records and the two units separately. The [upstream register](upstream.csv) has original public addresses, editions, byte counts and SHA-256 digests. Retrieved and checked on 14 December 2026. The register uses local cache names for the original downloads.

## Reproduce the fitting inputs offline

Run these commands from the project root in the tested environment. They check the observations, alternatives and archive probes against their source extracts without fitting a field or connecting to any service.

```sh
python -m benchmarks.st_vincent_airfall
python -m benchmarks.st_vincent_scenarios
python -m pytest -q tests/test_st_vincent_airfall.py
```

## Field material and credits

All three surveys below have overlapping teams, sites or observations. Agreement between citations is often agreement about the same sample.

- R. Constantinescu, J. T. White, C. Connor, P. Cole, K. Fontijn, J. Barclay and R. Robertson. [Estimation of eruption source parameters for the 2021 La Soufrière eruption (St Vincent)](https://doi.org/10.1144/SP539-2023-38), Geological Society, London, Special Publications **539**, 107–120 (online 2023, print 2024). [Figshare v1, 13 June 2023](https://doi.org/10.6084/m9.figshare.23507363.v1), `sp539-2023-38_si_001.docx`, © the authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Table S1](constantinescu-s1.csv) is an extraction of both units side by side with simplified headers. Retained source order, asterisks, literal zeros and hyphens. The seven columns are sample number, easting and northing in metres in UTM zone 20, U1 thickness in cm and loading in kg/m², then the same two quantities for U2. One star marks grain-size collection, two the Barbados load-only samples. The assumed bulk density is 1,500 kg/m³. [Figure S2](constantinescu-s2.png) is the unchanged embedded `word/media/image2.png`, a cross-check on reported station positions and thicknesses. Table S2 in the same document lists parameter ranges for a model.
- H. M. Frey, M. R. Manon, J. Barclay, B. V. Davies, S. A. Walters, P. D. Cole, T. E. Christopher and E. P. Joseph. [Petrology of the explosive deposits from the April 2021 eruption of La Soufrière volcano, St Vincent](https://doi.org/10.1144/SP539-2022-291), **539**, 201–230. [Figshare v1, 25 May 2023](https://doi.org/10.6084/m9.figshare.23179831.v1), `sp539-2022-291_si_001.xlsx`, © the authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Table S1](frey-s1.csv) is a read-only extraction of the first worksheet, cells A4:H18, including source row numbers. Column B identifies a sampled phase. Column H reports **total deposit thickness** in cm. Preserve the minus signs and leading spaces in the original west-longitude cells. Repeated 70 or 14 cm values at the same coordinate are whole-deposit descriptions reused by different samples. The extraction omits unrelated chemistry and document metadata, including the workbook's local path.
- C. J. Horwell, D. E. Damby, C. Stewart, E. P. Joseph, J. Barclay, B. V. Davies, M. F. Mangler, L. G. Marvin, J. Najorka, S. Peek and N. Tunstall. [Physicochemical hazard assessment of ash and dome rock from the 2021 eruption of La Soufrière, St Vincent](https://doi.org/10.1144/SP539-2023-46), **539**, 311–329, [Table 1](horwell-table1.csv), p. 315, © the authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Manual transcript of the 17 ash samples, collection dates in ISO format, notes shortened and split by field, punctuation normalized. The rain flag reproduces the authors' caution for SV_02–SV_12. A missing flag supplies no history of rainfall. The footnote makes SV_06–SV_12 *unit totals*. Do not add the repetitions of U2 or U3.

## Figure evidence

P. D. Cole, J. Barclay, R. E. A. Robertson, S. Mitchell, B. V. Davies, R. Constantinescu, R. S. J. Sparks, W. Aspinall and A. Stinton. [Explosive sequence of La Soufrière, St Vincent, April 2021](https://doi.org/10.1144/SP539-2022-292), Geological Society, London, Special Publications **539**, pp. 81–106. The accepted manuscript from UEA names [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and © 2023 The Author(s). [Figure 2](cole-figure2.jpeg) shows measured leeward and windward sections. [Figure 10](cole-figure10.jpeg) shows Expert 1’s hand-drawn isopachs, panels a–e for U1, U2, U3, U4–7 and total depth in **millimetres**, panel f for the distal interpretation. [Supplementary clast workbook](https://doi.org/10.6084/m9.figshare.22293527.v1).

Constantinescu et al. [Figure 1](constantinescu-figure1.jpeg) shows the orange thickness and red grain-size sites, a green section location, the airport, towns and two crater symbols. The article manuscript at PEARL also names [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and © 2023 The Author(s). The local images are the native, unaltered JPEG streams. The article notices and inspected captions identify no separate restrictions on these three author figures. No additional rights to underlying imagery are asserted. The separate PEARL copy of Cole et al. has a more restrictive repository notice and served for visual checking only. Third-party radar imagery, base DEMs, entire papers and live GIS responses stay outside this repository.

[Cole map controls](cole-map-controls.csv), [locator marks](locator-marks.csv), [section picks](cole-sections.csv) and [station labels](cole-figure10.csv) are interpretations of those panels. The audit figures add identifiers, enlargements and review notes. A question mark in a transcription records doubt by the reviewer. A dash on the review sheet denotes no readable assigned value, except where explicitly quoting a published dash. A slash separates multiple candidates or overprinted labels. Some ambiguous marks are retained to prevent an uncertain label being silently assigned twice. Preserve the distinction between the original figure, the mark reading and the decision to use a field observation.

## Inversion archive

The matching public [SVG_inversion revision](https://github.com/robertoon/SVG_inversion/tree/3c0440a0d51e5c91cf70599e8d321bd03d3552e0) identifies SVG 2021 and preserves numerical inputs and inversion products. Its unique coordinate and loading pairs match the published table. We found no explicit licence authorizing redistribution of that repository. Only derived checks and file identities are included here. The archive is corroboration of use in a workflow. Independent measurement and the exact revision behind the published results remain unconfirmed.

[Archive check](inversion-check.json) matches by position, irrespective of sorting. The printed UTM integer pairs mix rounding and truncation. Require an absolute difference under one metre on each axis and exactly one matching row per location. The largest separation in the reference input is 1.358 m. Retain the printed pairs as the observational source. The cross-check parses numerical data only.

| Evidence | Interpretation |
| --- | --- |
| `tephra2/inputs/vent.xy`, both inversion configuration files and four PEST `tephra2.in` files | All specify 696856 E, 1474557 N. Configurations give 780 m elevation. The horizontal origin and its geographical check are documented separately. |
| `pest.obs_data.csv`, `pest_run.obs_data.csv`, `pest.rei` and iteration 10 `pest_run.10.base.rei`, all-location runs | The measured column reproduces all 64 U1 and 78 U2 positive loadings, including two U2 load-only sites. Forward calculations and residuals supply no field thickness. |
| `U2/svg_u2_data.csv` and the same-named CSV under the augmented master directory | Loads for rows 71–77 are 0.1 times S1. These files have 78 and 76 entries respectively, the latter omits Barbados. The measured values in PEST and plain-text input files use the larger S1 loads. |
| `U1/24_locs_u1.txt`, `tephra2/inputs/svg_p1.xyz`, `U2/grid.txt`, `U2/svg_u2_data.txt` | A distinct set of 24 synthetic zero sites appears in these files. Only the U2 augmented run has those 24 sites in the measured column and in the saved iteration 10 residual table. The U1 augmented directory's corresponding files have only the 64 real locations. The archive alone cannot reconstruct the article's U1 augmentation experiment. No synthetic site enters a survey. |

## Recover the originals

The offline rebuild reads these extracts. To verify their derivation, run at the project root with a writable cache outside Git. The first command retrieves only the two native tables and pinned inversion files. The second also verifies the map, terrain and supporting paper editions. Both commands leave existing files in the cache untouched and reject a changed upstream digest. The Horwell transcription needs a visual review against the archived Table 1. Field reports and general web pages in group `report` are mutable and have separate snapshot digests in the register.

```sh
python -m benchmarks.st_vincent_sources --cache /tmp/st-vincent-2021 --fetch
python -m benchmarks.st_vincent_sources --cache /tmp/st-vincent-2021 --fetch --papers
python -m benchmarks.st_vincent_crater --cache /tmp/st-vincent-2021
python -m benchmarks.st_vincent_panels --cache /tmp/st-vincent-2021
python -m benchmarks.st_vincent_evidence --cache /tmp/st-vincent-2021
python -m benchmarks.st_vincent_shoreline --cache /tmp/st-vincent-2021 --fetch --comparisons
python -m benchmarks.st_vincent_windows --cache /tmp/st-vincent-2021 --fetch
python -m benchmarks.st_vincent_context --cache /tmp/st-vincent-2021 --fetch --docs
python -m benchmarks.st_vincent_airfall
python -m benchmarks.st_vincent_scenarios
```

To regenerate the four machine extracts add `--write` to the first command. No need for a word processor, workbook recalculation, author scripts, credentials or private downloads. See the [source script](../../../benchmarks/st_vincent_sources.py). The map checks refer to native pixels in the specified accepted-manuscript edition. A newer typeset edition can have different page geometry.

## Terrain, coast and weather

The [shoreline audit](../../audits/soufriere-st-vincent-2021/COAST.md) documents a [compressed GeoJSON outline](st-vincent-worldcover-2020.geojson.gz) and two binary non-water grids from [2020](https://doi.org/10.5281/zenodo.5571936) and [2021](https://doi.org/10.5281/zenodo.7254221), both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [true-colour mosaic](west-coast-tci.png) juxtaposes six Sentinel-2 crops at their original values. Its [upstream byte register](coast-windows.csv) pins partial ranges in the public COG objects. Contains modified Copernicus Sentinel data (2021, 2022).

© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium

For [weather and distal context](../../audits/soufriere-st-vincent-2021/BARBADOS.md), the original EMSR509 GIS layers, hourly observations, station logs and precipitation tables are checked in an external cache. Only diagnostics enter the audit. The [European Commission Copernicus Emergency Management Service activation EMSR509](https://doi.org/10.2905/jrc.vhh0ydg) supplies the approximate Argyle footprint and photo-interpreted ash survey. See also the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml), NOAA NCEI Global Summary of the Day and Integrated Surface Database, and the [Grantley Adams precipitation series](https://doi.org/10.6084/m9.figshare.30777779.v1). Airborne ash codes and airport visibility give no direct layer thickness.

The regional terrain checks use the publicly distributed [Copernicus DEM GLO-30](https://copernicus-dem-30m.s3.amazonaws.com/readme.html) tiles N13 W062 and N13 W060 with water-body masks. The diagnostics derive from reprojection and spatial filtering.

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. See the [Copernicus DEM licence, article 6](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf) for terms on redistribution.

## Display terrain for the principal reconstruction

The [source inventory](../../../src/empirical_isopach/assets/relief/st-vincent-sources.json) identifies each of the three grids, all source hashes, the build command and the redistribution terms for adapted crops. The island uses the same N13 W062 GLO-30 tile as the site checks. The 3″ survey mosaic uses GLO-90 with NOAA ETOPO 2022 in an offshore tile. The regional 15″ tile uses ETOPO. The 2020 island outline above applies only to the map background.

Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-90.
