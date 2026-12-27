# Source files for the three 1992 Crater Peak eruptions

[Field review](../../audits/spurr-1992/) · [Search and unresolved records](../../audits/spurr-1992/SEARCH.md) · [Numbered survey maps and enlargements](../../audits/spurr-1992/plates/)

The [file receipt](files.csv) records each retained file's SHA-256, parent URL, parent SHA-256 and locator. For multiple parents, URLs and checksums follow the same order. The public USGS reports were retrieved as unchanged copies of the federal publications through the Internet Archive. The URL timestamps identify the archived copies. Dynamic place-name, elevation and station services can return later editions. Use the retained extracts and check the parent hashes before replacing them. No original field notebook was recovered.

## Field tables

Robert G. McGimsey, Christina A. Neal and Colleen M. Riley (2001), *Areal Distribution, Thickness, Mass, Volume, and Grain Size of Tephra-Fall Deposits from the 1992 Eruptions of Crater Peak Vent, Mt. Spurr Volcano, Alaska*, USGS Open-File Report 01-370, [doi:10.3133/ofr01370](https://doi.org/10.3133/ofr01370). The [38-page PDF](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) includes all seven tables as page images. In the body, printed page numbers are six less than PDF pages.

| Local eruption date | Sample table | Lines | Coordinate table | Numbered stations | Original plate |
|---|---|---:|---|---:|---|
| 27 June | [1, PDF 30](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | 12 | [2, PDF 31](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | 10 | [Figure 8](usgs-ofr-01-370-fig8.pdf) |
| 18 August | [3, PDF 32–33](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | 68 | [4, PDF 34](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | 51 | [Figure 11](usgs-ofr-01-370-fig11.pdf) |
| 16–17 September | [5, PDF 35–36](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | 76 | [6, PDF 37](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | 56 | [Figure 16](usgs-ofr-01-370-fig16.pdf) |

[Samples](samples.csv) transcribes every line in the sampled-area tables, with the table station number repeated across continuation lines. Use `pdf_page` plus `row` to locate a line. Row numbering starts at the first data line on each PDF page. `field` is the printed field identifier. A blank field on a continuation line is preserved, as are exceptional sample numbers. `note` abbreviates the field comments. The table images govern questions of wording and alignment. Readers checked the table cells visually and compared a second OCR pass, including weak digits and carried fields.

- `thickness_mm` records the local reading in millimetres. `NM` means unmeasured or unmeasurable. For August, `trace` means insufficient material for a measured-area sample. Blank, trace, light and no-ash entries have no numerical detection limit. The literal zero at August 39 is preserved. It represents no visible deposit.
- `area_m2` and `mass_g` are measured area and dry mass. `loading_g_m2` is an individual loading when multiple samples are listed. `average_or_best_g_m2` preserves the summary column, which can be one measurement, an average or a preferred sample. `[excluded]` represents the authors' exclusions from that summary. Loading has units of g/m². A summary value need not belong to every thickness at that station.
- [Positions](positions.csv) preserves the original unsigned DMS strings and occasional whole-minute precision. Latitude is north and longitude west. All three table captions identify geographic NAD27, derived by digitizing 1:250,000 USGS maps. August 23 at 150°35′60″ W is carried to 150°36′00″ W. [June 2 and 3](../../audits/spurr-1992/REVIEW.md#june) retain their printed rows here.
- [Markers](markers.csv) identifies the original PDF circular symbols by drawing index and visual label. Coordinates in PDF points use a top-left origin. September 9 and 10 each have two symbols, one in the inset. The `detail` column links to the [enlargements](../../audits/spurr-1992/plates/). No contour supplies a station depth.

## Additional evidence

[USGS Bulletin 2139](https://doi.org/10.3133/b2139) (1995), *The 1992 Eruptions of Crater Peak Vent, Mount Spurr Volcano, Alaska*, provides five native excerpts. The receipt gives one-based PDF pages, object numbers and half-open pixel boxes, in left, top, right, bottom order. The [precise-coordinate audit](../../audits/spurr-1992/plates/) documents the vent interpretation.

| Printed page | Evidence |
|---|---|
| [11](usgs-b2139-p011-manley.png) | Eichelberger and colleagues, chapter 1. Approximate June thickness at Denali National Park and Manley Hot Springs. |
| [67](usgs-b2139-p067-manley.png) | Neal and colleagues, chapter 7. Separate identification of the Manley report and the plume over Kantishna. |
| [68](usgs-b2139-p068-fig2.png) | Chapter 7, figure 2. Specific diagnosis of excess apparent thickness in the two late June samples. |
| [82](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | Miller, Neal and Waitt, chapter 8, figure 1. Approximate vent cross. [Window definitions](vent-windows.csv) in native pixels. |
| [133](usgs-b2139-p133-manley.png) | Swanson, Harbin and Riehle, chapter 12. Glass sample SS-2 corroborates fallout at Manley. |

The Smithsonian Global Volcanism Program [Bulletin 17(5)](https://doi.org/10.5479/si.GVP.BGVN199205-313040), paragraph beginning with the 27 June 0704 eruption, reports about 0.3 cm at Finger Lake. The DOI's issue month precedes the event described. [The station ledger](../../audits/spurr-1992/june/localities.csv) records the reported quantity and qualitative grain description. [GNIS](gnis.csv) retains all four Alaska lakes of this name and the named references used to assess the three campaigns.

## Geodetic context and replay

The [NOAA Alaska horizontal grid](us_noaa_alaska.tif) distributed via [PROJ](https://cdn.proj.org/us_noaa_alaska.tif) shifts NAD27 to NAD83. EPSG:1188 treats NAD83 and WGS 84 as coincident at this scale. [Tyonek B-6, 1958](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) is the USGS 1:63,360 historical topographic sheet, scan 360027. [USGS OFR 96-70](usgs-ofr-96-70.pdf#page=22), appendix A, and [AV network metadata](av-stations.txt) supply auxiliary checks at seismometers. Those instruments lack paired tephra depth readings.

The [elevation array](spurr-elevation.npy) retains 900 rows by 1,872 columns of USGS 3DEP heights in metres from two one-arcsecond tiles. Pixel edges run east from 152°18′ W to 151°46′48″ W and south from 61°27′ N to 61°12′ N. The western and eastern source records are [n62w153](usgs-3dep-n62w153.xml) and [n62w152](usgs-3dep-n62w152.xml). Modern topography helps evaluate large position discrepancies. It cannot reconstruct glacier elevations in 1992.

The [main audit](../../audits/spurr-1992/) replays from the archived evidence offline. To verify parent extracts, use the exact sources in [files.csv](files.csv). `python` below denotes the project interpreter except that the two PDF commands require PyMuPDF 1.26.6 and Pillow.

```sh
python -m benchmarks.spurr_1992_plates --verify
python -m benchmarks.spurr_1992_plates --verify --bulletin /path/to/full-bulletin-2139.pdf
python -m benchmarks.spurr_1992_context /path/to/USGS_1_n62w153.tif /path/to/USGS_1_n62w152.tif /path/to/DomesticNames_AK_Text.zip --verify
```

[Plate extraction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/spurr_1992_plates.py) verifies every assigned circle and nearby printed label. The optional Bulletin check compares native excerpt pixels with the full scan. [Context extraction](../../../benchmarks/spurr_1992_context.py) verifies each parent checksum before reconstructing the small geospatial extracts.

## Observation relief

The [nine archived detail plates](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e089e855ebfebc36828be804f9df4eeaeec69ff4/eruptions/spurr-1992/observations/README.md) and two enlarged indexes use USGS 3DEP at 1″ inside the existing crater grid, Copernicus GLO-90 at the foothills and Manley, and ETOPO 2022 at 15″ for broader transects. The overview resamples ETOPO to 30″. Small locators use global relief. GSHHG supplies water boundaries. Fine relief gives context only. The glacier surfaces and shorelines can have changed since 1992.

The [relief receipt](relief/terrain.json) records the public GeoTIFF URLs, hashes, bounds and resampled grids. Put the named GeoTIFFs in one directory. With GDAL installed, run the following from the repository root to reproduce the rounded nonnegative land elevations in metres.

```sh
assets=data/sources/spurr-1992/relief
python -m benchmarks.build_isopach_relief /path/to/tiles --manifest "$assets/terrain.json" --assets "$assets" --output "$assets/terrain.json"
python -m scripts.build_catalogue --verify
```

[NOAA ETOPO 2022, CC0](https://doi.org/10.25921/fd45-gt74) · [Copernicus credits, licence and redistribution terms](../../../src/empirical_isopach/assets/relief/README.md)

Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA, all rights reserved.
