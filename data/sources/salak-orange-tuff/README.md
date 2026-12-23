# Orange Tuff of West Java, Indonesia

**Partial inventory from the published maps.** [Harpel and co-authors (2019)](https://doi.org/10.1007/s00445-019-1292-y) documented 170 sites. They point to the [USGS release](https://doi.org/10.5066/F7SJ1JJF) for the complete tables. The site files from that release have not been recovered here. The measurements and symbols below retain the limitations of the chart. Local labels starting with A or B identify our readings of Figure 5. They are not original survey IDs.

## Published source and rights

Christopher J. Harpel, Kushendratno, James Stimac, Cecilia F. Avendaño Rodríguez de Harpel and Sofyan Primulyana (2019), *The Orange Tuff: a Late Pleistocene tephra-fall deposit emplaced by a VEI 5 silicic Plinian eruption in West Java, Indonesia*, Bulletin of Volcanology **81**, article 33. [Publisher](https://doi.org/10.1007/s00445-019-1292-y) · [PDF](https://link.springer.com/content/pdf/10.1007/s00445-019-1292-y.pdf) · [NTU repository](https://hdl.handle.net/10356/82733)

© The Authors 2019, [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) per p. 15. The same page credits Ma. Antonia V. Bornas for the elevation model under Figures 1c and 5. Figure 1c describes scanned 25 m contours from Indonesian 1:50,000 topographic maps. [Figure 5](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) is the complete unmarked raster extracted at native resolution from p. 10, including both panels and their key. The caption is on p. 11. Changes in the accompanying investigations consist of cropping, enlarging, annotating and registering that published figure, transcribing tables and checking numerical interpretations. The source authors have not endorsed these readings.

| Evidence | Source fields and limitations |
|---|---|
| [Figure 5](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | Deposit thickness in centimetres in panel a. Maximum lithic diameter in centimetres in panel b. The symbol `pr` marks presence without a primary thickness. Squares are earlier reports with approximate locations. |
| [Panel a](reading-a.csv) and [panel b](reading-b.csv) | First transcriptions, in candidate order. Coordinates are native pixels of the entire plate. A shared or tentative position can be an annotation anchor. |
| [Panel a check](review-a.csv) and [panel b check](review-b.csv) | Separate original readings. One screen group may have several proposed members. Blank positions and uncertain labels are intentional. Use the [review ledger](../../audits/salak-orange-tuff/marks/localities.csv) to reconcile row order. |
| [Printed controls](frame.csv) and [terrain matches](relief-windows.csv) | Edge ticks, frame positions and local horizontal offsets. The offsets use the independent Copernicus surface model credited below. See the [registration](../../audits/salak-orange-tuff/registration/README.md). |
| [Table 4](table-4.csv) | Conventional and calibrated radiocarbon ages, uncertainties, coordinates where printed and dated material. The [chronology](../../audits/salak-orange-tuff/dates/README.md) preserves the distinction between a sample age and an eruption age. |

Two readers checked Figure 5 separately on 14 December 2026 UTC. The lead reviewer independently checked the table on a rotated view of p. 13 and confirmed the transcribed numbers, signs, headings, dated materials, source assignments and three printed coordinate pairs, two of them identical. These are internal checks on the same edition.

## Recover the original figure

The [publisher PDF](https://link.springer.com/content/pdf/10.1007/s00445-019-1292-y.pdf) obtained 14 December 2026 UTC was 16,528,427 bytes, SHA-256 `715b197d720872717b30fe035cd17a1061850d61825b42b561861bc5d3570746`. Save that edition outside the repository as `Harpel2019.pdf`. To extract directly with Poppler, run the following in a scratch directory.

```sh
sha256sum Harpel2019.pdf
pdfimages -f 10 -l 10 -png Harpel2019.pdf fig
sha256sum fig-000.png
```

The retained PNG has SHA-256 `b1dbaae0b860fbadca012f0749cae6747d07f04539ef34ddbf4818d99051c737`. Encoders can produce different byte streams. The replay checks 1775 × 2777 pixels and the raw RGB byte array in row order against SHA-256 `28ef751138ce0e49658ec81428bf2eb2c152e15f12f6df8a22e49d8c62052ba7`. Pixel (0, 0) is the **centre** of the upper left pixel. x increases right and y increases down. All positions, including those in panel b, refer to this one image. No page rotation or intermediate rendering enters the coordinates.

The [publisher HTML image](https://media.springernature.com/full/springer-static/image/art%3A10.1007%2Fs00445-019-1292-y/MediaObjects/445_2019_1292_Fig5_HTML.png) was also checked for overlapping print. Its palette image is 1772 × 2772, SHA-256 `ad8cacde27b54e360de3dac59c83ea3a0c4d887a7e30f29db13dd6cd168e3abb`. It did not establish a second point at A045/A046 or resolve all inscriptions near B020. Do not apply the stored picks to that differently sized image.

## Independent geographic control

The terrain check used [tile S07 E106](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_S07_00_E106_00_DEM/Copernicus_DSM_COG_10_S07_00_E106_00_DEM.tif), SHA-256 `4ef7f2d546047858ca149c5888c3217de61d7610edb2acbbf7e35f44697be82a`. The surface tile itself is not redistributed here.

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. See [licence, article 6](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf).
