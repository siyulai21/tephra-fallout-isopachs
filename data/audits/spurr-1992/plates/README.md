# Reading the Crater Peak field maps

[Survey overview](../) · [Field decisions](../REVIEW.md) · [Source receipt](../../../sources/spurr-1992/files.csv) · [Position ledger](../station-positions.csv)

## From printed numbers to stations

The full plates below come from McGimsey, Neal and Riley (2001), [USGS OFR 01-370](https://doi.org/10.3133/ofr01370). **Numbers on the maps are station numbers**, which can differ from field identifiers and from the order in which a PDF draws the symbols. The grouped enlargements preserve the authors' original numbering. The [marker ledger](../../../sources/spurr-1992/markers.csv) gives the figure, panel, station, vector drawing index, symbol centre and diameter, nearby label position and enlargement name. The local page origin is at the upper left. Units are PDF points.

| Complete map | Enlargements by station |
|---|---|
| [Figure 8, June](../../../sources/spurr-1992/usgs-ofr-01-370-fig8.pdf) | [1–7](fig8-1.png) · [8–10](fig8-2.png) |
| [Figure 11, August](../../../sources/spurr-1992/usgs-ofr-01-370-fig11.pdf) | [1–16 inset](fig11-1.png) · [17–29 and 47](fig11-2.png) · [30–41](fig11-3.png) · [42–46](fig11-4.png) · [48–51 locator](fig11-5.png) |
| [Figure 16, September](../../../sources/spurr-1992/usgs-ofr-01-370-fig16.pdf) | [1–10 and 51 inset](fig16-1.png) · [9–23, 53, 54 and 56](fig16-2.png) · [24–43 and 52](fig16-3.png) · [44–50 and 55](fig16-4.png) |

The [extraction script](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/spurr_1992_plates.py) distinguishes station circles from other symbols by their paths, size, colour and position. The label assignments follow manual inspection, including leaders. The script also checks for the expected printed number nearby. Two plots of each of September 9 and 10 give 119 markers for 117 stations. Each receives one record. Keep both registrations and prefer the finer scale for the numerical diagnostic. No station value comes from a contour.

## Locating the 1992 vent

![Vent cross and candidate reference locations](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/spurr-1992/plates/origin.png)

[Miller, Neal and Waitt (1995), chapter 8, figure 1, p. 82](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) shows an approximate vent cross. [This enlargement](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/spurr-1992/plates/vent-detail.png) preserves the local markings. The base is [Tyonek B-6 (1958)](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive), NAD27. Use the same approximate source for all three events. The symbol offers no episode-specific separation. Three alternatives illustrate the consequences of confusing features or rounding a reference. The GNIS Mount Spurr summit lies 3.662 km from the cross, the GNIS Crater Peak summit 535 m and the Smithsonian minute-resolution Crater Peak reference 536 m. The last two are on different bearings.

The [native scan](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) has 3,250 by 4,325 pixels. The [reading windows](../../../sources/spurr-1992/vent-windows.csv) isolate the printed strokes. In each window take the contiguous rows or columns with over 65% dark pixels (grayscale below 96 out of 255) and average their indices. The cross is at x = 1,244.5, y = 1,254.0. At each of 61°15′ and 61°16′ N, interpolate the latitude tick position between the frame edges at the cross's horizontal fraction. Then interpolate the northing and the horizontal fraction at the cross. Use the 152°15′ W tick at x = 1,025.5 and 152°10′ W frame edge at x = 3,157.5 for longitude. A second visual read suggested x ≈ 3,053 for the eastern tick. The line there curves into a shaded area. The full frame span of 2,132 pixels agrees with five longitude minutes at this latitude and the printed scale of 476.25 pixels/km. The shorter span would be about 5% too small.

The [vent ledger](../vent.json) gives the result at computational precision. NAD27 longitude and latitude of −152.241150°, 61.266883° become **−152.243293°, 61.266291°** after the grid shift. A separate scale calculation from the 152°15′ W and 61°16′ N ticks differs by 19.57 m. The radius to the corner of the cross's central stroke intersection is 16.26 m. These quantify reading sensitivity alone. Neither includes the cartographer's placement, crater geometry, source migration, base-map accuracy or field error.

## Source coordinates and independent checks

The [coordinates](../../../sources/spurr-1992/positions.csv) use NAD27. The report says the authors digitized locations from 1:250,000 USGS maps. Interpret longitude as west, normalize 150°35′60″ W to 150°36′00″ W at August 23, and retain the original strings. [June 2 and 3](../REVIEW.md#june) are the only reassigned **rows**. Shift stations and source with the same [NOAA grid](../../../sources/spurr-1992/us_noaa_alaska.tif) to NAD83, treated as coincident with WGS 84 for this survey. [Geodesy replay](../../../../benchmarks/spurr_1992_geodesy.py) requires the archived grid explicitly. Its [station ledger](../station-positions.csv) records three different scales of discrepancy.

- A half-last-printed-unit rectangle gives corner distances of 17–1,058 m even before considering digitization error. Distal coordinates at whole minutes have much less resolution.
- Omitting the datum correction would move stations 99.63–136.07 m. The grid round trip is negligible at displayed precision. The independent three-parameter approximation (EPSG:1176) differs by 0.57–19.95 m.
- [Plate errors](../plate-registration.csv) compare an interpreted symbol centre with a coordinate-table position. Both come from the same report. Agreement can expose transcription problems and transposed rows. It cannot establish field accuracy.

For each panel, fit a least-squares translation, rotation and one scale from east-positive, north-positive page coordinates to NAD27 UTM zone 6N. Hold out the station being checked. Both passes omit June 2 and 3 jointly from calibration. After initial inspection the second pass additionally omits August 47 and September 3, 51, 53 and 54 as controls. Their positions are still evaluated. The ledger preserves first-pass error, shift between passes, final literal and adopted residuals and nearest adopted station. This check uses no loading or depth. The following medians include all plotted marks in each panel, including disputed ones.

| Panel | Marks | Median diameter, m | Median second-pass error, m | Largest error, m |
|---|---:|---:|---:|---:|
| June main | 10 | 1,838 | 314 | 1,064 |
| August inset | 16 | 737 | 94 | 249 |
| August main | 31 | 4,473 | 239 | 3,444 |
| August locator | 4 | 29,411 | 38,409 | 79,967 |
| September inset | 11 | 2,511 | 352 | 3,041 |
| September main | 47 | 4,471 | 319 | 21,879 |

The distant August locator is particularly unsuitable for reconstructing coordinates. It spans a large area, with only three control marks per held-out prediction and coarse town symbols. All four have no usable numerical depth. August 47, the Anchorage observation, has a 3.44 km gap. The [GNIS place check](../place-checks.csv) puts the town point 3.73 km from the published table position. Neither a generic town point nor the mapped circle identifies a particular picnic table.

## Checks against terrain and other records

[September station 3 and neighboring field records](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive)

[September Table 5](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) places station 3 on the east side of Straight Creek Glacier at 4,100 ft. The [Table 6](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) position agrees with that side of the glacier on the historical sheet. The symbol-based alternative lies 3.04 km away on the opposite ridge. The [terrain check](../terrain.csv) gives modern elevations of 4,062 and 4,229 ft respectively. Both permit 4,100 ft nearby. The decisive evidence is the side of the glacier, with possible corroboration from August 11, only 54 m from the September table position. Their [proximity](../neighbours.csv) could represent a return visit. They refer to different eruptions.

September 5 was on the Capps–Straight divide at a reported 5,800 ft. Modern elevations at the table and map positions are 5,427 and 4,324 ft. The difference favors the table but leaves uncertainty. The elevation test also flags August 1 and 3. At August 1 the comment gives 2,300 ft against more than 4,000 ft at either candidate. August 3 gives 5,000 ft against 4,020 ft at the table position. Use the archived coordinates and preserve those discrepancies. Modern glacier surfaces can differ from those in 1992. No point has been moved uphill or downhill to satisfy an elevation note.

At September 51, the plotted symbol falls nearer station 7 than its own table position, 2.47 km away. September 53 and 54 have the largest residuals, 21.88 and 14.23 km. Their field codes 53T and 54S could suggest Talkeetna and Skwentna. Those towns lie 27.91 and 12.51 km from the respective table coordinates. The suffixes alone do not establish the sites. September 53 is a loading only. Preserve the explicit upper limit at 54 with its location unresolved. [September alternatives](../september/sensitivity.csv) include alternate positions or omissions for testing.

[Seismometer coordinates](../seismic-controls.csv) offer a separate check using the [historical log](../../../sources/spurr-1992/usgs-ofr-96-70.pdf#page=22) and [AV metadata](../../../sources/spurr-1992/av-stations.txt). If the CRP log uses NAD27, its transformed position agrees with the station metadata to 8 m, compared to a 140 m gap before transformation. CP2 retains a 165 m gap. These checks cannot establish a common datum for every historical record. September 2 is associated with CRP but lies about 916 m from the modern register by the coordinate table. It supplies no thickness.

[Recreate the diagnostic figures](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/spurr_1992_figures.py) from the archived sources and [verify the plates](../../../sources/spurr-1992/README.md#geodetic-context-and-replay) separately. Coordinate precision retained for computation should never be interpreted as the uncertainty of a geological exposure.
