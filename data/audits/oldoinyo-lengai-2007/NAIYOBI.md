# Ash southwest of Lengai on 22 January 2009

[Case audit](README.md) · [Survey](../../inputs/oldoinyo-lengai-2007-naiyobi-reported.csv) · [Fitting input](../../inputs/oldoinyo-lengai-2007-naiyobi-fitting.csv) · [Phase register](../../inputs/oldoinyo-lengai-2007-phases.csv) · [Checksums](naiyobi-provenance.json)

## Measurement and scope

The [Smithsonian field report, BGVN 34(2)](https://doi.org/10.5479/si.GVP.BGVN200902-222120), paragraph beginning “On 22 January” and [Gari Mayberry’s Fig. 121](https://volcano.si.edu/gallery/bulletin/222120/3402odl5.jpg), place the USGS and Geological Survey of Tanzania party at an exposed ash surface. Their measurement is **5–6 cm**. [Sherrod et al. (2013), p. 45](https://doi.org/10.3133/ofr20131306) repeat the observation. Count it once as OL-N. The [GIS review](README.md#checking-the-january-2009-reports-against-the-usgs-field-files) found no coordinate in the accompanying field tables.

The reported interval describes the local ash after the explosive sequence. We infer complete coverage of the preserved bed because the team measured its thickness after activity and gave a closed range with no truncation qualifier. Wind loss or prior redistribution remains possible. Fig. 121 shows the excavation but cannot establish both contacts or which pulses reached the site. Retain one undifferentiated interval with unknown phase attribution. The individual 2011 beds in [Stadlin (2015)](https://doi.org/10.3929/ethz-a-010474108), §§2.3.1 and 3.4.2, pp. 25–26, 49–54 and Table A.1, vary in texture and number over short distances. Their order cannot date this bed.

## Which side of the village?

Use WGS84 and the registered summit (35.91412° E, 2.75973° S). The [Naiyobi residential area](https://www.openstreetmap.org/way/682059790) returned by Nominatim on 27 December 2026 has centre 35.8428937° E, 2.8443910° S. The [ward office](https://www.openstreetmap.org/node/9392132920), [school](https://www.openstreetmap.org/way/1305231497) and [dispensary](https://www.openstreetmap.org/way/646566769) corroborate the settlement location within half a kilometre. Location data © [OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright). The centre is 12.26 km southwest of the summit, consistent with the report’s approximate 12 km.

The text gives 5.6 km NW of the village, the caption 5.6 km NNW. Neither direction fits the caption’s **6.5 km to the summit, looking NE**. Even the two distance circles miss by 0.16 km. The village reference point and rounding can account for that small gap. The two distances and the visible skyline together favour a site between the village and the summit. We give more weight to that combination than to the printed compass directions from the village.

| Position tested | Longitude E | Latitude S | Village km | Summit km | Bearing to summit | Skyline RMS, px |
|---|---:|---:|---:|---:|---:|---:|
| Text, NW | 35.80728 | 2.80858 | 5.60 | 13.05 | 65.6° | 4.97 |
| Caption, NNW | 35.82362 | 2.79760 | 5.60 | 10.90 | 67.4° | 3.32 |
| Directly toward summit | 35.87542 | 2.80573 | 5.60 | 6.66 | 40.2° | 2.06 |
| **Adopted area proxy** | **35.873** | **2.803** | **5.67** | **6.62** | **43.7°** | **1.78** |
| Lowest residual in grid | 35.868186 | 2.804332 | 5.25 | 7.10 | 46.0° | 1.70 |

OL-N approximates a 44° view back to the summit at a range between the 6.5 and 6.8 km trials. This compromise keeps both range errors below 0.12 km. The small residual difference from the grid minimum cannot locate the pit. Allow at least several hundred metres of uncertainty, potentially much more if the summit distance is wrong. The nearest registered section OL-105 is 2.86 km away. The [Fig. 9e stations](fieldmarks/README.md) OL-D001 and OL-D033 are 8.69 and 4.73 km away. Matching by thickness would conflate distinct sites. We retain no extra observation from the 17 cm western maximum. No thickness entered the location test.

## Repeating the skyline comparison

Use the 640 × 480 photograph linked above, origin at the upper left. The 31 hand-read (x, y) skyline pixels stop before the foreground figures.

~~~text
0 213    25 201    50 189    75 178    100 165   125 151   150 137   161 132
174 119  185 110   197 104   210 103   221 104   231 101   243 98    251 94
258 96   269 102   280 104   295 106   305 108   320 117   340 130   360 145
378 159  395 164   410 178   425 193   435 197   445 199   467 211
~~~

1. Take the checksum-verified Copernicus GLO-30 S03 E035 source and credit in [terrain.json](terrain.json). Round elevations to metres. Use bilinear interpolation on the one-arcsecond grid. For camera trials, project from the summit at azimuths 198° through 249° in 1° steps, for ranges 5.9, 6.2, 6.5, 6.8 and 7.1 km. Test the village bearings separately.
2. Cast 589 equally spaced rays across ±44° around the bearing to the summit. From 250 m out to summit range plus 2.8 km, step by 20 m with 111,190 m per degree east and 110,580 north. The horizon slope h is the maximum of (terrain height − site height − 1.6 m − r²/12,742,000 m) / r at distance r.
3. Fit a pinhole projection centred at (320, 240). For ray offset q from the optical axis and pitch b, divide (sin q, cos q sin b − h cos b) by (cos q cos b + h sin b). Multiply by focal length, rotate in image coordinates by roll, then add the centre. Interpolate projected y at each observed x and minimize the sum of squared vertical residuals. Use focal lengths 335–1,550 pixels, yaw 0–15° right of the summit, pitch −20 to 15° and roll ±4°. Start at 535, 860 and 1,210 pixels and retain the best solution. At OL-N the result is 637 pixels, 9.24°, −5.40°, 1.45°.

The terrain postdates the photo. Summit change, coarse terrain, unknown lens distortion and hand picks limit this to a check on the general direction and range. The NW fit reaches the focal length bound.

## Effect on the fit

Refit Steered Phase Shapes with the same segmented estimator, 1,440 angles and 385 radii. The area includes all components of the 1 cm superlevel set. Preserve the measured interval in every location trial.

| Alternative | Bulk km³ | 1 cm area km² |
|---|---:|---:|
| Without OL-N | 0.01580 | 998 |
| Adopted proxy | 0.01807 | 1,173 |
| Along the village–summit line | 0.01829 | 1,192 |
| Lowest grid residual | 0.01844 | 1,204 |
| Literal NW | 0.02323 | 1,727 |
| Literal NNW | 0.02082 | 1,454 |

On the [publication run](../../../eruptions/oldoinyo-lengai-2007/README.md), the surface gives only 3.41 cm at the proxy. The geographic-block log loss for the 104 measured beds falls from 0.932 to 0.909. For the 15 outer measured sites it rises from 0.559 to 0.565. The interval itself does not enter either measured-only score. A field GPS fix would materially improve the western constraint.

## Open bases and beds containing lenses

On 28 December 2026 UTC we checked [Stadlin (2015)](https://doi.org/10.3929/ethz-a-010474108), Appendix A, pp. 147, 150–155. The [full ETH copy](https://www.research-collection.ethz.ch/bitstreams/e63f8009-3600-4c4b-a780-7b944b1396bc/download) had SHA-256 `d52c231b6a000fabe8379b0258cf4c3367d73edbaee7f1efa2114481c5a862ee`. The complete Poppler layout text matched the [earlier hash](naiyobi-provenance.json). We checked section number and both coordinates against the printed decimal minutes. The logs support the existing bed partition and completeness decisions.

* In Table A.1, the final entries at 13–15, 34–36, 39, 42 and 89 read >14, >15, >14, >15, >25, >25, >20, >10 and >5 mm respectively. Only that bed has a strict sign in each log. The whole section remains partial. Plants make thickness variable at 7 and the exposure at 112 is patchy beside a gully. The 80 mm at 108 was measured between dead trees with no stated gap. At 122 the last 23 mm mix ash and soil and fall outside the 27 mm minimum.
* The table key puts coarse ash lenses inside fine ash at 61, 117, 119, 144 and 145, just as at 47 and 48. Each FA/CA reading covers both textures. The reverse code CA/FA at 62 is not defined by that example. No independent pulse thickness can be assigned to a lens.

Sections 3.3.1 and 3.4.2 (pp. 48, 54) describe the field screen against reworking and explicitly leave 2011 samples undated within the eruption. Redistribution over metres and later leaching (pp. 49–50, 65–67) prevent a reliable correlation of beds by ordinal or bulk chemistry. The 7 September canisters and the October 2008 surface collection BD4496 in Table 2.1 lack a new located depth.

Crossref and DataCite searches for “Oldonyo Lengai 2007 2008 fresh ash deposits Lake Natron tephra” and “Lengai” and the [NM-AIST archive](https://dspace.nm-aist.ac.tz/) queries “majivu”, “mlipuko wa volkano”, “Lengai 2007” and “Lengai volcanic ash” yielded no additional verified station. The Tanzanian archive returned materials studies including handles 20.500.12479/274 and /616. Their catalogue descriptions do not provide a dated deposit depth. The de Moor repository page refused access on this pass. The earlier west-slope assessment stands. A dated bed-by-bed field sheet, especially for the older west beds, would warrant another review.
