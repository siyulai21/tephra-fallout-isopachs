# A few millimetres in a forest near Chaitén?

[Numbered map and close-ups](numbered.svg) · [Native upper](vr-000.jpg) and [lower](vr-001.jpg) image strips · [Plot readings](plots.csv) · [Graticule](ticks.json) · [Terrain check](elevations.csv) · [Field alternatives](../supplementary/README.md)

[Moreno-Gonzalez et al. (2025)](https://doi.org/10.3390/d17010014), p. 4 §2.2, describe a forest which “only received a few millimeters of tephra deposition”. Their four 50 × 20 m vegetation plots were studied in September 2009, sixteen months after the large falls. The old-growth plot has a potentially valuable observation west of the main depositional axis. Its reported position is inconsistent across the text and Fig. 1. The data availability statement says that the study data are available on request. The article has no separate station table or archived site file. The figure is the published spatial evidence for these particular plots.

## Independent checks on the locations

The [plot register](plots.csv) includes all four yellow markers and the red triangle in the right panel. The marker positions are colour centroids in the original JPEG strips. Pixels start at upper left, with (0.5, 0.5) at the first centre. The printed ticks give degrees and decimal minutes. Fit each coordinate from the corresponding outer ticks. For example, x = 961.3263 is at 72° + [40.500 − (961.3263 − 937) × 1.800 / 797]′ W. The unused middle longitude tick lies on the line. VR1–3 extrapolate north of the first latitude tick. VR4 falls between the latitude ticks. The 1 km bar scales to 1,003 m horizontally and the same pixel count scales to 1,363 m vertically. Using a single page scale would distort distances. The 25–26 pixel markers themselves span about 80 m by 105 m.

Assume geographic WGS84 for this regional check. The cone symbol falls 279 m from the [fixed vent](https://volcano.si.edu/volcano.cfm?vn=358041). Measure distances both ways. The text uses the centre of the new dome. The triangle is an approximate graphic reference for that point. For the independent terrain check sample Copernicus GLO-30, tile S43 W073, with bilinear interpolation. Also report the minimum and maximum of all native sample centres within 100 m. This is a surface model compiled after eruption. Canopy, relief, incision and summit change prevent using the heights as exact field elevations.

| Plot | Text km from dome | Map km from triangle | Text m a.s.l. | Surface m | Range within 100 m | Closest Swanson symbol | Separation |
|---|---:|---:|---:|---:|---:|---|---:|
| VR1 old-growth | 5 | 3.389 | 600 | 177 | 160–189 | [TF01 + TF02](../visual-check/S2.md) | 130 m |
| VR2 standing-dead | 3.5 | 3.460 | 160 | 139 | 133–148 | BS01 | 56 m |
| VR3 blow-down | 2.3 | 2.754 | 300 | 260 | 223–301 | BT01 + BT02 | 311 m |
| VR4 total destruction | 1.5 | 1.618 | 750 | 752 | 706–759 | BR01 | 140 m |

The VR1 map point also lies between the original map's 150 and 200 m contours. Moving the reference point to the fixed vent changes its distance to **3.116 km**. Neither origin explains the 5 km claim. Several sites could meet a 5 km distance and a 600 m height without a bearing. Relocating the plot to such a position would require new evidence. The other plots agree more closely with their descriptions and with nearby Swanson plots of corresponding disturbance classes. The two surveys have different plot geometries and dates. Similar symbols and a shared author cannot establish identical plots.

## Conditional interpretation

The VR1 centre lies within half the width of the combined TF01 and TF02 marker in [Swanson et al. (2013)](https://doi.org/10.5027/andgeoV40n2-a10), Fig. 2. Their 2010 means were 7.7 and 6.7 **cm** (Table 4). They describe surviving forest and temporary canopy storage (p. 383). Thus an apparently intact forest does not imply millimetre-scale deposition. A few millimetres could describe a different site, a local surface after redistribution or a small increment of a composite. There are no contact picks or measurement method for the VR1 phrase. The text for VR2–4 is qualitative, and ash burial in blast-affected areas can include nonfall processes.

In two [separate tests](../supplementary/README.md), treat VR1 as a local bed in the broad **1–10 mm** range, following the [verbal-depth precedent](../../../../docs/methods/sites-without-measured-thickness.md#calculate-what-the-source-can-bound). One test adds the mapped point as independent and one substitutes it for the TF01 + TF02 range. These are analyst assumptions about the location, dates, interpretation and preservation of the reported layer. The unresolved location prevents imposing a ceiling at that point in the accepted reconstruction. Original plot coordinates, transect depths by date and a distinction between observed ash at the surface and the full section would discriminate these readings.

## Attribution and replay

Ricardo Moreno-Gonzalez, Iván A. Díaz, Duncan A. Christie and Antonio Lara, [*Early Vegetation Recovery After the 2008–2009 Explosive Eruption of the Chaitén Volcano, Chile*](https://doi.org/10.3390/d17010014), Diversity **17** (2025), 14. Fig. 1, PDF page 3. © 2024 by the authors, [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The two original JPEG images are unaltered. The review plate joins them and adds identifiers, highlights, geographic coordinates and enlargements. The analysis and interpretation are by this project. See the [source register](../../../sources/chaiten-2008/originals.csv), keys VR and DEM, and the [terrain credits and licence](../../../sources/chaiten-2008/README.md#terrain).

The ordinary replay computes the plot locations and checks the saved elevation table by digest. The optional second command resamples the identified GLO-30 file. To recover the two JPEGs independently, run the last line in a scratch directory using Poppler 25.03.0 and compare with the [checksums](SHA256SUMS).

```sh
python -m benchmarks.andes_chaiten_forest --verify
python -m benchmarks.andes_chaiten_forest --verify --dem "$ORIGINALS/Copernicus_DSM_COG_10_S43_00_W073_00_DEM.tif"
pdfimages -f 3 -l 3 -j "$ORIGINALS/Early-vegetation-recovery.pdf" vr
```
