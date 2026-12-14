# Sources for the R1 area check

The [area audit](../../audits/reclus-r1/area/README.md) uses published illustrations only for checking numerical consistency. A separate station inventory is needed before any deposit fit.

## Original paper and transformations

Charles R. Stern, Patricio I. Moreno, Rodrigo Villa-Martínez, Esteban A. Sagredo, Alfredo Prieto and Rafael Labarca (2011), *Evolution of ice-dammed proglacial lakes in Última Esperanza, Chile. Implications from the late-glacial R1 eruption of Reclús volcano, Andean Austral Volcanic Zone*, Andean Geology 38, 82–97. [DOI](https://doi.org/10.5027/andgeoV38n1-a06) · [Journal PDF](https://www.andeangeology.cl/index.php/revista1/article/download/V38n1-a06/1258) · [Article and journal licence](https://www.andeangeology.cl/index.php/revista1/article/view/V38n1-a06). The journal footer states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source figures and all interpretations in them belong to the cited authors. The two sets of digitized vertices, axis readings, numerical comparisons and optional coloured overlays are our adaptations.

PDF SHA-256 `6682d1d08a3e1e1b83534d583e1b40d61533ac761c80a73bf6269db29910c70b`. Read p. 92, Figs. 7 and 8, captions and §4.1. PDF page 11 embeds two native raster panels (image objects 83 and 85). Use `pdfimages -png -f 11 -l 11` to recover them. Coordinates use zero-based pixel centres, x right and y down. The article gives no table of these areas or axes. It describes changes to an earlier map in [Stern (2008)](https://doi.org/10.1007/s00445-007-0148-z). Earlier geometry would not by itself supply the revised areas.

* [First trace](S11-F7.csv) uses the 421 × 357 panel. Read across the dark centre of the lines, checking row or column profiles at turns. The short arcs around the black vent triangle and between printed labels are interpolated. The 5 cm line passes immediately below the top text box, with a short inferred section at x ≈ 166–180. The right edge interrupts the 3 cm trace. Hatching identifies a volcanic zone, thin irregular lines coastlines and a dashed line crosses both the map and contours. None is a thickness edge in this reading.
* [Second trace](S11-F7-b.csv) uses a 242 × 191 crop beginning at (80, 43), enlarged to 400%. For a coordinate u in that enlarged crop, the native coordinate is origin + (u + 0.5)/4 − 0.5. The two readings had independent vertices. The second reader had already seen the three first-trace area results before tracing.
* [Graph points](S11-F8.csv) use the 609 × 591 panel. Both readers separately read the bold R1 plus marks before comparing values. Crosses, solid circles and the connected curves for other eruptions are excluded. Axis endpoints in pixels are 106.5–580.5 horizontally for 0–500 km of square-root area and 482–30.5 vertically for 1–100 cm on a log scale. The `label_cm` field names a Figure 7 contour proposed for comparison. The plotted heights are read independently.

## Scale checks

The [controls](S11-F7-controls.csv) preserve six mark readings. They are approximate town and volcano references. This map has no stated datum or projection. Treat the external coordinates as WGS84 and do not assume a modern centre is identical to the old printed dot. The Reclús mark is partly hidden. We first used the contour apex at x = 106, then separately checked the triangle centre at x = 109.5. The control exercise does not geolocate a field sample.

| Record | Public identifier | SHA-256 of version checked |
|---|---|---|
| GeoNames [cities15000](https://download.geonames.org/export/dump/cities15000.zip) | 3874958, 3838859, 3874787 | `aab88c3c2783548dc9513f79beb4a926937abad0f355615441b0d6331aa738e5` |
| Smithsonian Institution, Global Volcanism Program [Aguilera](https://volcano.si.edu/volcano.cfm?vn=358062) | 358062 | `0984855ccf23ce3b7213ffbb1fa83c1b4b6de9eecdeb77e6f574f5c79f6850f4` |
| [Reclus](https://volcano.si.edu/volcano.cfm?vn=358063) | 358063 | `6fc885a98af5fa7bcf37bc217ebd08dbf2521dcaab9ef29ae395a80c8c4aefd9` |
| [Monte Burney](https://volcano.si.edu/volcano.cfm?vn=358070) | 358070 | `2e51202a45738088e161952b1fd367ed14c29c296daac867e6df266199c7bb30` |

The [GeoNames data dictionary](https://download.geonames.org/export/dump/readme.txt) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We retained three town names, identifiers and their coordinates and added the source image picks. GVP locality coordinates were read in degrees south and west from the public volcano summaries. Live pages and dumps change. Hashes describe the inspected edition, and the few numerical controls in the table are sufficient to repeat the checks offline.
