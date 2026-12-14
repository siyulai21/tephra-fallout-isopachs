# Pelée • three editions of an outcrop map

[Site-identification audit](../../audits/pelee-1902-may-2/OUTCROPS.md) · [1902 source plate](S3.md) · [Native measurement code](../../../benchmarks/pelee_outcrop_source.py) · [Offline calculations](../../../benchmarks/pelee_outcrops.py)

The [S3 caption](S3.md) shows three outcrops of the 1902 phreatic **eruptions**. The following sources show potential reference sites for deposits from Montagne Pelée. Their scope extends far beyond those eruptions. An outcrop number cannot date the blue S3 sections, establish that all sections were entered on the reference map or supply an extra measurement.

## Plates and provenance

**MD23.** A. Michaud-Dubuy, G. Carazzo, H. Balcone-Boissard, G. Boudon and E. Kaminski (2023), [*Unsuspected explosive activity of Montagne Pelée (Lesser Antilles) during the 25–10 ka period*](https://doi.org/10.1016/j.jvolgeores.2023.107873), J. Volcanol. Geotherm. Res. 440, 107873. [Fig. 1, large JPEG](https://ars.els-cdn.com/content/image/1-s2.0-S0377027323001300-gr1_lrg.jpg), 3549 × 3880, SHA-256 `c94e92762b01aa6a119e697234a8847aa9e187256fc4b5b2a281bae605ddead1`. This is a visual cross-check of labelled circles, particularly where numbers are missing or overlap on S4. The MC square has a different symbol. No 1902 link was inferred from this paper. No open redistribution grant was established for this version of the figure.

**S4.** A. Michaud-Dubuy, J.-C. Komorowski and G. Carazzo (2025), [*Tephra fallout and dispersal modeling of phreatic eruptions*](https://doi.org/10.1007/s00445-025-01795-3), Bulletin of Volcanology 87, 11. [Supplementary Fig. 4, p. 6](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-025-01795-3/MediaObjects/445_2025_1795_MOESM1_ESM.pdf#page=6) of the same document as S3. File dated 18 November 2024 in the PDF metadata, published with article dated 1 February 2025. SHA-256 `b644ed9e78d4b967d50b7f9bfe1c6947c3af38c2ab423ad83aa1c75b8e19dddb`. Native object 48, JPEG 3921 × 4281 at zero-based bytes [4107544, 7136672), SHA-256 `63318767fd0d4dfef660affd01c52b4c06528407e093ba06b87e2c48d6115674`. The [S3 source terms](S3.md) apply. S4 describes a complete outcrop database, white dots, without individual ages or thicknesses. S3 specifies WGS 84 / UTM zone 20N for all maps.

**P5.** G. Carazzo, A. Michaud-Dubuy, V. Bellier and B. Vittecoq (2025), [*Dynamics of tephra fallout and column collapse during Plinian eruptions of Mt. Pelée volcano (Lesser Antilles): The 2.5 ka cal BCE P5 eruption*](https://doi.org/10.1016/j.jvolgeores.2025.108295), J. Volcanol. Geotherm. Res. 461, 108295. [Supplementary Fig. S1, p. 3](https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-mmc1.pdf#page=3). PDF dated 13 February 2025 in metadata, issue May 2025. [Crossref](https://api.crossref.org/works/10.1016/j.jvolgeores.2025.108295) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the version of record from 17 February. SHA-256 `3bc744f5f5bdec7c3950ba0a089c2d82d7f7d3e5e743531a8c028522a3fdf12e`. Native object 35, JPEG 2357 × 2567 at bytes [20083, 1375456), SHA-256 `60f7acbb28dee38cc8572dbb36487631b81fcb9ea0a7fd710472b84fa1b4d269`. S1 again describes the complete outcrop database. The P5 designation here identifies the paper. The dots need not all contain the P5 layer. Table S1 gives a separate, much smaller set of sampled deposits.

**A fourth panel for a numbering check.** [Carazzo et al. (2025), Fig. 2](https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-gr2_lrg.jpg), large JPEG 2368 × 2186, SHA-256 `0eabfa015ef572c610638c7cf522094e065955b402b9adc0bdfcfa6f1c4b079b`. Inspect the native window (1240, 90, 480, 426), especially the centre at (164, 91) within the window, and the S1 window (1200, 40, 580, 416) above 232. Compare to E14 in the S1 eastern panel below. This is a qualitative warning about label 251. The fourth panel does not enter the three-map candidate search.

The publishing dates and PDF metadata order the documents. They do not establish field dates, revisions to particular sites, authorship of a given observation or whether an additional dot was already known to the S3 authors. The deposits studied in the papers have different ages. These maps reuse outcrop locations.

**Geographic context.** © IGN, [BD TOPO® 3.5 D972, 15 June 2026](../martinique-2026/README.md), Licence Ouverte 2.0. The [three nearest mapped names](outcrop-places.csv) to each B point and the MD23 MC square come from the `TOPONYMIE` point layer. Preserve the ID, spelling, row, type, dates if present and projected metre positions. Each point represents a label. A distance to it is not a distance to the nearest stream bank, rock exposure, road or neighbourhood boundary. Derived high- and low-water tests use [the same release](../../audits/martinique-2026/README.md).

## Reading register

| File | What to check |
| --- | --- |
| [IDs and competing labels](outcrop-ids.csv) | E and W keys identify patterns of circles. Each native integer pair selects the circle for that plate. Blank label fields indicate an unassigned or absent label. Blank coordinates indicate no corresponding glyph within this search. The keys do not assert that each graphic has the correct field ID. |
| [Independent local readings](outcrop-second.csv) | Fourteen visual checks. Coordinates u, v are zero-based offsets inside the relevant crop. Retain uncertain assignments on the S4 eastern panel. The director reviewed the plates after the initial search. This review includes checks of proposed alternatives. |
| [Graticules](outcrop-controls.csv) | For each printed line the nine entries are channel minima at offsets −4 to +4 pixels, taking the median over 20 consecutive orthogonal lines from `cut`. Each tick is the weighted mean pixel position with weights 255 minus this profile. Use two ticks independently for each axis. |
| [Summit triangles and graphic scales](outcrop-summits.csv) | First moments and inclusive bounds of the orange fill near the summit. The two dark segments at the recorded row have nominal midpoint separation 2 km. Divide by two for a 1 km check. |
| [Candidate and rejected shapes](outcrop-glyphs.csv) | Moments and inclusive bounds for each retained bright component before the dark-ring test, separately for three thresholds. Reject if fewer than 56 of 72 ring samples are dark. |
| [Blue square](outcrop-square.csv) | First moments for the labelled MD23 MC square. It is visually separate from the outcrop circles. |

The origin is the top-left **pixel centre**. X increases right and Y down. Native 8-bit JPEG RGB channels are decoded by Pillow. No resampling or colour management precedes the statistics. Registration uses the four interior graticules on each plate. The MD23 and P5 projections are conditional on the close match of common markers to S4, checked against a historical datum alternative in the audit.

The following windows give the exact coordinates of the review crops as (`left, top, width, height`).

| Plate | East | West |
| --- | --- | --- |
| MD23 | 1198, 1185, 698, 420 | 123, 1279, 698, 420 |
| S4 | 1430, 1275, 640, 470 | 227, 1409, 640, 470 |
| P5 | 760, 642, 534, 422 | 113, 768, 425, 342 |

## Reproduction

Use the tested repository environment from the root. The ordinary checks use no original images.

```sh
python -m benchmarks.pelee_outcrops --verify
python -m benchmarks.pelee_outcrop_plot --verify
python -m pytest -q tests/test_pelee_outcrops.py
```

The first command compares all tables to the offline source moments. The plot check also compares the current rendered bytes, which can depend on installed graphics libraries and fonts. Omitting `--verify` deliberately regenerates the tables or plot.

For original-source inspection, obtain these exact versions under the applicable access terms. Run the following outside any public data directory for the downloads and crops. The commands use the repository root for module imports.

```sh
work=$(mktemp -d)
curl -fL 'https://ars.els-cdn.com/content/image/1-s2.0-S0377027323001300-gr1_lrg.jpg' -o "$work/md23.jpg"
curl -fL 'https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-025-01795-3/MediaObjects/445_2025_1795_MOESM1_ESM.pdf' -o "$work/phreatic.pdf"
curl -fL 'https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-mmc1.pdf' -o "$work/p5.pdf"
python -m benchmarks.pelee_outcrop_source --md23 "$work/md23.jpg" --s4 "$work/phreatic.pdf" --p5 "$work/p5.pdf" --cards "$work/crops"
printf '%s\n' "$work/crops"
```

Append `--ign /path/to/IGN/extraction` with the [pinned D972 files](../martinique-2026/README.md) to remeasure the modern names. Add `--refresh` only to regenerate the measured source tables deliberately. Manual labels and the second reading remain editorial inputs. The unmarked crops have overlay companions. Pink crosses mark the projected S3 positions, green points the detected white circles and red points the failed ring tests at the central threshold. Keep the originals and local crops outside the checkout. The distributed diagram is newly drawn from the above factual measurements, over the cited IGN high-water line.
