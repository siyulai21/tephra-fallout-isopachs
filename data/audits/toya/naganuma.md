# Naganuma gravel pit, Hokkaido

[Nojo et al. (2008), pp. 307–323](https://doi.org/10.15080/agcjchikyukagaku.62.5_307) expose the Kitanaganuma succession at the Yamaura gravel pit. Their measured column E (Fig. 8, p. 312) labels the discrete ash bed **sp-6 (Toya)** between silts. Their Table 2, Figs. 11–12 and accompanying identification compare the glass, including the dominant pumice-type shards, chemistry and mineral assemblages. The bed lies below sp-4 (Aso-4) and above sp-7 (Kc-Hb). The secondary material discussed at sp-1 and sp-2 is higher up. Both contacts of sp-6 are shown and neither carries an erosion symbol. Use one locally complete, undifferentiated distal observation, **N08-E**. No particular eruptive pulse can be isolated. Neither a thin lens nor a correlation line in another column supplies a second measured section.

## Reproducing the bounds

Use the [journal PDF](https://www.jstage.jst.go.jp/article/agcjchikyukagaku/62/5/62_307/_pdf) (SHA-256 `223744c9c260fe1f0e70c064c087cb297bc2b46199c8fe5896698d23d95d3d24`). All pixels below are relative to each crop, measured right and down from the upper left. Render with `pdftoppm -f P -l P -singlefile -scale-to S -x X -y Y -W W -H H -png`.

| Figure | P | S | X | Y | W | H | Readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8, column E | 6 | 7200 | 3065 | 1550 | 1380 | 2150 | sp-6 top and base at y = 746 and 784 |
| 8, bar | 6 | 7200 | 2680 | 5290 | 310 | 910 | 0 and 5 m at y = 99 and 784 |
| 1, pit map | 2 | 6500 | 390 | 710 | 1660 | 1030 | E at (1009,598) |

The nominal scaled thickness is 500 × 38 / 685 = 27.7 cm. Allow five pixels at each end of the bed and the bar for the width of the ink and scan irregularity. Round the lower and upper estimates 500 × 28 / 695 and 500 × 48 / 675 outward to **20–36 cm**. The range measures reading uncertainty, with no correction for compaction in silt.

## Position

Fit two affine functions of pixel x, y and a constant by least squares to the Fig. 1 corners NW (70,58), NE (1626,63), SE (1624,1001), SW (70,984). Set west and east to 141°42′37″ and 141°44′15″ E, north and south to 43°00′50″ and 43°00′09″ N. The marker on the east edge of the pit gives **141.7267° E, 43.0073° N**.

Check the unstated datum using [GSI standard tiles](https://maps.gsi.go.jp/#15/43.0073/141.7267/) at zoom 15, columns 29283–29285 and rows 12038–12040. The road intersections by heights 24, 30 and 63 at approximately (310,543), (482,177) and (1172,555) project to mosaic pixels (43,407), (113,264) and (394,409), within about 15 m of the modern intersections (44,410), (112,261) and (397,407). Interpreting those bounds in the old Tokyo datum would instead move the site about 88 pixels west and 78 north. Use the modern fit with roughly 50 m uncertainty for map age, marker width and registration. The NGA-1 borehole is about 11 km west, an independent section.
