# Pinatubo 1991 field sections on separate layer maps

[Phase register](../../inputs/pinatubo-1991-layer-c-phases.csv) · [Single-field survey](../../inputs/pinatubo-1991-layer-c-expanded-reported.csv) · [Source plates and hashes](../../sources/pinatubo-1991/sources.json)

The unit of observation is a physical section. Retain each disjoint bed once in the register. For an incomplete section the single-field minimum is the sum of positive lower endpoints from the same section and visit. A ceiling on an individual component supplies no positive endpoint. Use the anchor coordinate, never the mean of neighbouring sites. All matches below are within one study. No mapped contour was sampled.

## Koyaguchi, Figure 3

[Chapter and captions](https://pubs.usgs.gov/pinatubo/koya/index.html) · [A and B](../../sources/pinatubo-1991/context/koyaguchi-figure-3ab.gif) · [C1 and C2](../../sources/pinatubo-1991/koyaguchi-figure-3.gif) · [Withheld markers and offsets](koyaguchi-overlay.csv)

All four panels repeat the same 52-marker layout. For each of A, B and C2, fit a two-dimensional affine transform from the raw dot centres to the C1 frame by ordinary least squares. Withhold each station in turn. Use the [early symbols](../../sources/pinatubo-1991/context/precursor-thickness.csv) and [climactic symbols](../../sources/pinatubo-1991/koyaguchi-figure-3.csv) by station number, including zeros and unreadable values as location controls only. Distances refer to C1 pixels. Each prediction recovers its own marker as unique nearest neighbour in both directions.

| Panel | Raw Δx, Δy from C1 (px) | Median held gap | Largest held gap | Closest other C1 dot |
|---|---|---:|---:|---:|
| A | +1…+7, −6…0 | 0.856 | 1.648 | 6.063 |
| B | +1…+6, +360…+365 | 0.481 | 1.399 | 6.183 |
| C2 | 0…+3, +372…+374 | 0.641 | 1.962 | 6.154 |

The chapter's “Tephra-fall deposits” section places A below B and B below C1. Upper B and the first climactic lapilli overlap in eruptive timing, but the measured beds occupy different levels. B includes ash lofted from pyroclastic flows and smaller blasts that the authors could not separate. Keep B intact. Figure 3 reports millimetres. Parentheses denote Listanco's June survey and the other values are from December. Rain, erosion and compaction may affect the preserved package. The authors sometimes replaced a reduced December C2 with the June measurement. At K-26 and K-41 the June C2 alone gives 8 cm, compared with December A+B+C1 of 7.5 and 8 cm. Keep the June constraint once at each position, retaining both visits separately in the register. At K-11 retain only B in this survey because C may repeat CAB 2.

This restores **six A and 33 B measurements at 34 positions** to the same-visit minima. Ten positions use June and 24 use December. The offset ledger's contribution column identifies only the restored readings. Blanks supply no new thickness. K-28 gives 2 + 5 + 16 + 15 = 38 cm. K-39 gives more than 12.4 cm, preserving the original C2 lower bound. The [earlier reading review](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/pinatubo/READINGS.md) supports 15 mm B at K-31 and 3 mm A at K-42, with respective package minima of 17.8 and 20 cm. The alternative readings would give 16.8 and 20.2 cm. Figure 3 has no D panel and establishes no final sequence totals.

## Paladio-Melosantos and colleagues, Figures 3, 6, 7 and 13

[Field methods and captions](https://pubs.usgs.gov/pinatubo/paladio/index.html) · [A, B and D markers and close-ups](other-phases/README.md) · [C markers and close-ups](VISUAL-CHECK.md) · [Accepted links and pixel offsets](paladio-overlay.csv)

Figure 3 distinguishes field circles from the two earlier surveys' squares. Figures 6, 7 and 13 use that key. Open circles on Figure 7 may already include A or B. Match filled field circles only. Retain the original chronology, bounds and uncertainty. The inferences below concern common field locations. They provide no precise visit date or final top contact. The authors exclude recognizable secondary material from D but cannot always distinguish fine secondary ash. Proximal B may include surge material. Keep these qualifications on the preserved local minima.

**Registration.** Start with the [A, B and D graticules](../../sources/pinatubo-1991/context/phase-graticules.csv). Transfer the native dot centres to Figure 7 with x = 40 + (longitude − 120) × 874 / 0.75 and y = 23 + (15.5 − latitude) × 600.5 / 0.5, before coordinate rounding. Origin is the top left. One pixel is approximately 92 m. Independently align dark features and blue drainage on each source image to the Figure 7 base. The two contrasts are (192 − blue) / 150 and (blue − red) / 52 on 8-bit RGB, each clipped to [0,1]. No reported thickness enters either transform.

The following coefficients give Δx = ax + by + c and Δy = dx + ey + f in Figure 7 pixels. Add these corrections to the graticule positions. For links between two other panels apply both corrections in the common frame.

| Source | Contrast | Retained patches | a | b | c | d | e | f |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fig. 3 | dark | 11/12 | −0.00135 | 0.00332 | −0.60059 | −0.00301 | 0.00182 | 0.47127 |
| Fig. 3 | water | 61/65 | −0.00066 | 0.00341 | −1.46209 | −0.00213 | 0.00146 | 0.12846 |
| Fig. 6 | dark | 30/32 | 0.00003 | 0.00358 | 0.31674 | −0.00373 | 0.00287 | 0.74250 |
| Fig. 6 | water | 111/111 | 0.00071 | 0.00367 | −0.60502 | −0.00353 | 0.00250 | 0.13345 |
| Fig. 13 | dark | 32/33 | −0.00023 | −0.00021 | 0.19982 | −0.00098 | 0.00282 | 0.83410 |
| Fig. 13 | water | 112/115 | −0.00040 | 0.00039 | 0.20464 | −0.00117 | 0.00228 | 0.42253 |

To repeat the registration, resample each contrast bilinearly into the Figure 7 frame. Take 74 × 74 pixel patches centred on multiples of 80 beginning at (80,80), more than 40 pixels from the bottom and right edges of the overlap. Require standard deviation at least 0.026 and normalized zero-mean cross-correlation at least 0.45 within ±11 pixels. Reject search-edge peaks. Refine the peak by a three-point parabola along each axis. Regress the offsets against x, y and a constant three times, retaining patches with residual below 1.5 pixels after each fit. The table rounds coefficients for display.

**Selection.** Compare each field circle with all indexed positions in the other panel, including unreadable competitors and Figure 7's Table 2 triangles. For the accepted links native crops show corresponding survey symbols. Require reciprocal nearest neighbours with gaps ≤3 dark and ≤3.5 water pixels and a dark runner-up at least 4.5 pixels away in both directions. These are registration checks against field circles approximately 4–5 pixels across. They do not establish GPS precision. The ledger records the component position minus its anchor after registration, and the smaller of the two directional rival distances. Choose the Figure 7 location when present, otherwise Figure 6. Leave all original picks in the source ledgers.

The **71 links** (nine A, 43 B and 19 D) give **54 shared sections** with 39 pairs, 13 triples and two four-bed groups. Dark gaps have median 1.218 and maximum 2.522 pixels. Water gaps have median 1.772 and maximum 3.451 pixels. The nearest competing dark and water positions are 4.840 and 4.446 pixels away. The following cases illustrate the decisions.

* P7-093 and P7-094 preserve 51.5 and at least 43 cm respectively. At P7-094 the 7 cm A, 4 cm B and 12 cm D readings lie 2.12, 1.26 and 0.66 dark pixels from the >20 cm C dot. The [five-marker layout test](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/pinatubo/marella.csv) independently distinguishes the adjacent columns. Keep the photographed P7-096 assembly once. Its D observation was made before the late ash ended.
* P7-082 gains P3-027 and P6-090 to give 25.5 cm. P7-074 gains P3-031 and P6-097 to give 18.1 cm. With P7-094 these replace the three earlier choices of only the stronger A or B reading at a rounded-coordinate tie.
* At Gumain the nominal 410 m between P6-068 and P7-099 falls to 2.253 dark pixels and 3.063 water pixels. The closest alternative is over 28 pixels away. P13-051 is 0.385 dark pixels from the C dot. Use the mapped 23 + 32 + 1 = 56 cm once. Figure 4C on 28 June gives 23 + 31 cm for B and C. Keep the 1 cm discrepancy as a [photographic alternative](section-alternatives.csv). No photograph is a second fitted site here.
* At San Felipe P7-072 takes A and D. P6-077 is closer after registration than the square P6-078, but the B label remains unresolved. At P7-066 retain the C ceiling in the register and use only the 1 cm positive D reading for the minimum. P6-114 and P13-063 give at least 1.3 cm. Nearby P7-080 may repeat the SAZ triangle. At Santa Catalina P6-125 and P7-149 support 5.8 cm by the maps. The earlier photograph with 0.8 cm of basal silt remains a separate alternative.
* P3-013/P13-046, P6-040/P7-053, P6-123/P7-127 and P6-135/P7-132 miss one or both tolerances. P3-022 has a rival too close to P7-091. P7-164 is an open circle. P6-098 is 6.26 dark pixels from P7-081. No pairing follows from the same town name or a positive label on its own.

After grouping, 467 component rows retain 292 section or visit IDs and 290 positions. The single-field survey has 268 distinct positions. Of 229 lower bounds, every one is fitted at its stated minimum. The remaining 18 measurements, 15 intervals and six ceilings retain their original qualifications.
