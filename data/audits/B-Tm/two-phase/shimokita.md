# Shiriyazaki dunes, northeastern Shimokita

Two printed B-Tm thicknesses come from separately mapped sections. Treat the enclosed ash as locally complete at each cut. Neither log resolves P1 and P2. Identification relies on appearance and stratigraphy. Wind redistribution could thicken or erode the layer. Omit the two together and each in turn. Test a single locality range of 5–10 cm if their independence is disputed.

* **BT-SH07.** [Tanino (2000), pp. 472–474](https://doi.org/10.4116/jaqua.39.471), Figs. 1, 3–4. The asterisk locates the outcrop of the hairpin dune associated with blowout No. 7. Fig. 4 prints **5 cm** against key ② in Dune IV, above buried horizon D and below E. The schematic line widths need no conversion.
* **BT-SH01.** [Tanino, Hosono and Watanabe (2013), pp. 231–233, 243](https://doi.org/10.4157/grj.86.229), Figs. 1C and 2. Loc. 1 preserves **about 10 cm** of white ash in dune sand III, sample 20, below black sand ③. The 15 cm separation to ③ and 120 cm host sand thickness give no additional ash. Other nearby exposures have the ash within black sand and lack a separate numerical reading. [Nemoto (2021), p. 266](https://doi.org/10.15080/agcjchikyukagaku.75.4_266), Figs. 1–2, shows a nearly continuous bed and reports the same approximate thickness, citing Tanino et al. Count it once.

The mapped cuts are 0.77 km apart, with different succession heights and positions relative to the blowouts. The shared NU-966 basal date is quoted from the earlier study. It gives no independent confirmation of two sites. The nearest prior B-Tm entry, old-047, lies about 49.6 km from both. No station coordinate table was found in these reports. Only position comes from maps.

## Recovering the approximate positions

Use PyMuPDF at six pixels per PDF point, clip rectangles in points from top left. Pixels below increase right and down in the crop. Fit x and y separately by linear interpolation between Benten Island A and the north cape B. Target [GSI standard tiles](https://maps.gsi.go.jp/#14/41.424/141.455/) at zoom 14, 256 px, mosaic upper left tile (14627,6115), A (495,695), B (782,437). Invert Web Mercator. Allow roughly 0.2 km for drawing, coastline and reading uncertainty.

| Record | Leaf and crop | A | B | Outcrop | GSI px | E, N |
|---|---|---|---|---|---|---|
| BT-SH07 | 2, (212,96,386,247) | 206,650 | 740,169 | 594,441 | 703.53,582.90 | 141.4544, 41.4217 |
| BT-SH01 | 3, (220,72,458,270) | 53,985 | 1026,109 | 1039,372 | 785.83,514.46 | 141.4615, 41.4261 |

The 34.7 m spot at (400,624) in 2000 projects to (599,681) against (599,682). Fujishizaki at (1320,775) in 2013 projects to (869,633) against about (870,630). The 2000 scale bar of about 330 px per km disagrees with the geographic registration, which implies about 260 px per km. Prefer the independent terrain controls. The 2021 cross just south of the cape is consistent with the northern cluster. Neither the published images nor the GSI tiles are redistributed.

CiNii and J-STAGE searches on 28 December 2026 UTC included 白頭山苫小牧テフラ, B-Tm 砂丘, 尻屋崎 砂丘, B-Tm 青森 and B-Tm 泥炭. [Sapporo sample 2](https://doi.org/10.4116/jaqua.38.345), pp. 345–347, has 5–10 mm patches of unspecified vertical dimension. [Usu cores 1 and 6](https://doi.org/10.4116/jaqua.55.253), p. 262, contain glass concentrations without clear layers near 2.92 and 2.21–2.22 m. Exclude the separate 2 mm Ko-d and all three unbounded occurrences from numerical fits. Obtain original trench or core-face logs before assigning thicknesses.

| Public source | SHA-256 |
|---|---|
| [Tanino 2000](https://www.jstage.jst.go.jp/article/jaqua1957/39/5/39_5_471/_pdf/-char/ja) | 11f30448f6b786b7cadffa7b496127ddf5cbc3619d03a1dd69dbf9036030e5bb |
| [Tanino et al. 2013](https://www.jstage.jst.go.jp/article/grj/86/3/86_229/_pdf/-char/en) | 9e5a723f0541d79977e427240c4f8c37db28f229510817e8684128de8291dee5 |
| [Nemoto 2021](https://www.jstage.jst.go.jp/article/agcjchikyukagaku/75/4/75_266/_pdf/-char/ja) | ec1563276f4a31d06e3031163b88e4ee8dc30e8974f6004a1fe1c38ec6bf8b1a |

[Position checks](shiriyazaki-controls.csv) · [Station comparison](shiriyazaki.png)

## Field sensitivity and validation

The single field changes from **33.74 to 27.39 km³**. Measured block error rises from 0.735 to 0.838 and outer-quarter error from 0.531 to 0.635. The section fit gives about 2.70 cm at both sites. Both observations exceed that estimate. The joint volume falls from 29.08 to 25.43 km³, of which 21.62 remains unassigned. Neither dune identifies P1 or P2. Treat the pair as geographically dependent, with uncertain redistribution.

For comparison, the source survey on a 1,440-bearing, 385-radius grid gives 31.27 km³. Omitting No. 7 gives 31.11, omitting Loc. 1 gives 30.91, and representing the area by one 5–10 cm interval at No. 7 gives 30.95. Dropping both restores 33.93. The shift persists with either section alone.

[Full results and holdouts](../../../../eruptions/b-tm/README.md) · [Source ledger](shimokita.csv) · [Provenance](shimokita-provenance.json)
