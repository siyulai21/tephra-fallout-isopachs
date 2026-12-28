# White ash at Kokarumai and Hanzaki

**Three new Tōya measurements** bring the [reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/12cc05849f21596559eb24d18d4d1d60aebe6d0d/data/inputs/toya-terraces-reported.csv) and [fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/12cc05849f21596559eb24d18d4d1d60aebe6d0d/data/inputs/toya-terraces-fitting.csv) to 88 sites. The [phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/12cc05849f21596559eb24d18d4d1d60aebe6d0d/data/inputs/toya-phases.csv) has 79 complete and nine partial sections. [All nine Fig. 35 stations](rikuchu-ono.csv) · [Original figure](../../sources/toya/iwate/rikuchu-ono.png) · [Numbered map and columns](figures/rikuchu-ono-numbered.png) · [Checksums](terraces-provenance.json) · [Previous edition](outcrops-provenance.json)

## Field measurements

[Yoshida et al. (1987), Geology of the Rikuchu-Ono District, GSJ 05049](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_05049_1987_D.pdf#page=54), §VIII.5.1, pp. 47, 49–50, identify **WT** (白タフ) in the lower Takadate succession as clay-altered, fine white ash. They cite Machida et al. (1984) for the Tōya correlation and high-index orthopyroxene. See also [Machida et al. (1987)](https://doi.org/10.4116/jaqua.26.2_129) and the [Towada district report](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_05031_2005_D.pdf), §4, discussion of WT near Fig. 4.28. Use the published **local centimetre readings on p. 49**. The Towada regional estimate around 10 cm supplies no additional station.

| Field ID | Thickness and position (°E, °N) | Section evidence |
|---|---|---|
| RO87-88 | 15 cm at 141.5225, 40.2948 | 小軽米, Kokarumai. The cross-reference on p. 47 joins Fig. 34 and Fig. 35 site 88. Fig. 34 gives 15 cm of fine white ash under 60 cm of brown clayey ash below CP and over 40+ cm of ash containing rock chips. Exclude both host intervals. The authors describe the overall ash succession here as unusually thick for the area. Local concentration remains possible. |
| RO87-90 | 20 cm at 141.5017, 40.2964 | The text distinguishes the second measured WT locality and gives its distance. Only the map gives the station mark. Infer a complete visible marker from the authors' direct comparison of the same bed at nearby outcrops. They provide no individual contact log for 90. |
| RO87-05 | 5 cm at 141.8002, 40.2210 | 半崎, Hanzaki, in the neighbouring Kuji sheet. Fig. 35 shows WT enclosed by brown ash well beneath AP. The printed 5 cm takes precedence over the narrow drawn symbol. Use one local bed, separate from the larger, more northerly Taneichi and Uge sections. |

The enclosing sediment at 88 and 05 supports complete local marker recovery. The clay alteration limits transfer to original packing at all three. Keep all as undifferentiated distal ash. Neither the WT identification nor the local Takadate unit sequence identifies opening Unit 1 or separates the competing Unit 2 and later ash assignments in the [source review](kamikita.md). The records have no local eruption dates. The thickness and correlation come from the field descriptions, with preservation inferred here.

Footnote 9 on p. 49 credits Ōike for WT near the bus stop at **02** (長塚森ニツ屋向). It gives no thickness, contact spacing or detection threshold. Retain the occurrence in the [ledger](rikuchu-ono.csv). In Fig. 35, 99 and 96 have OP and AP without an identified WT bed. The descriptions at 18, 93 and 94 concern younger ashes, including Hachinohe and Nanbu pumice. None implies absent Tōya. Neither Fig. 34 nor the later regional terminology adds a second bed at 88.

## Why site 90 is west on this map

The Japanese text says 1.7 km **east** of Kokarumai. The site number **90** in Fig. 35 points to the dot **west** of 88. The map gives 1.78 km at azimuth 276°, in agreement on distance. Retain the actual numbered mark. A true east offset would give about **141.5425° E, 40.2948° N**, about 3.47 km from the adopted point. No matching symbol appears there. This second position remains a specific alternative. [The companion geological sheet](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_05049_1987_200dpi.jpg) shows the village and Yukiya valley in the northwest, with a separate Loc. 1 for older deposits. It does not resolve this direction conflict. A survey register could settle it. Omit 90 separately to test location uncertainty.

The published station numbers and distinct lithologic accounts support separate measurements. Sites 88 and 90 lie respectively about 20 and 21 km from the nearest preceding site, MI18-08. Hanzaki is 12.3 km south of MI18-11. Earlier coastal [stations](sanriku.md) describe separate exposures. Hokkaido T013 is Karumai in Atsuma, a different locality entirely.

## Map replay and checks

The text, tables and [GSJ catalogue](https://www.gsj.jp/Map/JP/geology4-5.html#05049) gave no coordinate table for these ash stations. Use only the missing positions from Fig. 35, p. 50. The [source credit and terms](../../sources/toya/README.md#rikuchū-ōno-field-logs) apply. Extract the original 1531 × 1481 pixel stencil by running the following with Poppler and ImageMagick.

```sh
pdfimages -f 55 -l 55 -png GSJ_MAP_G050_05049_1987_D.pdf i
convert i-000.png -negate -strip rikuchu-ono.png
convert rikuchu-ono.png -crop 930x595+570+735 +repage -sample 200% stations.png
```

Coordinates are indexed right and down from the full figure's upper left (0,0). Crosses locate logs. Dots locate sites in the text. The [review overlay](figures/rikuchu-ono-numbered.png) uses open 12 px radius rings of width 3 at each ledger pick, green for accepted and orange otherwise. I checked the printed IDs, WT labels and p. 49 readings a second time on 27 December 2026. The visual self-check again gave 15, 20 and 5 cm and showed the same unresolved direction disagreement.

The inset divides the two map sheets. Page 1 gives the western frame, 141°30′ to 141°45′ E, 40°20′ to 40°10′ N. Its top and bottom run about 636 px and the height is about 552 px. The 10 km scale bar spans 299 px, consistent with 21.2 km across and 18.5 km vertically. Use the [bilinear calculation](../shikotsu-1/taisho.md#survey-positions) with the following parameters, assuming Tokyo datum. The four corners determine the transform. The sample code below uses the linked function.

```python
frame = [(602,759), (1238,757), (608,1313), (1245,1307)]
print(position(670,896,frame,141.5,40+20/60))  # 141.52253, 40.29478
```

At roughly 33 m/px, the 10–16 px symbols span about 0.3–0.5 km. Hanzaki extends 138 px east of the frame, approximately 4.6 km into Kuji. [GSI standard tiles](https://maps.gsi.go.jp/#14/40.2948/141.5225/) at zoom 14 from tile 14631/6184 put 88 near (473,279) at the bend near the Yukiya River and 90 near (231,255) to its west. The Kokarumai label is around (517,178), about 0.8 km north-northeast of 88. From [tile 14645/6189](https://cyberjapandata.gsi.go.jp/xyz/std/14/14645/6189.png), 05 falls near (125,126), roughly 0.4 km northwest of the 半崎 label at (170,150). These checks support locality-scale placement only. Allow about 1 km at 88, 1.5 km at the extrapolated 05 and a similar allowance at 90 in addition to the directional conflict.

## Search limits

The 27 December 2026 search included 洞爺火山灰, 洞爺テフラ, 白タフ, 高館, 半崎, 小軽米, Toya tephra terraces and Toya tephra marine core in CiNii and the GSJ district catalogues. Searching the local WT alias recovered this account outside the [prior inventory](README.md#locality-reconciliation). Follow-up searches for the locality and marker did not supply a surveyed pair. GSJ 05022 uses Tōya for terrace age, 05030 cites the 青撫山 succession in the Towada area and 06068 invokes the marker for regional stratigraphy. The searched passages yielded no further station thickness. The 06068 Fig. 44 field columns, after comparison with the earlier Onikobe sites, remain a lead. The [Ōnodai article](https://doi.org/10.5026/jgeography.100.7_1077) again returned HTTP 503.

[Chen et al. (2025), Table 2 and §3.3](https://doi.org/10.1016/j.palaeo.2025.113219) correlate U1424A at 463 cm. The [IODP register](https://publications.iodp.org/proceedings/346/105/105_t3.htm) gives 0.5 cm for 1H-4, 25.8–26.3 cm. There is still no secure join across depth scales. The separate older hole and [earlier offshore decisions](README.md#additional-terrace-and-offshore-comparisons) stand. No new distal pulse separation emerged.

## Survey sensitivity · 27 December 2026

The published Steered Phase Shapes volume rises from 38.11 to **38.34 km³**. The diagnostic volume shifts from 38.11 to 38.33 km³. Omitting site 90 gives 37.86 km³. Using the eastward alternative (141.5425° E, 40.2948° N) at 90 gives 38.38 km³. The mapped position better matches the numbered figure. The field gives 9.4 cm at the preferred position against 20 cm observed.

All three [measured negative log scores](../../../eruptions/toya/results/steered-phase-shapes/README.md) improve slightly. Distal loss falls from 0.916 to 0.906. Contour support remains limited.

Diagnostic refits use the same SPS policy and segmented thinning on 1,440 angles and 385 radii. They test sensitivity to field choices. Survey revisions can also change the holdout groups. Lower loss is better.
