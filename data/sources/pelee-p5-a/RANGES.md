# Montagne Pelée P5 · source of the twelve distance checks

G. Carazzo, A. Michaud-Dubuy, V. Bellier and B. Vittecoq (2025), [*Dynamics of tephra fallout and column collapse during Plinian eruptions of Mt. Pelée volcano (Lesser Antilles): The 2.5 ka cal BCE P5 eruption*](https://doi.org/10.1016/j.jvolgeores.2025.108295), Journal of Volcanology and Geothermal Research 461, 108295. The [Crossref record](https://api.crossref.org/works/10.1016/j.jvolgeores.2025.108295) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the version of record from 17 February 2025. Derived readings and original diagrams here measure or reinterpret these figures. Keep the source and attribution with the derivatives. The downloads and local inspection crops are unnecessary for the offline checks.

[Source-table readings](table-s1.csv) · [Fixed visual coordinates](range-anchors.csv) · [Design](../../audits/pelee-p5-a/RANGE-PROTOCOL.md) · [Results](../../audits/pelee-p5-a/RANGES.md) · [Source reader](../../../benchmarks/pelee_p5_source.py)

## Source order

1. [Supplementary information, Table S1, p. 2](https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-mmc1.pdf#page=2). Read all twelve rows manually and compare to the PDF text layer. The heading concerns sampling for grain-size analysis. The sample number and site number are separate. The field headed distance from the vent is in kilometres, printed to one decimal place. Altitude is in metres and thickness in centimetres. A bulk sample describes the sampled material. Completeness of a particular preserved section remains to be assessed separately.
2. [Main Fig. 2, F2](https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-gr2_lrg.jpg). Native large JPEG, 2368 × 2186. Use the numbered, asterisked white circle for each sampled site. The separate unstarred circles, outlined triangles, diamonds and squares add no Table S1 rows. [Supplementary Fig. S2](https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-mmc1.pdf#page=4) points to Fig. 2 for the sample locations and identifies the P5B sample at location 232.
3. [Supplementary Fig. S1, S1, p. 3](https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-mmc1.pdf#page=3). Native JPEG object 35 in the same PDF, 2357 × 2567. This is the general register of outcrops bearing Pelée deposits. See [the comparison to two other editions](../pelee-1902-may-2/OUTCROPS.md) for the exact stream and interpretation. Reuse the checked graticules and orange marker with independent source verification.
4. The [modern reference point and waterlines](../martinique-2026/README.md) come from © IGN, BD TOPO® 3.5 D972, edition 15 June 2026, Licence Ouverte 2.0. Use `DETAIL_OROGRAPHIQUE` record 49 for the named volcano. This release describes the contemporary terrain. It cannot specify the vent or shoreline of the P5 eruption.

The [registered design](../../audits/pelee-p5-a/RANGE-PROTOCOL.md) pins the two publisher files and both primary data tables before the global distance test. The source reader compares those exact bytes and validates the station order. The article title uses the mixed dating expression printed above. Table S1 does not provide an absolute date per site.

## What the maps contribute

The [controls](range-controls.csv) record the graticules of each map using the [nine-pixel profile procedure](../pelee-1902-may-2/OUTCROPS.md). X increases right and Y down, from the centre of the top-left pixel. Each map has independent fits through E696000 and E706000, N1638000 and N1628000. Interpret as WGS 84 / UTM zone 20N, EPSG:32620. Shared numbered positions and the [datum check against S4](../../audits/pelee-1902-may-2/OUTCROPS.md) support this working choice. The supplementary S1 caption alone leaves the datum open.

[Summit and scale controls](range-summits.csv) record orange fill moments and the inclusive horizontal extents of the two black portions of each bar. Those portions' centres are a nominal 2 km apart. Dividing the measured separation by two gives 997.0 m on F2 and 999.4 m on S1. A scale-bar check cannot establish absolute station accuracy.

The [visible fill readings](range-fills.csv) use all channels at least 228 in the native RGB JPEG. Search the 103 × 103 pixel window around each primary integer location. Keep four-connected components of 160–800 pixels. Use the nearest centroid within 15 pixels. The rank is local to this graphic and has no bearing on the identity of the field station.

* At **194**, F2 has a clear circle. S1 shows an upper arc close to the number and another circle below, near 56. Take the upper position for the main comparison. The bright-fill alternative falls on the lower candidate.
* At **218**, a downward triangle covers the lower right part of the F2 circle. Use the visible circle geometry for the main position. The bright-fill alternative moves northwest. S1 supplies a separate clear view.
* **229** is clear in both maps. S1 has neighbouring 119 and 94 labels. The director independently confirmed the reading of sample 8 as 229, A, Bulk, 10 m, 9.4 km, 32 cm. Sample 9 reads 232, B, Bulk, 44 m, 8.1 km, `>200` cm. Keep the inequality and phase. No distance row was discarded.
* **251** is a warning separate from the twelve sites. Two readers find the same number near Basse Pointe on F2 and just west of number 88 on S1. It cannot be given a shared coordinate by label alone. The additional 84 and F2 letter e checks compare neighbouring geometry. No identity between e and 245 is assumed. Context-only markers have no Table S1 distance.

This packet evaluates a location test only. Neither the distance calculations nor any omission is a thickness admission rule.

## Replay

From the repository root in the tested environment, the numeric audit takes about 25 CPU seconds. It is deterministic and needs no network access.

```sh
python -m benchmarks.pelee_p5_range --verify
python -m benchmarks.pelee_p5_box_check --verify
python -m benchmarks.pelee_p5_plot --verify
python -m pytest -q tests/test_pelee_range_geometry.py tests/test_pelee_p5_range.py
```

Omit `--verify` in these three modules for an intentional rebuild in that order. A change to font or graphics libraries may affect the plot bytes separately from the tabulated evidence.

To verify the original files against the recorded measurements, also install Poppler's `pdftotext` executable. The publisher PDF has a usable text layer on p. 2. The code uses Poppler for the table and the original JPEGs for the maps. Save local inspection material outside the checkout.

```sh
work=$(mktemp -d)
curl -fL 'https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-gr2_lrg.jpg' -o "$work/F2.jpg"
curl -fL 'https://ars.els-cdn.com/content/image/1-s2.0-S0377027325000319-mmc1.pdf' -o "$work/SI.pdf"
python -m benchmarks.pelee_p5_source --f2 "$work/F2.jpg" --si "$work/SI.pdf" --cards "$work/crops"
printf '%s\n' "$work/crops"
```

Each 275 × 215 pixel crop has an unmarked original and an annotated copy. Orange marks the primary integer reading and a blue ring marks the fill centroid. S1 and F2 show apparent 251 labels in different parts of the island. Inspect each parent figure in full for context. Adding `--refresh` to the source reader deliberately rebuilds only the measured fills, controls and summit records. Keep the signed primary tables immutable.
