# Fujino · pumice at the old bend of the Okaparushi River

[Sekine et al. (2017), 名古屋大学年代測定研究 1, 92–97](https://doi.org/10.18999/nagubc.1.92) · [Nagoya University record](https://nagoya.repo.nii.ac.jp/records/26272) · [Hashes and earlier edition](taiki-provenance.json)

**S17-OKP1 adds a minimum of 20 cm** on the northern side of Shikotsu, about 23 km from the caldera centre. [Fig. 6, p. 94](https://nagoya.repo.nii.ac.jp/record/26272/files/092-097_2016.pdf#page=3) prints 20+ at trench OKP1. Retain one partial section for this short reach. The named Spfa1 fall package precedes two Spfl flow units. Individual fallout pulses remain unresolved.

## Which bed carries the bracket

The [earlier review](../core-stations-and-walls.md) withheld the reading because the heavy horizontal line at the bottom of 20+ could indicate a separate thin bed. Compare the three pollen diagrams at full resolution.

* **OKP1, Fig. 6.** The vertical line through the Spfa1 box is the left edge of the log. The bracket runs from the wavy upper edge of the paired diagonal strokes to the heavy horizontal line at their base. The label for sample 1 meets the same band. The **25** bracket starts below that line, enclosing a thin irregular contact and clay. Samples 2-1 through 2-3 pick out that lower interval. Keep the open limit printed against the upper band.
* **OKP2, [Fig. 7, p. 95](https://nagoya.repo.nii.ac.jp/record/26272/files/092-097_2016.pdf#page=4).** The same paired strokes mark SaA (火山灰) above SaB. Page 94 explicitly places the dated wood NUTA2-24376 in humic material immediately under Spfa1. The open strokes higher up differ from the paired strokes. The 125 cm bracket spans more than the fall. The small bracket near the date marker does not isolate Spfa1.
* **OKP5, [Fig. 8, p. 96](https://nagoya.repo.nii.ac.jp/record/26272/files/092-097_2016.pdf#page=5).** The Spfa1 box is beside the paired strokes immediately above the dark band of humic material. The paired pattern spans about 15 cm against the elevation ticks. Including the next stippled unit would increase the reading to about 35 cm. Its identity is uncertain. These alternatives at a nearby trench do not determine the thickness at OKP1. The approximately 3 m in §5 concerns material analysed below the fall.

Together the paired strokes, explicitly labelled ash and position above the dated horizon support the OKP1 identification. The [section and photograph, Fig. 5 and Photo 1, p. 93](https://nagoya.repo.nii.ac.jp/record/26272/files/092-097_2016.pdf#page=2) trace the same marker along the slope through **OKP3 and OKP4**. Both remain occurrences without an independent width. Withhold the overlying currents, intervening sand and gravel, and cross-bedded reworked pumice. At M, 500–600 m northwest, the authors describe the current over gravel. No isolated fall reading follows. Page 96 cites an earlier report of a forest below the fall at Fujinosawa without another keyed thickness.

## Position and duplicate check

Pages 92–94 put the trenches along a former meander beside a straightened channel in 藤野, Sapporo. Fig. 3 places the reach south of Route 230 in the valley west of the former campus. Fig. 5 shows five trenches along a single bank within the length of its 90 m bar. Use the east tip of the detached bend as the common locality proxy. Its separation from the straight channel, the position of the fork to the south and the nearby 164 m spot height agree with the field maps and the approximately 160 m ground level on p. 96. [GSI overview](https://maps.gsi.go.jp/#16/42.954263/141.312751/) · [Upper arc](https://cyberjapandata.gsi.go.jp/xyz/std/17/116986/48184.png) · [Lower arc and selected point](https://cyberjapandata.gsi.go.jp/xyz/std/17/116986/48185.png)

Read x=103, y=19 from the top left of the lower 256 px GSI tile, positive right and down. With u=(116986+x/256)/131072 and v=(48185+y/256)/131072, longitude is 360u−180 and latitude is atan(sinh(π(1−2v))) in degrees. Retain **141.312751° E, 42.954263° N** for replay. Allow roughly 0.2 km for the reach and map identification. The source gives no surveyed trench coordinates. The closest accepted site S020 (50 cm estimated) is 11.85 km away. The withheld Y00-003 (55 cm) lies 9.55 km away. Neither identifies this cut. Test omission of the OKP1 minimum in view of the earlier interpretation and sparse observations to the north.

## Search and local check · 1 January 2027 UTC

CiNii Research searches for オカパルシ, オカバルシ, 支笏 藤野沢, 支笏 降下軽石 札幌 豊平川 and 支笏降下軽石 札幌市 南区 藤野 led to the field paper and [channel works](https://doi.org/10.11475/sabo1973.45.52). No separate width table or station register surfaced. The [part 1](https://doi.org/10.32150/00003653) and [part 2](https://doi.org/10.32150/00003706) Kuttara–Shikotsu papers also became accessible. Part 1 Fig. 2 shows trees embedded in Spfa1 and Spfl at the [Bibi forest](PHASES.md#bibi-and-shirataki). The discussion of older falls and the Bibi tree photographs give no further independent Spfa1 thickness. The Naka-Shihoro sheet (§V.4, Figs. 10–11) groups Spfa1, En-a and reworked material in loam. The disputed [Katsui crosses](katsui-stations.csv) 13 and 20 still have ambiguous digits.

Keep the paper and local renders outside the repository. With the linked PDF, reproduce the map, bracket and two comparisons using PyMuPDF. The original numbered trenches are on leaf 2. Coordinates below are relative to each full page scaled to 1,400 pixels wide.

```python
import fitz
doc = fitz.open("092-097_2016.pdf")
boxes = {2: (141,755,673,1150), 3: (169,1370,462,1601),
         4: (170,182,400,500), 5: (155,175,482,427)}
for leaf, box in boxes.items():
    p = doc[leaf - 1]
    q = p.rect.width / 1400
    p.get_pixmap(matrix=fitz.Matrix(1/q, 1/q)).save(f"page-{leaf}.png")
    clip = fitz.Rect(*(v*q for v in box))
    p.get_pixmap(matrix=fitz.Matrix(4/q, 4/q), clip=clip).save(f"detail-{leaf}.png")
```
