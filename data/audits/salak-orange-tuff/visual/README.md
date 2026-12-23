# Orange Tuff · check the readings by eye

[Unmarked plate](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Numbered plate](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Any ID to its card](index.md) · [Candidate decisions](../marks/README.md) · [Review ledger](../marks/localities.csv) · [Registration and worked coordinates](../registration/README.md)

To inspect one pair of nearby markers, open [A082](a-09.svg) and [B043](b-05.svg). The three digits after each letter identify the transcription order on their respective panels only. The readings are **140 cm of deposit** and **2.1 cm of maximum lithic diameter**. They differ by 31 m in the terrain registration. The plotted features could represent nearby sites. The two quantities must stay separate.

1. Use the [numbered copy](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) at full resolution. It preserves the original image size inside a 27 pixel margin. Column letters advance every 300 source pixels from the left and row numbers every 300 pixels from the top. These grid letters are separate from the leading A or B in an ID. The [index](index.md) records each marker’s square.
2. Each label points to an open ring centred on the recorded pixel. The overlay leaves every original pixel below grayscale 98 unchanged, so a line can disappear behind dark print. Each label has space clear of the printed ink. Four pairs of leaders cross in the southern group of panel a. Blue distinguishes A049, A081 and A088 from their neighbours. Orange flags assignments for particularly close review. Purple identifies historical squares and non-quantitative records. Green and violet distinguish the other a and b readings.
3. Open the ID’s sheet. Each card carries a 149 × 97 pixel unmarked crop and its threefold enlargement from the same embedded RGB data. Four short marks outside the enlargement indicate the central pixel, (74, 48) within the native crop. The small original is exact at native display scale. Some viewers smooth the enlarged view. [Crop bounds and raw RGB hashes](cards.csv) allow lossless extraction directly from the [source](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive). The printed key lies between the panels of that source.
4. Read each label with the neighbouring symbols before comparing the two transcripts. Our `anchor only` entries locate ambiguous print. A046 shares A045’s inspection position. A second station has not been established there. B017 and B020 are further unresolved examples. Displayed coordinates of other marks are chart estimates. Their decimal places allow comparison with the [position table](../marks/positions.csv).

### Readings that deserve comparison

| Check | Cards |
|---|---|
| Historical squares and an unquantified presence | [A001, A004, A005](a-01.svg) |
| Printed zero | [A026](a-03.svg) |
| Overprint near `>230` and `300` | [A045, A046](a-05.svg) |
| Rotated numeral and a nearby lithic dot | [A051](a-06.svg) and [B024](b-03.svg) |
| Two 500 labels, the neighbouring 15 and the corresponding lithic doublet | [A061–A063](a-07.svg) and [B035–B036](b-04.svg) |
| Lithic labels 1.8, 0.7, 1 and 2 in the same small area | [B012–B020](b-02.svg) and [B021–B026](b-03.svg) |
| Greater-than lithic label and an open circle | [B031 and B038](b-04.svg) |

## Reproduce

The [annotation plan](labels.csv) fixes the positions of the boxes in the **original** pixel coordinates. It was laid out by minimizing leader lengths on blank patches, adjusting labels for legibility and inspecting the crowded groups. It is display information only. The [renderer](../../../../benchmarks/pacific_salak_visual.py) checks that labels cannot cover one another, dark ink or other centres’ leaders. The [receipt](receipt.json) hashes the raster after decoding and hashes each sheet after replacing its PNG data with their decoded RGB hashes. The [tests](../../../../tests/test_pacific_salak_visual.py) compare every embedded crop to its original pixels independently.

```sh
python -m benchmarks.pacific_salak_visual --verify
python -m pytest -q tests/test_pacific_salak_visual.py
```

For a separate rerender, replace `--verify` with `--out /path/to/directory`.

Original Figure 5 © Harpel and co-authors (2019), [Bulletin of Volcanology 81, 33](https://doi.org/10.1007/s00445-019-1292-y), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors credit Ma. Antonia V. Bornas for the underlying elevation model. Numbering, cropping, enlargement, annotations and interpretations added here. [Source details and rights](../../../sources/salak-orange-tuff/README.md)
