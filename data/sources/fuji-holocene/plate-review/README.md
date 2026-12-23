# GSJ fallout map readings

The seven plates below contain **365 field marks across six distinct maps**. The Ōsawa plate of 2016 reproduces the 2014 marks. Its 57 cards carry the earlier IDs to prevent double counting. Each numbered panel and card is a project annotation of a Geological Survey of Japan (GSJ), AIST figure. [GSJ website terms](https://www.gsj.jp/license/license.html) apply to the source material.

Start with a publication and figure or the ID prefix. The last three digits locate a mark on its numbered panel. Each reading index links every ID to the unmarked and marked views at three times native scale and gives the transcription, the station crosswalk, any disagreement and the action. The companion [map registration ledgers](../../../audits/fuji-osawa/map-registration.csv) and [eastern controls](../../../audits/fuji-s18/east-review/map-registration.csv) report position checks.

| Source and reading index | Unit | Marks | Centroid / manual | Plain | Numbered |
|---|---|---:|---:|---|---|
| [YA14-O, 2014 Fig. 21](YA14/README.md) | Ōsawa | 57 | 54 / 3 | [Original](YA14/original.png) | [IDs](YA14/numbered.png) |
| [YA14-O, 2016 Fig. 10](TA16/README.md) | Ōsawa, reprint | 57 | same picks | [Original](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) | [IDs](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) |
| [YA20-O, 2020 Fig. 16](YA20/README.md) | Ōsawa | 88 | 85 / 3 | [Original](YA20/original.png) | [IDs](YA20/numbered.png) |
| [TA16-F11, 2016 Fig. 11](F11/README.md) | S-22 | 45 | 38 / 7 | [Original](F11/original.png) | [IDs](F11/numbered.png) |
| [YA20-F31, 2020 Fig. 31](F31/README.md) | S-18 | 64 | 58 / 6 | [Original](F31/original.png) | [IDs](F31/numbered.png) |
| [YA20-F32, 2020 Fig. 32](F32/README.md) | S-19, correlation check | 14 | 12 / 2 | [Original](F32/original.png) | [IDs](F32/numbered.png) |
| [YA20-F38, 2020 Fig. 38](F38/README.md) | S-22 | 97 | 85 / 12 | [Original](F38/original.png) | [IDs](F38/numbered.png) |

## What the marks mean

The measured point numerals give bed thickness in centimetres. Curves and their labels give mapped isopachs. The latter cannot supply a reading at an unmeasured site. A printed 0 does not establish a local detection limit. The visible field dot, its associated label, a nearby compiled station and the layer assignment are four separate checks. A repeat is counted only once. The case ledgers retain decisions on the physical observations.

Yamamoto’s 2014 [OFR 606](https://www.gsj.jp/data/openfile/no0606/openfile-606.pdf), the 2016 [Geological Map of Fuji Volcano](https://www.gsj.jp/data/MISC/PDF/GSJ_MAP_MISC_012_2016_D.pdf) and the [2020 synthesis](https://doi.org/10.9795/bullgsj.71.517) have distinct editions. [Source digests](../upstream.json) identify the PDFs. The [Ōsawa](../history/osawa-plates.json) and [eastern](../history/east-plates.json) receipts give PDF page numbers, image dimensions and checksums on the native luminance. The unmarked images preserve the decoded 8-bit luminance pixels at source dimensions. White padding on the edge of an enlargement lies outside the source figure.

Positions are measured rightward and downward from the image corner. The centre of the first pixel is (0.5, 0.5). For isolated dots, the replay calculates the centre of a four-connected component in a 30 × 30 pixel window at luminance below 100 (Ōsawa) or 110 (eastern). Intersections with other print sometimes require visual centres. The 2014 and 2016 Ōsawa pairs are checked separately for local agreement. Even a subpixel match between two publications cannot establish geographical accuracy.

## Readings requiring particular care

* The [Kōfuji review](../../../audits/fuji-s18/east-review/README.md) explains why [the 80 cm minimum](F31/YA20-F31-009.png) belongs to Loc. 173. The [430](F31/YA20-F31-022.png) and [8](F31/YA20-F31-055.png) require additional evidence.
* The [Ōsawa audit](../../../audits/fuji-osawa/README.md) compares the isolated [72](YA20/YA20-O038.png) and [16](YA20/YA20-O082.png) with both earlier maps. The two earlier 60s at [015](YA14/YA14-O015.png) and [019](YA14/YA14-O019.png), [9](YA20/YA20-O019.png), [400](YA20/YA20-O028.png) and [0](YA20/YA20-O085.png) remain outside the principal data.
* The [S-22 audit](../../../audits/fuji-s22/README.md) distinguishes marker displacement from an additional exposure, for example [Loc. 43](F38/YA20-F38-072.png). Historical northern readings are vulnerable to reassignment against the younger Lake Yamanaka sequence.

## Reproduce the cards

Use the project environment and the repository root. The [atlas program](../../../../benchmarks/pacific_fuji_plates.py) verifies the source inventory, ledger joins, image digests, marker alignment and [output byte inventory](digests.json). The first command replays from the retained panels. The second also checks the original PDFs with Poppler `pdfimages`, including the dot centroids. Set the three file variables to the exact editions cited above. Annotation bytes can depend on the local Pillow, FreeType and compression libraries.

```sh
python -m benchmarks.pacific_fuji_plates --verify
python -m benchmarks.pacific_fuji_plates --verify --paper YA14 "$YA14" --paper TA16 "$TA16" --paper YA20 "$YA20"
```
