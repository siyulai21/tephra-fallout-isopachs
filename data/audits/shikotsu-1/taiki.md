# Spfa-1 in Taiki and the adjacent Tokachi districts

**17 additional beds** bring the [survey](../../inputs/shikotsu-1-taiki-reported.csv) to 433 sites. Four have printed thicknesses, including the primary fall below a dune at Memu. Thirteen have intervals read from scaled columns. The [ledger](taiki.csv) also records 49 holds. The [phase register](../../inputs/shikotsu-1-phases.csv) keeps one certain Spfa-1 package per new section. The contacts bracket that local bed. A complete bed can record just a subset of the eruption.

[Fitting inputs](../../inputs/shikotsu-1-taiki-fitting.csv) · [Source credits](../../sources/shikotsu-1/README.md) · [Checksums](taiki-provenance.json) · [Earlier survey](kamisatsunai.md) · [Results and withheld scores](../../../eruptions/shikotsu-1/README.md) · [Shiomi phase check](PHASES.md#shiomi-cliff-and-the-southern-shikotsu-logs--29-december-2026)

## Inspect an entry

Read the [Matsui et al. (1974) report](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02064_1974_D.pdf#page=37) with the [Fig. 22 legend](../../sources/shikotsu-1/taiki/fig22.png). The 1974 codes after `TK74-` identify field logs. Ledger data row 1 is card 01. Open the [station plate, Fig. 43](../../sources/shikotsu-1/taiki/fig43.png) and [numbered copy](figures/taiki-map.png) for cards 01–65. The station marks are crosses. Shared rings identify unresolved repeats. Cards 06 and 40 have no secure cross. Card 66 uses a separate map.

| Card numbers | Fig. | PDF leaf | Original | Contact markers | px per metre |
|---|---:|---:|---|---|---:|
| 01 | 22 | 41 | [Panel](../../sources/shikotsu-1/taiki/fig22.png) | [Column](figures/taiki-fig22.png) | 256.5 |
| 02–09 | 23 | 43 | [Panel](../../sources/shikotsu-1/taiki/fig23.png) | [Columns](figures/taiki-fig23.png) | 265.5 |
| 10–15 | 24 | 44 | [Panel](../../sources/shikotsu-1/taiki/fig24.png) | [Columns](figures/taiki-fig24.png) | 399 |
| 16–28 | 25 | 85 | [Panel](../../sources/shikotsu-1/taiki/fig25.png) | [Columns](figures/taiki-fig25.png) | 273.5 |
| 29–45 | 26 | 46 | [Panel](../../sources/shikotsu-1/taiki/fig26.png) | [Columns](figures/taiki-fig26.png) | 221 |
| 46–59 | 27 | 86 | [Panel](../../sources/shikotsu-1/taiki/fig27.png) | [Columns](figures/taiki-fig27.png) | 265.5 |
| 60–63 | 34 | 52 | [Panel](../../sources/shikotsu-1/taiki/fig34.png) | [Columns](figures/taiki-fig34.png) | 213.5 |
| 64–65 | 41 | 89 | [Panel](../../sources/shikotsu-1/taiki/fig41.png) | [Columns](figures/taiki-fig41.png) | 244 |

The reading cards pair each original-pixel interval with a field label and station detail. Teal marks accepted readings. Orange marks holds. The triangles indicate the candidate span, including disputed picks. Use only accepted rows for thickness.

[01–09](figures/taiki-cards-01-09.png) · [10–18](figures/taiki-cards-10-18.png) · [19–27](figures/taiki-cards-19-27.png) · [28–36](figures/taiki-cards-28-36.png) · [37–45](figures/taiki-cards-37-45.png) · [46–54](figures/taiki-cards-46-54.png) · [55–63](figures/taiki-cards-55-63.png) · [64–65](figures/taiki-cards-64-65.png) · [66, Memu](figures/taiki-memu.png)

## Field decisions

The Japanese survey distinguishes the pale glassy Spfa-1 from the older Spfa-2 and local loams (pp. 31–32). Use the labelled interval between contacts. Omit frost mixing, loam, weathered dune sand and the older pumice. The printed columns mark the order of units and their scale. A sample number, terrace thickness or station label alone supplies no bed thickness. Searches for 支笏, 降下軽石, 層厚 and the field identifiers in GSJ and Hokkaido reports recovered the three direct matches below. The Urahoro, Shintoku and Yudonuma checks yielded no further secure pairs here.

* **25, 31 and 64.** [Akiba et al. (1975), Kamitoyoni, p. 21, Fig. 12](https://www.hro.or.jp/upload/29691/kushiro63.pdf#page=27) give 85 cm for 71B80802, 38 cm for 71B80902 and 16 cm for 71B81201-a. The 1974 log for 71B80902 runs off the bottom. Its visible extent cannot establish a base. Use the printed 38 cm alone. The preceding 71B80901 is a separate exposure.
* **Nozuka River.** The 1975 heading suggests Toyoni. The authors' p. 23 description specifies mid-Nozuka, as do the 1974 discussion on pp. 51–52, Fig. 41, and the location in Fig. 43. The 38 px in Fig. 41 give 15.6 cm, consistent with 16 cm. The Sakashita exposure in Fig. 44, p. 58 reuses the code in a different setting with disturbance. Leave it out.
* **Ishizaka and the coast.** At station 41 count 66B80801 down to the lamina above the loam. The nearby 39 (6380501 in the column, 638051 in the text) shows frost disturbance and 40 carries two logs on one cross. At coastal station 4 only 66B80708 exposes this marker. The adjacent 65D8031 supplies no additional reading. Use the field key for the damaged first digit at station 3. The separate marks and log numbers for 20/21 and 3/4 preserve two pairs of close observations. The shared, disturbed station 6 and open log at 17 remain on hold.
* **Repeat surveys.** Compare with all 416 previous survey coordinates and names, including Kamisatsunai, Chūrui and the GSJ fall archive. Ledger distances use the WGS84 ellipsoid. The closest addition, Aikawa 6873104, lies 637 m from KS79-07. The latter has a separate matching field mark 72101502 and a different interval (17–23 versus 76–85 cm). Keep those distinct. Hold the likely repeats in Fig. 34. Seek the field book for 638023 and 6610091. A similar code such as 638022 or 61C0901 cannot fix either position.

## Replay the measurements

Use the stored images with top-left pixel origin. For the 13 scaled beds let *d* be BaseY minus TopY and *h* the measured length of one metre in the table. Allow three pixels per break and four per metre of scale. Round 100(*d* − 6)/(*h* + 4) down and 100(*d* + 6)/(*h* − 4) up to centimetres. Card 01 gives 89 px at 256.5 px/m, hence 31–38 cm. These are reading limits. They exclude uncertainties in how the authors drew the sections.

On 28 December 2026 a second reader checked the 16 retained column ties against the plates, including the Nozuka discrepancy and open base. The field cross centres agreed within two pixels. This was an informed review. As a separate self-check, `RecheckY` averages the darkest tied rows within eight pixels of each break, counting pixels below 128 within 18 px either side of LogX. Each retained scaled endpoint agreed to within one pixel. On held rows these are inspection aids only.

Invert bilinear interpolation on the Fig. 43 frame with corners NW (780,1072), NE (1985,1063), SW (788,2177), SE (1999,2168). Match the [survey sheet](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_02064_1974_200dpi.jpg) at 143°15′–30′ E and 42°30′–20′ N. For fractional easting *u* and southing *v*, transform (143.25 + *u*/4, 42.5 − *v*/6) from Tokyo to WGS84 (EPSG 4301 to 4326, longitude first). Use the Bessel translation (−146.414, +507.337, +680.507) m. The datum correction shifts these sites about 427 m. Card 01 at (465,1010) gives 143.18085° E, 42.51226° N. The 10 km scale from x 1380 to 1976 near y 2517 implies 16.8 m/px. A four-corner affine comparison changes positions by at most 64 m. Allow roughly 300 m within the frame and 500 m for extrapolated positions. Stored digits preserve the calculation.

## Me-01 below the dune

[Kimura et al. (1972), p. 168, Figs. 9 and 10](https://doi.org/10.4116/jaqua.11.161) explicitly record **80 cm of primary Spfa-1** beneath 10 cm of loam. [Matsui et al., pp. 60–61, Figs. 48–49](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02064_1974_D.pdf#page=64) repeat the section with about 20 cm of loam. Both place redeposited sand above the loam. Exclude both cover units. The 60–70 cm discussion elsewhere on p. 168 concerns a different district. The 1974 caption points to Fig. 7, a regional terrace map. [Fig. 8, p. 14](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02064_1974_D.pdf#page=18) actually labels Me-01, as does Kimura's original.

[Card 66 and control plot](figures/taiki-memu.png) uses the dune centre at (658,576) on the 1336 × 994 px inset. The pointer ends on the west edge around (638,570). The following control pairs give Fig. 8 and sheet pixels in numbered order.

```
 1    85 540    2425 461       7   567 623    2782 787
 2   127 555    2451 495       8   697 637    2882 868
 3   161 471    2525 442       9   670 621    2869 840
 4   329 547    2624 597      10   705 506    2960 760
 5   579 534    2839 719      11   891 492    3122 848
 6   603 599    2828 782      12   549 604    2778 761
```

Least squares gives *X* = 0.8337894*x* − 0.5325476*y* + 2641.3855 and *Y* = 0.5306486*x* + 0.84566598*y* − 41.22867. The RMS residual is 1.54 px and the largest is 4.36 px. The predicted (2883.3,795.0) agrees with the separately picked centre (2884,795) on the 5163 × 4012 sheet. Apply the same geographic calculation with sheet corners (1207,296), (4438,291), (1201,3199), (4441,3191). At about 6.4 m/px allow 200 m for the dune footprint and section placement. The nearest earlier site, Y00-119, lies 2.27 km away.

## Sensitivity

Refitting the signed survey at 1,440 bearings and 385 radii gives 280.25 km³ with all 17 additions and 282.67 without. Omit Me-01 alone for 280.73, Aikawa alone for 280.29 or the Nozuka and Toyoni readings together for 280.23. Dropping the thicker sites 32, 25 and 41 gives 280.72. Dropping 50 and 56, one of each close pair, gives 280.70. Widening each new scaled interval by 2 cm at both ends gives 280.28. The additions constrain the onshore portion. The long offshore lobe remains weakly supported. See the linked reconstruction for the full-resolution estimate and the separate whole-section fit.

## Shiomi control on the joint fit

The [Shiomi map and log comparison](PHASES.md#shiomi-cliff-and-the-southern-shikotsu-logs--29-december-2026) ties S073 to a named fall package. The 100 cm lower limit and partial section stand. Refit with the previous unknown attribution and the same station to obtain 213.421 km³ jointly. The supported package minimum gives 211.067 km³ jointly. Both whole-section fits give 345.808 km³, including the same residual thickness evidence. The separate source-survey comparison above uses a different observation set.
