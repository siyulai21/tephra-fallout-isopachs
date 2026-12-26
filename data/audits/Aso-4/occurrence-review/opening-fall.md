# Aso-4 opening pumice at two eastern sections

[Hoshizumi et al. (2022)](https://doi.org/10.18940/kazan.67.1_91), p. 93, naming rule 3, explicitly assign X to Aso-4. Their §3-6 (pp. 102–103) describes pumice fall in direct contact with overlying Aso-4 current deposits at multiple exposures. The older Y pumice belongs to the preceding Aso-4/3 sequence. Both contain biotite and hornblende, so the contacts matter. [GSJ LVI 03 (2023), p. 4 and Table 1](https://www.gsj.jp/data/LVI/03/GSJ_MAP_LVI_03_2023_D-L.zip) place the 4X fall and subsequent 4X flow in Stage 1 of Aso-4.

| Fig. 1 station | Field evidence | 4X fall |
|---|---|---:|
| AS10042 · 高森町胡桃原, Kumamoto | Pumice about 1.3 m thick, directly overlain by a compositionally similar 4X flow. The basal lithic concentration of 4A lies above that flow. GSJ repeats the 1.3 m reading here. | ~130 cm |
| TK2751 · 竹田市荻町陽目, Oita | White pumice above ~20 cm of soil over Y and immediately below the Aso-4 current deposit (Figs. 1 and 2C, 4A). | 38 cm |

The 2022 Fig. 1 log labels AS10042 “Kurumibaru”. GSJ p. 4 gives the reading くるみわら (Kurumiwara) for the same 胡桃原 and 1.3 m bed. Both names refer to one record.

Each reading measures a complete 4X fall bed in a **partial** local succession. Use it once as a minimum for total fallout. No flow, soil, Y, K-Tz or ABCD increment enters either section. No other column in Fig. 1 yields a separate quantitative 4X reading here. The earlier [Takarada & Hoshizumi (2020), p. 2](https://doi.org/10.3389/feart.2020.00170) discussion of the lack of a preceding Plinian deposit predates the 4X attribution. These two logs establish fall without resolving its eruption style.

GSJ reports Stage 2 grey stratified **4L** ash beneath the 4S flow, with a maximum of 15 cm at the eastern caldera rim. No unique station is specified for that maximum. Keep it out of both sections. The main and late current units also lack separate airfall thicknesses here. [Nakajima & Fujii (1998), pp. 372–374, 377–379, Fig. 7](https://doi.org/10.4116/jaqua.37.371) compare remanence directions of ash and current deposits. A group-level resemblance to 4A cannot apportion individual distal beds among 4A, 4B and other contributions. Retain their unresolved assignments.

## Replay of the station locations

Fig. 1 (pp. 94–95) supplies station symbols. Both depths come directly from the text. The paper's PDF has SHA-256 `1504cf8814ebc9770278f7851933507d2effd172aa65b007ac31401699118f56`. The extracted GSJ explanatory PDF has SHA-256 `f334f9add0fe592f84100658f464c8af492646ad9d7492aabb7452d717705c0b`.

```sh
pdftoppm -scale-to 3900 -singlefile -f 5 -l 5 -x 888 -y 2223 -W 1280 -H 855 -png article.pdf mapcrop
```

Use rightward and downward pixels from the crop's top left. The reference is a north-up mosaic of [Geospatial Information Authority of Japan](https://maps.gsi.go.jp/) hillshade tiles at `https://cyberjapandata.gsi.go.jp/xyz/hillshademap/12/{x}/{y}.png` with x = 3537…3544 and y = 1648…1653 inclusive. Each tile is 256 px square. The raw PNG bytes concatenated in ascending (x,y) order have SHA-256 `9701ce4a2554c72202065477b98d11f1857d5a2a259d5a36448e9870c1daaa01`.

Convert both images to greyscale (Pillow L). At centres x = 70…1110, y = 70…720 in 130 px steps, resize each 120 px square to 152 px with bilinear interpolation. Match to the mosaic by maximum zero-mean normalized cross-correlation within ±100 px of (round(1.27x + 264), round(1.27y + 344)). Retain correlations ≥0.600 rounded to three decimals. In row-major order withhold accepted centres 2, 6, 10 and every fourth thereafter. Fit X and Y separately by least squares on the 28 match rows. Euclidean residuals in mosaic pixels (about 32 m each) have RMS 0.72 and maximum 1.13 in training, RMS 1.00 and maximum 1.64 for the ten checks.

```text
X = 1.27354716 x + 0.00372534730 y + 248.207762
Y = −0.00355660896 x + 1.27395303 y + 324.103615
longitude = 360 (3537 + X/256) / 4096 − 180
latitude  = degrees(atan(sinh(π (1 − 2 (1648 + Y/256) / 4096))))
```

| Station | Dot x, y | X, Y | Longitude, latitude |
|---|---|---|---|
| AS10042 | 665, 562 | 1097.21, 1037.70 | 131.2458, 32.8387 |
| TK2751 | 738, 438 | 1189.72, 879.47 | 131.2776, 32.8844 |

Registration residuals describe terrain alignment alone. Allow roughly 0.45 km for half the 22 px plotted symbol, given about 246 px per 10 km. GSI address search for 胡桃原 (municipality 43428) and 大分県竹田市荻町陽目 places the named localities about 65 and 460 m from the respective picks. Preserve the dots. The sections are about 5.9 km apart. The nearest earlier station to either is ASO-LEGACY-006, over 78 km away.

### Registration controls

```text
x y X Y correlation role
70 70 337 413 0.691 match
200 70 502 413 0.668 check
330 70 668 412 0.604 match
460 70 834 411 0.675 match
590 70 1000 411 0.653 match
720 70 1166 411 0.658 check
850 70 1332 410 0.647 match
980 70 1497 410 0.752 match
1110 70 1663 410 0.68 match
70 200 337 579 0.65 check
200 200 503 578 0.871 match
330 200 669 577 0.874 match
460 200 835 577 0.665 match
590 200 1000 577 0.674 check
720 200 1166 576 0.711 match
70 330 338 745 0.847 match
590 330 1001 742 0.751 match
980 330 1498 741 0.686 check
1110 330 1663 741 0.726 match
70 460 339 911 0.807 match
200 460 505 910 0.67 match
590 460 1001 908 0.757 check
980 460 1498 907 0.849 match
1110 460 1663 907 0.71 match
70 590 340 1076 0.865 match
200 590 506 1075 0.774 check
330 590 671 1074 0.695 match
460 590 836 1074 0.68 match
980 590 1498 1072 0.78 match
1110 590 1663 1073 0.868 check
70 720 341 1241 0.812 match
200 720 506 1241 0.629 match
460 720 837 1239 0.667 match
590 720 1002 1239 0.743 check
720 720 1168 1238 0.835 match
850 720 1333 1238 0.895 match
980 720 1498 1238 0.911 match
1110 720 1663 1238 0.901 check
```
