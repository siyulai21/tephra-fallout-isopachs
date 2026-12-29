# Tōya in the Iwami River terraces

[Soeda & Miyauchi (2007), pp. 85, 87–91, Figs. 2–7](https://doi.org/10.4116/jaqua.46.83) identify one pale yellow-white fine ash horizon at **Locs. 25 and 26** on the M2 terrace of the Iwami River, Akita. Each observed bed is bounded above by the authors’ **approximate 20 cm maximum for those two sections**, explicitly named together on p. 90 right column. Either may be thinner. The maximum cannot identify which observation is thickest. Keep each as a conditional ceiling on the retained local marker. The nearest pre-existing measurement is T045, roughly 43 km from either station.

The markers occur in about 3 m of silt and mud over fluvial gravel. The authors correlate them with Tōya from clear pumice-type and bubble-wall glass with refractive index 1.4950–1.4968, mean 1.4959. The silt lithology, logged bands in Fig. 3 and photograph of Loc. 26 in Fig. 6 permit local preservation but cannot rule out redistribution. Each column crosses the marker and continues below it. Infer complete local coverage at the visible-bed scale conditional on retention without important thinning. Keep attribution undifferentiated. Fig. 5 traces the same horizon near peat. Fig. 7 uses loam thickness to infer ages. Neither host thickness, loam, terrace height, terrace age nor line weight supplies a new Tōya reading. Test omitting the pair together and a single-station alternative because the maximum is shared.

## Location check

On 29 December 2026 UTC, CiNii searches for 洞爺火山灰, 洞爺テフラ, Toya 火山灰 地質 and Toya ash loam led to the Dewa Hills paper. The [paper](https://www.jstage.jst.go.jp/article/jaqua/46/2/46_2_83/_pdf#page=6) gives terrace classification, no tabulated collar coordinates. The Fig. 3 numbered section map and successive river bends permit locating the two positions. The [photo](https://www.jstage.jst.go.jp/article/jaqua/46/2/46_2_83/_pdf#page=8) confirms 26. Fig. 2 on p. 87 supplies the shared legend, including the volcanic ash symbol, for the Omono and Iwami rivers. Of Fig. 3's M2 columns 19, 21, 23, 25 and 26, only 25–26 have the named marker. No further Tōya is identified among the 18 numbered Iwami sections (11–28). Figs. 2 and 3 number stations separately. The Omono columns supply none. PDF SHA-256 `be8613c12109c1404a3849b94c10b43ea2fddeaf6013f8256a53513739e0e3b4`.

For local replay use PDF leaf 6, printed p. 88, 516 × 729 points, no initial rotation. In PyMuPDF use `get_pixmap(matrix=fitz.Matrix(2.5,2.5).prerotate(90),clip=fitz.Rect(90,106,428,595),colorspace=fitz.csGRAY)`. The clip is 1223 × 845 pixels with device origin (−1488,225). Within this clip use the upper left as origin and coordinates to the right and down. Measure section dots 25 at (524,418), 26 at (553,387), roughly nine pixels wide. The centroid of grey levels below 75 in a 13 × 13 box about each gives pixel indices (523.06,417.94) and (552.52,386.86). The four-kilometre scale from x446 to x619 at y727 gives 23.1 m per pixel.

Use [GSI standard map](https://maps.gsi.go.jp/#13/39.6700/140.2700/) zoom 13, x7284–7290 and y3108–3112 inclusive, increasing x and y from upper left, 256 px tiles. Compare the river course from the Omono junction through Wada and Akahira to Iwamisannai, including the eastern branch. The following are rounded readings of river bends, confluences and the upper reservoir end. The columns give section-map x y and GSI mosaic X Y.

```
fit      6  488  175  930
check   78  482  291  920
fit    117  514  345  973
check  175  527  440  995
fit    244  508  551  966
fit    312  536  664 1005
check  350  530  726  991
fit    380  497  774  944
check  411  497  806  945
fit    473  433  908  842
check  462  416  885  821
fit    470  350  895  714
fit    496  339  937  701
check  516  289  961  621
fit    573  235 1050  538
check  591  236 1075  540
fit    600  210 1095  499
check  615  210 1115  497
fit    639  143 1158  382
check  710   92 1259  309
fit    815   24 1424  191
check  838  264 1470  582
```

Least-squares similarity on twelve fit points gives X = 158.29877 + 1.55629608 x + 0.02347379 y, Y = 179.08540 − 0.02347379 x + 1.55629608 y. Use 14.71 m per GSI pixel. The fit RMS is about 108 m (maximum 186 m). The ten other ties give about 123 m RMS (maximum 174 m). All points were picked in the same visual comparison, so the checks test internal consistency. Allow 400 m for river generalization, marker footprint and uncertain source datum. The map scale from the fit is 22.9 m per source pixel.

Station 25 maps to (983.61,817.32) and 26 to (1028.01,768.39), roughly 0.98 km apart. Invert Web Mercator with u = (7284 + X/256)/8192 and v = (3108 + Y/256)/8192. Longitude is 360u − 180 and latitude is atan(sinh(π(1−2v))) in degrees. The positions are (140.26650,39.66685) and (140.27413,39.67332). [GSI DEM at 25](https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php?lon=140.2665&lat=39.66685&outtype=JSON) gives 60.2 m, [at 26](https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php?lon=140.27413&lat=39.67332&outtype=JSON) 76.6 m. Both lie within the authors’ M2 elevation range 43–88 m. GSI tile checksums for std/13/7287/3111.png and std/13/7288/3111.png are `950c7bf2e8246684c2046f8a949408da0ce0c7fb58062f1cf256fc5942f94da5` and `9ba7292dd09137f38a304c2e8757dea49c6ee1c8cd8ec6cef71a1acfa74b341e`.

## Further station checks

* [Kuroki (1995), pp. 290–294, Figs. 6–8](https://doi.org/10.5190/tga.47.285) describes roughly 10 cm patches around Mt Iwaki. The figure is regional. None of the numbered exposures independently carries that measurement. [Zhang et al. (1994)](https://doi.org/10.4116/jaqua.33.131) and [Sase et al. (1995)](https://doi.org/10.4116/jaqua.34.91) discuss the Kōma-Shinden horizon in the existing T032 district. Sample 120 is a soil sequence identifier.
* [Iwasaki et al. (2000), p. 513, Fig. 6, Loc. 9](https://doi.org/10.4157/grj1984a.73.6_498) identify the lowest of three ashes between 29 and 32 m above the tributary bed in angular gravel. The height span includes RP3 and Kt-6. It gives no Tōya thickness.
* [Igarashi et al. (1989), pp. 186–187, Fig. 2](https://doi.org/10.15080/agcjchikyukagaku.43.3_186) locate the 32 m Shinkotoni hole at 43°08′13″ N, 141°18′ E. [Sagayama et al. (2010), p. 23](https://doi.org/10.5575/geosoc.116.13) identify Tōya near depth 28.1 m here. The original 27.7–28.4 m interval consists of mixed pumice-bearing sand and organic clay. It does not isolate fallout. The dated humus and the pumice-rich layer above are separate. The original PDF hash is `cb5551d32c1ce4f311c4afeae44a92c784862ceed33b9716aaab9f02e97eceae`. [Fujiwara et al. (2010)](https://doi.org/10.14863/geosocabst.2010.0.550.0) describe three divisions in Toyohira, with mixing in the lowest. The −11 m elevation gives no layer width.

## Effect of the shared ceiling

The [two entries](iwami.csv) have independent positions but a common source limit. The whole-section fit predicts 9.18 and 9.22 cm at 25 and 26. Including both ceilings gives 32.969 km³, keeping 25 alone gives 33.077 and omitting both gives 33.190. The quarter most distant from the vent gains both stations, moving IC18-TK2 and IC18-TA2 to training. Block and distal measured log errors change from 1.030 to 1.009 and 0.401 to 0.408. These readings give no basis for subdividing the existing Tōya marker.
