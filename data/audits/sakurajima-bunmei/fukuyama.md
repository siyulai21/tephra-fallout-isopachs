# Bunmei pumice at the Fukuyamachō roadcut

On 29 December 2026 we revisited the overlap recorded in the [earlier review](../Sakurajima-historical/PHASES.md#evidence-checked-on-24-december-2026). Use **20–40 cm at I16-2701** once. Hold P3-L39 aside as a possible repeat. This choice gives the measured interval and printed position priority where the independence of the two records is uncertain.

[Reported survey](../../inputs/sakurajima-bunmei-futamata-reported.csv) · [Fitting input](../../inputs/sakurajima-bunmei-futamata-fitting.csv) · [Phase register](../../inputs/sakurajima-bunmei-phases.csv) · [Current survey provenance](../Sakurajima-historical/futamata-provenance.json)

## Reading the section

[Ikuta et al. (2016)](https://doi.org/10.5575/geosoc.2016.0003), [p. 92, Fig. 1f](https://www.jstage.jst.go.jp/article/geosoc/122/3/122_2016.0003/_pdf/-char/ja#page=4), locate roadside exposure **2013112701** in 霧島市福山町 at 31°37′04″ N, 130°50′12.4″ E. Use 130.836778° E, 31.617778° N as for the [An-ei section](../Sakurajima-historical/anei/localities.csv). Assume modern datum and allow tens of metres for rounding and extent of the exposure.

* In the left column on p. 94 the authors give the lower fall bed a thickness of **20–40 cm**. The 2–5 cm refers to clasts. The approximately 50 cm refers to the prediction from earlier isopachs. Fig. 3 shows the sampled horizon within the lower pumice. Its triangle marks the sampling level. The interval describes the bed across the exposure.
* The authors use thickness and stratigraphic order to identify this pale yellow to grey-white fall as Sz-Bm. Their sampling and analysis distinguish it from the younger Sz-An bed (Figs. 3–4). Fig. 3 shows humic soil at the base and approximately 5 cm of humus separating the fall from the approximately 5 cm An-ei bed. They invoke surface stripping to explain the absence of a clear Taishō layer above. The covered contacts support an inferred complete local Bunmei section. Preserve the range and `undifferentiated_distal` with unknown attribution. This marker study gives no pulse inventory or explicit cumulative total over the historical episode.

## Why retain one weight?

[Nishihara et al. (2022)](https://doi.org/10.3389/feart.2022.988373), [Table S3, row 7](../../sources/sakurajima-satsuma/nishihara-2022-tables.xlsx), list Ikuta for P3, QGIS for location and WebPlotDigitizer on a column for thickness. The [P3 transcript](../../sources/sakurajima-historical/P3-literature.csv) and [close-up 39](../Sakurajima-historical/figures/P3-2.png) preserve **40 cm** at 130.8361° E, 31.6165° N. This is a point label in the compilation. In the original text 40 cm is the upper endpoint. Fig. 3 shows roughly 35 cm at the drawn section. There is no independent written 40 cm point reading at 2013112701.

The diamond lies **156 m** from the printed fix. This exceeds the [15 m registration residual](../Sakurajima-historical/README.md#recovery-of-mapped-stations) but falls within the largest 309 m offset seen against independent excavation locations. These comparisons indicate scale, without proving identity. The next nearest survey record, S2-I60, lies 1.39 km from the roadcut. The [P2-L06 diamond](../../sources/sakurajima-historical/P2-literature.csv) shares the P3 diamond coordinates and gives 10 cm of An-ei pumice. Ikuta reports about 5 cm there and Table S3 assigns only P3 to Ikuta. A separate survey or exposure remains plausible. Compare restoring L39 alone and counting both if they are independent.

Fig. 1d–e place Ikuta's other two reference outcrops, 2013112601 and 2013112602, 13.1 and 19.7 km from the roadcut. Retain the [Nagasakibana and Yunohira sections](../Sakurajima-historical/PHASES.md#shirahama-and-the-bounded-p3-sections) in those areas. The Shimayama and Shirahama cores in Fig. 1b–c are both more than 60 km away. None supplies another reading here.

## Northern slope check

The earlier [Hiramine lead](oiwata.md#other-sections-checked) is now readable. [Hiramine, Miyabuchi and Kobayashi (2015)](https://doi.org/10.18940/kazan.60.2_167), [pp. 168–170, Figs. 1–3](https://www.jstage.jst.go.jp/article/kazan/60/2/60_KJ00010006528/_pdf#page=2), distinguish P3 from older Take tephra. T03 shows several pumice beds between soils. T07 has an open, irregular upper edge. T09 has talus below the P3 interval and T14 places P3 immediately above Take. The roughly 2 m succession at T03 and T07 is older ash and soil. The approximately 10 m thicknesses at T02 and T05 and over 20 m at T15 concern Take. Seven logs reuse Kobayashi (1986), identified in the Fig. 1 caption.

Table S3 row 6 records column digitization from Hiramine. The Fig. 1 circles distinguish welding in **Take**. No key joins those circles to the P3 diamonds. In particular the profiles cannot uniquely identify [L44 and L50](../Sakurajima-historical/figures/P3-2.png), both without secure labels. CiNii searches for `平嶺 桜島`, `桜島 火山 武 テフラ`, `桜島火山の形成史と火砕流`, `Bunmei tephra Sakurajima T03` and `Sakurajima P3 T07` found the article and earlier references but no station crosswalk. Keep all 23 `P3_bulk` rows unchanged. The [Takada excavation](https://doi.org/10.24484/sitereports.3975) remains unverified. CiNii returned the catalogue record for 高田遺跡 都城 but the Nara report requests returned HTTP 503 or timed out.

PDF SHA-256 for Ikuta is `0434544ec1e789990a864fa12ab3f36f74a3e3c42737fb6ce177c4fc6aa8fbc3` and for Hiramine `0bb9a82983161fcaa68ab8991ece7a74369a32d6b5b198f6ec60deb74a2031d1`. Only the reported site facts enter the survey. No new figure-derived observation enters the fit.

## Effect of the possible repeat

Refit the whole-section register with the primary range for 0.70319 km³, compared with 0.70284 using P3-L39 alone. Retaining both as separate observations gives 0.70320 and omitting both gives 0.70253 km³. Fixing the logged thickness at the endpoints of 20 and 40 cm gives 0.70313 and 0.70280 km³ respectively. These exploratory checks leave the location choice with the field evidence.

The whole-section fit predicts 34.3 cm at the roadcut. The 4 cm outer line encloses 114 of 121 sections. Replacing an exact value with a range reduces the measured spatial holdout count from 107 to 106. Its mean absolute log error rises from 1.486 to 1.498, with a different measured set.

For the pre-Fukuyamachō comparison see the [earlier P3-L39 reading](https://github.com/siyulai21/tephra-fallout-isopachs/blob/70ea4c82f3e26379aaea0c04cdb239e5b7ad6fcb/data/inputs/sakurajima-bunmei-futamata-reported.csv) and the [original register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/70ea4c82f3e26379aaea0c04cdb239e5b7ad6fcb/data/inputs/sakurajima-bunmei-phases.csv). On spatial holdouts the range error changes from 0.220 to 0.251 with the new interval included.
