# Aniakchak 1931 section contacts

## Site 10 and the questionable top of T2

[Nicholson (2003), Appendix A, p. 109](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=123) records the following stack at 56.93072° N, 158.14608° W. The question about the origin of G also appears in the [source register](../../sources/aniakchak-1931-t1/sections.csv) and [locality notes](localities.csv).

| Layer, base to top | Thickness (cm) | Treatment |
|---|---:|---|
| A | — | Older fluvially reworked substrate |
| B | 8–10 | T1 well-sorted white pumice |
| C | 1.5–2 | T2 sandy ash |
| D | 5 | T2 lithic-rich deposit, both graded packages together |
| E | 1.5–2 | T2 silty ash |
| F | 4 | T2 normally graded pumice-rich bed |
| G | 5 | Stratified, poorly sorted sand and lapilli. The author queries a secondary origin. |
| H | 24 | Surficial cover |

The [T2 comparison](T2.csv) retains the full C–G interval of 17–18 cm. The 17.5 cm station minimum in Fig. 11 (p. 27) is consistent with that interval but cannot demonstrate that G is primary. The log lists no specimen at site 10. Section 4.1.2 (pp. 48, 50, 54) cautions against matching individual beds even between nearby medial logs. The detailed sample series there comes from site 16.

Omit G from the airfall lower bound while its origin remains open. The C–F lower endpoints give **1.5 + 5 + 1.5 + 4 = 12 cm** for `N03-10-T2`. The same exposure supplies B, so the [reported section](../../inputs/aniakchak-1931-t1-expanded-reported.csv) contributes one **20 cm minimum**, fitted at its threshold. Including G would reproduce the previous 17 cm T2 and 25 cm section minima. The section remains partial. The regional-flanks fit gives 0.297859 km³ with the 20 cm minimum and [0.297343 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a533e7cb04996fee159570cc04550278619bc0f1/eruptions/aniakchak-1931-t1/results/angular-reach+regional-flanks/README.md) with the former 25 cm minimum. Omitting Site 10 entirely and reintegrating the median over the WGS84 Earth gives 0.297950 km³.

## Western Main Crater wall at NA02-10C

[Nicholson, Appendix A, pp. 156–157](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=171), records one 75 cm lapilli fall near the top of the western wall sequence, about 150 ft (46 m) below the rim. The enclosing succession alternates fall and surge deposits. The bomb-bearing package at 10D and the individual clast at 10E are separate observations.

Section 4.1 (pp. 42, 48–50, 55, 57) names four tephra units. T1 is explicitly absent from the Main Crater wall. SA is spatter agglutinate on the northern and eastern interior walls. Both T2 and T3 occur in the wall. T3 occupies roughly the upper 40 m, but 10C has no measured contact tying that approximate boundary to this particular bed. Record `T2|T3` as alternatives with `PhaseAttribution=ambiguous`. Keep one complete bed in a partial section and use 75 cm once.

## Gray ash at location 37

[Browne et al. (2022), DGGS PR126](https://doi.org/10.14509/30839), Fig. 8D (p. 17, caption p. 18), identifies a single gray 1931 fall below modern soil at location 37. [Appendix A](https://dggs.alaska.gov/webpubs/data/pr126_Appendix-A.zip), row 127, ties sample ANI-37-01 to station 02ANBLB037. The authors measured **1.8 cm** of ash separated by **5.5 cm** from the older Pink and Brown deposits sampled in rows 128–129. Both sides of the gray band are visible in the photograph. The site preserves the younger cover and the intervening material beneath the ash. There is no documented truncation or omitted 1931 layer here.

For `PR126A-127` infer `SectionCompleteness=complete` for the local fall. Its individual phases remain unresolved. Keep one `undifferentiated_distal` measurement and `PhaseAttribution=unknown`. The [principal input](../../inputs/aniakchak-1931-t1-expanded-reported.csv) retains 1.8 cm.

Figure 9 at location 7 instead shows an exposed 50 cm cap with bombs (ANI-07-00, row 56). The discussion on pp. 18–20 describes fall topped by ballistics. Keep `PR126A-56` partial with a conditional ceiling. [Nicholson (2003)](https://scholarworks.alaska.edu/uaf_grad_geosci/91/), §3.7 p. 25 and Figs. 11–12, explicitly marks truncated T2 beds as minima. A basal contact at a Nicholson section alone cannot establish intact cover. The 40 m Main Crater exception includes non-fall deposits. The [existing decisions](PHASES.md#reading-the-section-logs) on those logs stand.

## NPS transect 30.02

The [vegetation inventory](https://doi.org/10.57830/2314402) now supplies the [soil table](https://irma.nps.gov/DataStore/DownloadFile/733541?Reference=2314402) and [environment table](https://irma.nps.gov/DataStore/DownloadFile/733535?Reference=2314402) sought in the [earlier search](SEARCH.md#a-separate-soil-archive). Join on `Transect` with the [site table](https://irma.nps.gov/DataStore/DownloadFile/733540?Reference=2314402). Use header line 1 and order the four horizons by `Depth_order`.

* Soil lines 455 and 169–171 record A at 0–7 cm, gravelly lapilli C at 7–12 cm, buried Ab at 12–20 cm and B to 55 cm. The 5 cm bed has a tentative 1931 identification. The 9.5 cm value is its midpoint depth. In 652 soil rows this is the only explicit 1931 mention.
* Site line 118 identifies ANIA_30.02 surveyed 14 July 2009 at 56.864538° N, 158.288087° W (postprocessed GeoXT). Environment line 163 records a 22° mountain-flank drainageway. A buried A supports burial by tephra but does not date it. Slope transport and the absence of an independent age or chemical tie leave the 1931 assignment uncertain. Keep this occurrence outside the fit. Do not transfer a unit code or thickness from a nearby Nicholson pit.

Files checked on 26 December 2026 match the [registered PR126 hashes](../../sources/aniakchak-1931-t1/sources.csv) and the previously checked NPS site digest. SHA-256 for the NPS soil and environment tables follows.

| File | Bytes | SHA-256 |
|---|---:|---|
| 733541 | 60,747 | `8163031f0ef27f4b9d7cd9646d7798f97666ed20284c3ff521d1b6ecc7da80a6` |
| 733535 | 83,763 | `66216be6c1285c000cf5f764c3a1ee80213cb4863e344fd49efce7ed28bd1057` |
