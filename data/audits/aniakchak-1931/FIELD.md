# Aniakchak 1931 · all-phase field evidence

30 December 2026 UTC · [Reported](../../inputs/aniakchak-1931-t1-field-reported.csv) · [Fitting](../../inputs/aniakchak-1931-t1-field-fitting.csv) · [Components](../../inputs/aniakchak-1931-t1-phases.csv) · [Receipt](field-provenance.json) · [Contact review](CONTACTS.md)

## The pit above Half Cone and the Cobweb flow

The two field localities below bring the [previous 59-section edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/ae0f2a4b660dd50675555a69a5e51dfd98dfa661/data/inputs/aniakchak-1931-t1-phases.csv) to **61 sections and 94 rows**. The survey has 58 lower limits, two measurements and one upper limit. The two sites already have IDs in the [historical opening-unit inventory](localities.csv). Neither supplies a separate T1, T2 or T3 thickness. Both enter the whole-deposit constraints and can affect the joint calibration.

### PP1810B-28 · approximately 200 cm of fall

[Bacon et al. (2014), USGS Professional Paper 1810](https://doi.org/10.3133/pp1810), pp. 28–29, describe the 1931 fall and refer explicitly to **Fig. 15A**. The caption states “Total thickness of fall deposit is ~200 cm here.” Only the basal part is illustrated. The yellow tape is about 35 cm long. Use the reported total once, with no measurement from the tape or allocation among colours. The authors restrict T3 to the Main Crater wall. Its 41 m and the underlying 40 m of T2 in panel B belong to that separate exposure.

Use the [B1 row 28](../../sources/aniakchak-1931-t1/checks/pp1810-b1.csv) position of 98ANB65A, **56.930° N, 158.204° W**, as a locality proxy. It is the only [basal sample](reconstruction/basal.csv) from a [trench above Half Cone](ash/evidence/appendix.csv) in the selected 1931 records. [PR126 Appendix F](https://dggs.alaska.gov/webpubs/data/pr126_Appendix-F.zip), lines 188–200 including header, describes 98ANB-65a as basal 1931 lapilli above Half Cone at the same coordinates. Its 10 cm locates the sampled material. No part of it is added. The caption lacks a station number, so the exact pit identity and positional accuracy remain uncertain.

Infer a complete local stack from the authors’ total. No erosion, mixed bed or omitted interval is specified at this pit. Its roof has no independent photographic check. Record one approximate measurement (`ALL`, `cumulative_all`). This judgment concerns local coverage, with no requirement that all regional phases reached this point. Test a 200 cm minimum if the roof was stripped, and omission if the location tie fails.

**Contrast with Site 45.** The nearest earlier station is about 515 m northwest. Nicholson's numbered log is on ice, with a different position and depth. I rechecked [pp. 25–28 and 137–139](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=151) and the [component sum](CONTACTS.md#site-45-and-the-limits-of-a-preserved-section). Its 164 cm T1 lies below 220 cm of T2. Even with a 13 cm surficial cover, Fig. 11 explicitly treats the latter as a minimum. Keep **≥384 cm** and a partial section at N03-45. This direction applies to Nicholson’s T2 map readings. It does not establish erosion at the independently reported pit.

### PP1810B-18 · conditional minimum of 47 cm

[Browne et al. (2022), DGGS PR126](https://doi.org/10.14509/30839), p. 24 and Fig. 3C, describe thick 1931 fall over the older Cobweb lava and tuff cone. PP1810, p. 27, also identifies the cover. In Appendix F, file `pr126-appendix_f_FeTi_oxides_data.csv`, match station `97ANB-45` and the 1931 eruptive system. Rows 167–175 place lapilli sample **45a at 47–50 cm above the base of the tephra**. Rows 176–187 place 45f at the base on the same flow. Both descriptions spell the flow “Cowbweb”. These 21 rows, including four weighted averages, represent two samples from one station. Use B1 row 18 at 56.917560560° N, 158.177968683° W, consistent with the rounded 56.9176° N, 158.178° W in F. Both surveys use NAD83, taken as WGS84 at field precision. The nearest accepted logs, 56 and 3, lie about 535 and 548 m away. Neither supplies an endpoint for this site.

Take only the lower height of the upper sample, **≥47 cm** of undifferentiated proximal fall, assuming a common basal datum and uninterrupted primary deposition to that level. The 3 cm sample window and the basal “few cm” supply no additional depth. No interbed is identified, but there is no continuous measured log. Redistribution in hollows on the lava, a break in deposition, or nonfall material between samples would undermine the transfer. Omit the site to test this assumption. The [basal chemistry review](reconstruction/READINGS.md#four-likely-t1-occurrences) remains applicable to T1. Neither sample locates its upper contact.

### Cross-checks and gaps

* The [oxide chronology conflict](reconstruction/READINGS.md#four-likely-t1-occurrences) persists. Analysis dates in F precede the 1997 and 1998 collecting years in B1. The station, author, coordinates, material and 1931 assignments agree. Treat dates as unresolved. Test omission of both sections together. Other 1931 entries in F describe bombs and lava. The 50 cm position in brown scoria at 97ANB-32 cannot isolate fall. B1 rows 246 and 269 lack a usable height.
* Checked [AVO 121421](https://avo.alaska.edu/geochem/sample/121421), [121521](https://avo.alaska.edu/geochem/sample/121521) and [MP164](https://doi.org/10.14509/29847). These repeat the two basal specimens. No quantitative threshold follows from “few” alone. Searches by 1931, Ugashik, Meshik, Chignik, Аниакчак пепел and publisher PII S0377027311002204 covered DataCite, Internet Archive, newspaper OCR, publisher records and a paper collection. OpenAlex was rate-limited. Neither a verified 2011 station list nor a dispatch resolving the [historical conflict](SEARCH.md#resolve-timing-and-locality-before-using-the-historical-reports) emerged.
* N03, PR126 and MP164 matched the [source hashes](../../sources/aniakchak-1931-t1/sources.csv). Appendix F ZIP, 37,038 bytes, SHA-256 `9d17049e72be00a3b4ec4a1ed9202cf831be4e68d80add149c01fa7fe21bb94f`. For PP1810 I used the accessible text of a 41,751,520-byte copy and the registered B1 extracts. I could not verify byte identity with the archived PDF or redownload B1. For the Fig. 15A caption from “Basal fall deposit” through “200 cm here.” inclusive, collapse whitespace to single spaces, use ASCII tildes and hash UTF-8 without a trailing newline. SHA-256 is `2ae0469b361a9c23ea9ceb5bc2c32b45725d84efd54e129e692cb6d2e31e9234`.

## Previous field edition · Sites 15 and 38

27 December 2026 UTC · [Reported](../../inputs/aniakchak-1931-t1-field-reported.csv) · [Fitting](../../inputs/aniakchak-1931-t1-field-fitting.csv) · [Components](../../inputs/aniakchak-1931-t1-phases.csv) · [Receipt](field-provenance.json) · [Previous survey](PHASES.md) · [Contact review](CONTACTS.md)

The field edition has **59 sections and 92 component records**. It raises the preserved minimum at 15 and adds one conditional minimum at 38. Together these and the 55 unchanged minima give 57 lower limits. Retain the PR126A-56 ceiling and the PR126A-127 measured bed. Use one likelihood per section on the combined map. Repeated positions in the component register denote superposed deposits at the same exposure. The 33 paired T1 and T2 sections contribute their separate beds once each to the respective phase maps and one combined lower bound apiece to the survey. The direct support counts stay at 37, 42 and two. Site 15 loses direct T2 status and Site 38 gains it. The two T3 logs alone give very little spatial control.

The [source register](../../sources/aniakchak-1931-t1/sources.csv) identifies the edition of Nicholson (2003). The [scan checks](field-pages.csv) give the printed page, PDF page, object number and SHA-256 of the native JPEG stream for the key readings. The original PDF is 291,282,361 bytes. Use the log coordinates in [localities](localities.csv). The [comparison with MP 164](mp164-positions.csv) gives offsets of 168.23 and 152.50 m at 15 and 38. The alternative datum test reduces the latter to 0.12 m. Repeated sample positions do not establish new sites.

## Site 15 · count basal A once

[Nicholson, p. 112](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=126) logs 10–12 cm of interbedded sand and lapilli above pumice-rich soil at 56.91100° N, 158.18217° W. The five individually well-sorted layers together make up the poorly sorted package A. It contains white, brown and banded pumice. No bomb or reworking is identified in A.

The appendix assigns A to T2. Fig. 10 leaves T1 blank here. Fig. 11 gives an underlined 34.3 cm for T2, consistent with A–I at 33–35.5 cm. But [Fig. 16 and Table 2 row 8](READING-CHECK.md#the-site-15-contradiction) tie A to basal T1. The 64.3 mm value describes lithic length. Each phase interpretation places A in the 1931 fall. Preserve both alternatives with `T2|T1+T2` and keep T1 alone unchanged. No layer in this combined reading enters another likelihood.

B–I give 1 + 12 + 2 + 1 + 1.5 + 1 + (3–3.5) + 1.5 = 23–23.5 cm. [AVO 62812](https://avo.alaska.edu/geochem/sample/62812) associates the black lapilli with I. Its 3–3.5 cm corresponds to H in the log, where I is 1.5 cm of sandy ash. This label conflict leaves the sum unchanged. Omit the poorly sorted surface unit J (8–10 cm). Take **≥33 cm** for N03-15. The older 23 cm minimum tests exclusion of A.

## Site 38 · fine ash within the Main Crater wall

[Appendix A, pp. 125–129](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=139) describes the northwestern wall at 56.90717° N, 158.21372° W, elevation 594 m. [Page 80](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=94) interprets thick ash here as likely settling between explosions, while collapse and fallout could jointly deposit the lithic and tan pumice layers. Page 50 warns that bombs can also enter ash. Retain only standalone T2 ash beds without reported internal stratification or suspended coarse clasts.

| Layer | cm | Field evidence |
|---|---:|---|
| F | 3 | Moderately sorted brown and orange silty ash. [ANI-38G](https://avo.alaska.edu/geochem/sample/63672) |
| K | 5 | Brown sandy ash. [ANI-38B](https://avo.alaska.edu/geochem/sample/63732) |
| BB | 6–7 | Normally graded, poorly sorted silty ash on p. 127 |

This gives **≥14 cm** for N03-38 if all three ash layers settled from suspension. The T2 designation is secure within the log. The fall mechanism is inferred and a dilute current could also explain grading in BB. Test F alone (3 cm) and omission of the whole section. The earlier inspection finding no T1 at 38 still applies to the opening unit.

[ANI-38F](https://avo.alaska.edu/geochem/sample/63682) refers to G-II. Exclude that 10 cm, ash carrying clasts at H, HH, QQ and TT, and stratified ash at KK, YY, CCC and FFF. Exclude the coarser C, D and E-I packages despite sorting. E-I and bomb-bearing E-II already make up E (51 + 52 cm). Exclude the remaining mixed units, scoria bombs, possible agglutinate HHH and underlying rock. Neither the approximate 4,000 cm in Fig. 11 nor the [4,122–4,124 cm sum](T2.csv) measures airfall. Sites 67–74 on pp. 153–154 supply no independent wall depths.

The T3 exposures at 37 and 35 are 35 and 63 m away, respectively, at elevations of 610 and 631 m. Treat these separately with their own contacts. Site 36 retains bombs in matrix and discordant 71 versus 62 cm totals (p. 123). Late spatter on pp. 82–83 remains excluded. At NA02-10C retain only the 75 cm lapilli fall. The 4 m bomb-bearing package at 10D and clast dimension at 10E do not extend it (p. 157). At 63, [ANI-63E](https://avo.alaska.edu/geochem/sample/64362) supports the surficial designation of C on p. 148.

## Distal reports and sediment archives

The [historical reports](../../sources/aniakchak-1931-t1/historical.csv), [prior search](SEARCH.md) and [contact checks](CONTACTS.md) retain the unresolved localities. Nicholson pp. 74, 79 and 156 give no station tie for the 5 mm observations near Meshik and Ugashik. The Chignik half inch conflicts with the Squaw Harbor report in [The Volcano Letter 375](https://avo.alaska.edu/pdfs/cit1871_5.0.pdf). The fresh copy matched the archived hash. The Fairbanks original and Juneau newspaper pages for 14 May were inaccessible. Shipboard plume heights give no deposit depth. The National Park Service soil data also matched the archived copies. The buried horizon beneath 7–12 cm at 30.02 remains in a steep drainageway and lacks a secure 1931 assignment.

Crossref and DataCite searches included Aniakchak 1931, Meshik, Ugashik, lake and marine ash, and Аниакчак пеплопад 1931. The [Chukchi Sea occurrence](https://doi.org/10.5194/cp-13-303-2017) and Greenland correlation concern the older caldera eruption about 3,600 years ago. Half Cone ash near Mother Goose Lake also predates 1931. The [2011 paper](https://doi.org/10.1016/j.jvolgeores.2011.08.002) was inaccessible at the publisher. No located 1931 marine or lake thickness could be verified in this pass. Missing reports supply no absence constraints.

## Earlier 59-section edition and influence on bulk volume

These Steered Phase Shapes checks use 1,440 angles, 385 radii and anchored segmented extrapolation. Small differences from the published grid reflect the diagnostic resolution.

The revised fit gives 0.14869 km³ against 0.15985 for the earlier survey. Withhold Site 38 and it gives 0.16074. Using only its 3 cm F bed gives 0.14700. Omitting 15 gives 0.15037 and restoring its earlier 23 cm minimum gives 0.14826. The choice to include the Site 38 position has more leverage than the choice among these retained ash sums. Only one section supplies an ordinary measured thickness for the geographic score. The 57 reported minima enter the primary fit at their preserved thicknesses.
