# Veiðivötn 1477 CE field audit

## Local section coverage

**veidivotn-1477** · Of the previously undecided sections, 0 were judged complete and 2 partial. Allow for incomplete retention at C117 and X101. The local range and ceiling on the discontinuous ash do not show continuity of the deposit across the logged section.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

**156 sites in five field sources support a provisional reconstruction of the basaltic fall across units.** The evidence includes five missing tops and two discontinuous deposits. Treat the thickness as preserved primary fallout. Wind redistribution and incomplete preservation can make it differ from deposition during the eruption. Neither the silicic segment at Torfajökull nor reworked ash is included.

[Published reconstruction](../../../eruptions/veidivotn-1477/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#veidivotn-1477) · [Sources and replay](../../sources/veidivotn-1477/README.md) · [Field decisions](localities.csv) · [Search for additional sources](SEARCH.md) · [Experimental results](RESULTS.md)

| Field evidence | Quantitative sites | What enters once per site |
|---|---:|---|
| [Benjamínsson (1981), Fig. 1](LAYER-A.md) | 113 | 112 measured profiles and one explicit lower limit |
| [Payet–Clerc et al. (2026)](https://doi.org/10.1007/s00445-026-01966-w) | 35 | 18 single readings, 12 ranges and five marked minima |
| [Bonatotzky (2021)](https://opinvisindi.is/server/api/core/bitstreams/d4ccf56b-bd49-4fd7-ad12-d137be5d31ee/content) | 4 | Three contact differences and a 6–7 cm interpretive interval |
| [Hartley et al. (2016)](https://doi.org/10.1007/s00445-016-1022-7) | 3 | Two ranges and one upper limit |
| [Friðriksson (2009)](https://fornleif.is/is/reports/fs412/report.pdf#page=8) | 1 | Upper limit from an excavation |

The [231-record ledger](localities.csv) covers 183 candidate map marks, all S.1 outcrops, five southern soils, six explicit V1477 records in the Askja logs and the northern excavation. For the 70 map marks excluded from the quantitative record, see [the profile review and location checks](LAYER-A.md). [Five other readings](archive-sites.json) remain outside the likelihood. No calibrated visibility scenario is available. All 156 accepted coordinate pairs are distinct and on land under the full GSHHG mask. The [interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#veidivotn-1477) lists each CSV line as the source row. Row 6 represents **section 5** (V1477-05).

## What can be summed?

The [phase register](../../inputs/veidivotn-1477-phases.csv) contains one record per accepted exposure. `ALL` refers to the **basaltic V1477 fall at the site**. The local stratigraphy does not support assigning a numbered layer at one outcrop to the same pulse at another. No site gains an invented layer or a second total.

| Sections | Local coverage | Evidence for the decision |
|---|---|---|
| JB81 | 112 complete, 1 partial | Totals for the local bed in soil profiles. At 063 only a lower limit is reported. Individual contacts remain unverified. |
| S.1, 01–31 except 06 | 30 complete | The survey integrates the basaltic deposit. Fig. 3A, C and D illustrate how the authors delimit primary material at 05, 28 and 10. Apply their whole-deposit protocol to the unflagged sections, including ranges. Individual photographs are unavailable for most sites. |
| S.1, 32–36 | 5 partial | One merged comment in the original supplement documents eroded tops at all five. Keep the minimum for the surviving subset. Which pulses are missing is unknown. |
| KF, RV, KV, SD and 29-08-06 | 5 complete | Both contacts in the soil profiles below, and the massive Askja bed between older ash and the tentative A1510 horizon. The SD contact disagreement and 8–12 cm range at Askja survive. |
| Daðastaðaleiti | 1 complete | FS412 pp. 7–8 and 22 describe an undisturbed horizon across the trench. Its 2 cm ceiling is still an upper limit. |
| C117 and X101 | 2 partial | Discontinuous ash. A range or local maximum gives no assurance of a complete sequence. |

Payet–Clerc et al., Stratigraphy and Figs. 3–4, describe up to 32 proximal layers but commonly a single distal layer. They found no density-current deposits in these sections. The field party measured units and reported whole deposits in Table S.1. A decimal identifier like 5.14 is a sample within a section. It supplies neither a separate site nor an independently measured total. There is no complete per-unit thickness matrix with secure correlations for a joint phase model. Use the reported deposit once. Recover the logged unit contacts and the method of forming each total before testing phase allocation.

The [independent reading](READINGS.md) compares all table rows to candidate map labels and explains why section 6 remains unresolved. Preserve both endpoints of the ranges. Keep the missing-top qualifiers on sections 32–36. Fit their numerical minima as points and score the held-out readings as exceedances under the [shared convention](../../../docs/methods/reported-minimum-fitting.md).

## Source geometry and distance checks

Use **64.118° N, 18.811° W** from the Fig. 1 caption, halfway along the inferred 28 km explosive segment between Ljótipollur and Hraunvötn. This represents the main source on a much longer fissure. Table S.1 coordinates are rounded to 0.01°. Use signed east longitude and assume WGS84 where datum is unspecified. Recompute distances from the sites. The ledger gives computed minus printed km for S.1.

At the caption point the 36 absolute distance residuals have median 0.410 km and maximum 1.424 km at 17. A robust inversion from the distances alone lies 0.462 km away. The maximum source shift on deleting any one distance is 0.057 km. The [receipt](provenance.json) includes the sphere and proximal-only checks. A separate Vincenty calculation agrees at the reported precision.

**Ordinary rounding alone cannot reconcile 6 and 17 on WGS84.** They are 267.512 km apart. The absolute difference of their printed radii, 3 and 273 km, is at least 269 km even allowing nearest-km rounding. Extending both positions by half a coordinate unit gives about 1.21 km combined allowance. The maximum separation across the 16 corner pairs is 268.72 km. The projection or station edition used by the authors may differ. No evidence identifies a particular correction. Retain 17, flag both and avoid relocating either. See the [origin correction](CORRECTIONS.md).

## Two different records of the middle distances

**South of Vatnajökull.** Locations use degrees and decimal minutes from Bonatotzky's thesis, pp. 7–11. The summary on p. 15 and the profiles identify the dark marker above Ö1362. Attribution is stratigraphic and other dark horizons occur. Treat correlations as working field assignments. Do not treat the thesis and embedded articles as separate surveys.

* Wetlands KF and RV preserve 50–54 and 36–41 cm depths, giving 4 and 5 cm in [Table 1, p. 638](https://doi.org/10.1016/j.catena.2018.09.022). In dryland KV, 40–50 gives 10 cm. At SD the [second paper](https://doi.org/10.1016/j.catena.2020.105030), Fig. 2 diagram and Tables 1–2 support 35–42 cm, while the caption gives 35–41. Use the 6–7 cm interval. Exclude the overlying affected soil. Thesis PDF pp. 61 and 77–78 show the contacts.
* The KMK manuscript, Table 1 and discussion, PDF pp. 99 and 109, splits the marker into 50–52 and 52–59 cm. Thin peat separates the sublayers despite adjoining integer depths. The disturbed gross span cannot establish a net thickness or a directional constraint on local primary fall. Keep it outside. The discussion of solifluction specifically concerns Ö1362.

**Askja region.** Cross-check [profile logs](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-016-1022-7/MediaObjects/445_2016_1022_MOESM3_ESM.pdf) against Table 2. These three V1477 horizons occupy different sections from the 1875 fall as a stratigraphic target. The 1875 bed provides a reference level in some logs. No thickness is transferred between eruptions.

* Profile 29-08-06 (p. 1) has 8–12 cm of well-sorted V1477 below tentative A1510 and above Ö1362. Just 2.87 km away, C117-2 (p. 26) preserves 0.6–1.5 cm discontinuously. C118 (p. 27), about 115 m from C117, labels no V1477 horizon. The omission has no threshold. At X101 (p. 36) 0–0.7 cm above Ö1362 supports a 0.7 cm upper limit on the **local preserved layer**. Its entry has no sample number. The analyses of X101-2 belong farther down the log. Erosion could leave much less than originally fell.
* At 16-07-08 the article discussion and Fig. 6 suggest primary deposition. The log (p. 4) identifies 4.5–5 cm of reworked sand and lapilli. [Glass analyses](../../sources/veidivotn-1477/README.md#additional-profiles), Sheet1 A and C, support caution. For 160708-6 (rows 1351–1365) TiO₂ spans 1.73–2.65 wt% with sample standard deviation 13.75% of the mean. The same statistic is 2.24% for 290806-6 (910–924) and 1.24% for C117-2 (81–91). The authors use a 10% homogeneity guide with allowances for outliers and mixtures. One oxide cannot diagnose transport. Give the explicit log priority and test admission separately.
* At 02-08-08 and C135, pp. 5 and 28, absence labels lie below tentative A1510 over lava. The lava could be younger than the eruption. Use neither as a zero. The [correction record](CORRECTIONS.md) distinguishes the two latitudes for 02-08-08 and resolves a page with three logs.

## Northern excavation

At Daðastaðaleiti, FS412 pp. 8 and 22, the continuous grey V-1477 marker above H-1300 covered a 1.35 × 3.35 m excavation. The Icelandic account gives **up to 2 cm**. About 25 cm is burial depth. The Fig. 2 survey-base annotation interchanges longitude and latitude suffixes. Interpreting degrees as north and west agrees with the printed easting and northing under ISN93 / Lambert 1993 (EPSG:3057). Use the survey base rounded to 0.01° as a locality proxy. The exact trench position is unnecessary at this precision.

The [reported](../../inputs/veidivotn-1477-payet-clerc-2026-reported.csv) and [fitting](../../inputs/veidivotn-1477-payet-clerc-2026-fitting.csv) tables differ only in the representation of the five minima. For disputed sections, preservation, published contours and effective source alternatives, read the [comparison](RESULTS.md) before using the volume.
