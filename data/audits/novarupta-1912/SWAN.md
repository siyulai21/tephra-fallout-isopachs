# Novarupta ash at four Katmai soil profiles

## Current reconstruction · 26 December 2026

The [revised survey](../../../eruptions/novarupta-1912/README.md) has 83 stations. Angular Reach with regional flanks gives a median-map bulk volume of **17.086 km³**, compared with [18.278 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e4827944417b22aa250871d175fcd3b98713c28c/eruptions/novarupta-1912/results/angular-reach+regional-flanks/report.json) on the previous survey. [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/novarupta-1912/results/angular-reach+regional-flanks/deposit.png) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/novarupta-1912/results/angular-reach+regional-flanks/report.json)

The largest discrepancy among the new pits occurs at Three Forks, where the full fit gives 33.58 cm against 6 cm. Local wind loss and preservation warrant caution. The median at Naknek is 1.93 cm against a 2 cm ceiling. Omitting only the organic-bearing Naknek horizon gives 17.374 km³ against 17.075 km³ with all four pits in the independent median integration (two scrambles of 4,096 points). The 1 cm outer curve extends past the easternmost field controls.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Added `P-IZHUT`.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.625 (66) | 96.7% | 0.668 (10) | 0.170 (1) | 3.506 (6) |
| Quadrants | 2.067 (66) | 95.2% | 1.028 (10) | 0.094 (1) | 3.798 (6) |
| Outer distance band | 1.655 (20) | 100.0% | 1.027 (1) | — | — |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.462 (63) | 100.0% | 0.679 (10) | — | 3.109 (6) |
| Quadrants | 2.137 (63) | 93.7% | 0.987 (10) | — | 3.702 (6) |
| Outer distance band | 1.613 (19) | 100.0% | 1.058 (1) | — | — |

The National Park Service Southwest Alaska Network (SWAN) records a separate Novarupta horizon at each pit. Each entry spans the preserved horizon between the logged upper and lower contacts. This supports `SectionCompleteness=complete` at the local scale. The logs do not separate the explosive episodes. Use one `undifferentiated_distal` row per pit with unknown pulse attribution. No named ash bed here establishes the full regional sequence.

## Weather stations

[Kirchner and Clark (2026)](https://doi.org/10.57830/2317166) release the [2015 field descriptions](https://irma.nps.gov/DataStore/DownloadFile/759465?Reference=2317166) with the [station register](https://irma.nps.gov/DataStore/DownloadFile/759461?Reference=2317166). The [source table](../../sources/novarupta-1912/katmai-raws.csv) gives file hashes, field dates, original degrees and decimal minutes from p. 1 and depths from p. 2. Convert each coordinate as degrees plus minutes divided by 60, negating west. The weather station positions differ from the profile positions by about 11 m each. Use the latter.

| Section | Deposit and contacts | Interpretation |
|---|---|---|
| SWAN-COVI | Coville, 3 June. Oi above light gray Novarupta C at 6–9 cm, then gravel-bearing A. Clear wavy top and abrupt wavy base. | **3 cm**. The level summit pit lies 30 km from S63. The metre of ash mentioned on lower slopes describes a different setting. Deeper disturbed material starts below A. |
| SWAN-THFO | Three Forks, 30 May. Oi above slightly weathered Novarupta CA at 4–10 cm, then A/E. Abrupt smooth top and clear wavy base. | **6 cm**. The exposed till plain by the visitor center differs from the ignimbrite exposure at PP67, about 1.2 km from this point on the working map. The deeper unnamed C at 28–50 cm lies below developed soil and overlaps the printed Bs/Ab depth. Omit it. |

These are field identifications. THFO was described without laboratory sampling. Wind exposure, winter snow removal and subsequent weathering may reduce preserved thickness. Neither log reports a truncated ash contact. COCR, PFMI, SNLA and STON lack a discrete interval identified as Novarupta. The archive has no matching POAL profile.

## Vegetation monitoring sites

[Wells et al. (2021), NPS/KATM/NRR 2021/2298](https://doi.org/10.36967/nrr-2287466), p. 30, describe deliberate pairing of six soil pits with monitoring plots. They placed each soil plot center at least 10 m southwest of the southwest corner of the associated monitoring plot, on a similar landform with similar vegetation. Use the [paired plot positions](../../sources/novarupta-1912/katmai-vegetation.csv) as proxies. The exact offsets are unpublished. Keep the NAD83 coordinates at their reported precision with no shift at this scale.

* **SWAN-NAK**. Appendix K, pp. 367–368 and Table K1. At Naknek the light COa horizon at 7–9 cm contains Novarupta ash and decomposed organic matter. It has very abrupt smooth contacts with Oe above and buried Oab below. **2 cm is a ceiling** on retained primary ash within the full mixed layer. Any prior loss or mixing across those contacts would compromise its use as a ceiling on original deposition. The 73% glass figure belongs to a deeper B horizon. [Miller and Walton (2013), Table 1](https://irma.nps.gov/DataStore/Reference/Profile/2197930) give the matching spruce plot at 40 m elevation. [Miller et al. (2010), Table 1, p. 3](https://irma.nps.gov/DataStore/Reference/Profile/2252085) give the same coordinates as KATM-2009-01-S50. The ABR ID ends in 2016 although the Appendix K heading says 2017. Count this pit once. S65 on the same lake is 57 km away.
* **SWAN-HAM**. Appendix L, pp. 369–370 and Table L1. At Hammersly Lake the C horizon from 5 to 7 cm gives **2 cm** of Novarupta ash with very abrupt irregular and wavy contacts against Oa above and 2AOab below. The disturbed horizons occur deeper in the till. Miller et al. (2010), Table 1, p. 3, place KATM-2009-02-006 above the lake at 705 m. The exposed ridge may have lost ash to wind. This is a distinct pit 29 km from COVI.

The [SWAN plot register](https://irma.nps.gov/DataStore/DownloadFile/744150?Reference=2315057), `SWAN_Veg_Plot.csv` keys 11 and 18, corroborates both lake names, elevations and exposure. Appendix J lacks a discrete named horizon. Appendices M and N describe discontinuous ash broken up by organics on frost-patterned ground. Their mixed pockets cannot constrain the whole retained bed. Appendix O records 6.5 cm at KATM_2015_01_S009, but register key 184 supplies only the name Pike Lake, elevation and terrain. Hold for a plot fix. Generalized toposequences in Figs. 8–9 have no unambiguous pit crosswalk.
