# Tōya and Aso-4 core reinspection

Five core records test how field descriptions change the inferred fallout. The earlier Tōya fit used 57 observations, including 12 cm at C9001C. The earlier Aso-4 fit used 117, including 6 cm at Wakasa Bay WB6. The comparisons below replay both inputs byte-for-byte. All alternative fits use the same production model. [Earlier Tōya packet](https://github.com/siyulai21/tephra-fallout-isopachs/tree/fce3d34f8b41bc1d48ac0fcd7ed1f74971797b8c/eruptions/toya/results/wrapped-angular-covariance) · [Earlier Aso-4 packet](https://github.com/siyulai21/tephra-fallout-isopachs/tree/fce3d34f8b41bc1d48ac0fcd7ed1f74971797b8c/eruptions/aso-4/results/wrapped-angular-covariance)

## Field evidence

| Eruption and site | Position (°N, °E) | Logged horizon and principal treatment |
|---|---|---|
| Tōya, Shimokita C9001C (T054) | 41.177300, 142.201350 | **6.5 cm measured.** At 1,180 m water depth, the 2014 data correlate the MIS 5d G4 glass peak to Tōya. The 2018 reinspection measured a continuous very fine ash bed at 61.45–61.52 m below seafloor, with the contacts rounded to centimetres. It records discrete patches at 61.55–61.58 m and attributes them chiefly to loading. The upward shard tail may include redeposition. Retain the authors’ explicit bed measurement and the compiler’s alternative 12 cm under one ID. [G4 glass correlation](https://www.sciencedirect.com/science/article/pii/S1871101414000557) · [Core reinspection, Fig. 3 and §6.2.2](https://www.jstage.jst.go.jp/article/jamstecr/26/0/26_1/_html/-char/en) |
| Tōya, northeastern Japan Basin GH99-1246 | 43.769833, 138.831000 | **1.5 cm measured, provisional identity.** Khim et al. distinguish five ash layers in this 4.81 m gravity core at 3,435 m water depth. They identify the 381.5–383 cm horizon as Tōya and use it in their age model. Their contact depths support the bed thickness. Their correlation uses regional stratigraphy, with no published site-specific glass fingerprint for this bed in the core analysis. The more precise station position in the Aso workbook agrees with their whole-arcminute location. The separate 333–333.5 cm Aso-4 horizon corroborates the existing 0.5 cm Aso-4 observation. [Core study, pp. 329–330 and Fig. 3](https://doi.org/10.1002/jqs.1554) · [Station and Aso-4 crosswalk](../../../data/audits/Aso-4/occurrence-review/rougier-crosswalk.csv) |
| Tōya, Tomakomai Benten BT1 | 42.615561, 141.788192 | **About 1 cm measured.** The unit BT1-7 log describes a pure grey-white vitric bed at 19.32–19.33 m. Glass refractive index 1.496–1.499 and major-element compositions support Tōya. The authors identify fallout below normal wave influence. The enclosing 19.25–19.50 m volcaniclastic sand has parallel lamination. Burrowing above 19.0 m is distinct from the bed. Moist marine sediment can preserve different thicknesses from a land section. No measured correction for loss or concentration is available. [BT1 register, §3.1.1.7, §3.1.5 and Fig. 4](https://www.gsj.jp/data/coastal-geology/GSJ_SGMCZ_S4_2014_04_a_sim.pdf) |
| Tōya, Naganuma Ice NGA-1 | 42.995279, 141.591514 | **Conditional upper limit of 65 cm.** In peat unit 10, the logged white-brown silty to fine-sandy ash extends from 24.65 to 25.30 m. A single internal sample, NGA1R03-T1, contains 92% glass in the counted grains. Refractive index is 1.4949–1.4979, and the chemistry of 15 shards supports Tōya. The two contacts and independent peatland interpretation support testing the whole package as a ceiling if the ash was retained and major compaction or erosional loss did not remove part of the fallout. The glass percentage measures the internal sample alone. The 24.4 m ash is separate. Comparing omission, a doubled ceiling and a complete 65 cm bed exposes dependence on that transfer. [Oka et al., Figs. 13–15 and Tables 1–2](https://hrcg.jp/general_geology/archive/071/03_Oka2023_H.pdf#page=14) · [Sagayama, diatoms and palaeoenvironment](https://hrcg.jp/general_geology/archive/081/02_Sagayama2024_L.pdf) |
| Aso-4, Wakasa Bay WB6 (ASO-LEGACY-067) | 36.488358, 135.427038 | **Located occurrence only.** Sample L53 is from KR15-10 WB6 PC05, section 19, at 1,211 cm core depth and 847 m water depth. Glass chemistry and stratigraphic order identify Aso-4. Table 2 gives section top and bottom of 44 and 50 cm. The authors describe patches of glassy ash in silty clay. They give neither a continuous thickness nor the ash volume or lateral extent needed to turn the sampled span into a primary-fallout bound. [Tables 1–2](https://www.jstage.jst.go.jp/article/jaqua/61/4/61_61.2111/_pdf#page=3) · [WB6-T8 field description](https://www.jstage.jst.go.jp/article/jaqua/61/4/61_61.2111/_pdf#page=6) |

The archived cruise report confirms PC05 navigation. The photograph covers all of section 19. Figure 5.13 labels an ash spot in section 20, where Nagahashi et al. list WB6-T9 (K-Tz). The shipboard description of occasional millimetre- to centimetre-scale ash throughout the core cannot supply a thickness at WB6-T8. The follow-up petrography identifies the section 19 patches. [Operator’s coring register and Figs. 5.12–5.13](https://web.archive.org/web/20240915080816id_/https://www.godac.jamstec.go.jp/cr_catalog/external/metadata/KR15-10_all/file/KR15-10_all.pdf#page=39) · [Permanent cruise record](https://doi.org/10.17596/0002810)

The Tōya records share the adopted eruption age of 109 ± 3 ka. Aso-4 is dated to 86.4 ± 1.1 ka. Those event ages are assigned through correlation. [Tōya field ledger](../../../data/audits/toya/localities.csv) · [Aso-4 field ledger](../../../data/audits/Aso-4/occurrence-review/README.md#wakasa-bay-wb6)

## What the previous fit predicted

Intervals below are the 2.5th to 97.5th percentiles in centimetres. The regional field describes primary fallout. The preserved-bed distribution adds the model’s fitted site variability and spatial dependence. The three additions were outside the preceding fit. C9001C had already been fitted at 12 cm.

| Observation | Previous regional field | Previous preserved-bed prediction | Revised regional field | Regional field with this site omitted from the revised fit |
|---|---:|---:|---:|---:|
| C9001C G4, 6.5 cm bed | 15.9 (8.6–25.8) | 14.0 (4.9–39.9) | 12.9 (4.4–30.9) | 14.4 (5.0–34.1) |
| GH99-1246, 1.5 cm bed | 2.8 (0.4–12.1) | 2.7 (0.3–17.2) | 2.6 (0.6–9.2) | 4.3 (0.5–22.5) |
| Tomakomai BT1, about 1 cm bed | 32.6 (20.9–52.4) | 32.8 (11.3–94.7) | 21.8 (8.5–54.4) | 32.2 (20.5–51.4) |
| Naganuma NGA-1, conditional ≤65 cm | 31.2 (19.7–52.4) | 32.0 (10.5–97.6) | 21.2 (8.5–55.6) | 21.5 (8.6–56.1) |

Tomakomai lies 10.6 km from Machida station 3a at Karumai (T013) and 12.8 km from station 3b at Ninomiya (T014). Each reports 30 cm. BT1 and NGA-1 lie 45.1 km apart. The original model’s preserved-bed interval at BT1 was 11.3–94.7 cm. With the rest of the revised input and BT1 withheld, it is 11.1–94.5 cm. The discrepancy calls for a local preservation or small-scale fallout explanation that the available logs cannot distinguish. The 65 cm Naganuma ceiling allows a regional fallout thickness below 65 cm. Treating it as a measured 65 cm ashfall would imply a different physical observation. [Machida et al., Table 1](../../../data/sources/toya/Machida-Table1.pdf) · [All point and bed predictions](toya-refits.csv)

## Sensitivity of the contours

On the preceding 57-site Tōya background, the adaptive median-map integral is 48.0 km³ at the 12 cm reading, 45.4 km³ with the 6.5 cm continuous bed, and 49.0 km³ without C9001C. Each comparison changes just one station. The revised Tōya scenarios below share all other decisions.

| Tōya fit | Sites | Median-map integral (km³) | 4 cm reach toward GH99-1246 (km) | 16 cm reach toward BT1 (km) |
|---|---:|---:|---:|---:|
| Previous release | 57 | 48.0 | 182.9 | 159.5 |
| Revised principal | 60 | 41.1 | 177.1 | 116.2 |
| Omit C9001C | 59 | 43.0 | 178.8 | 122.9 |
| Omit GH99-1246 | 59 | 44.2 | 215.8 | 113.3 |
| Omit BT1 | 59 | 44.1 | 161.4 | 155.3 |
| Omit NGA-1 | 59 | 41.3 | 177.2 | 117.6 |
| NGA-1 ≤130 cm | 60 | 41.2 | 177.1 | 117.3 |
| NGA-1 as a 65 cm bed | 60 | 41.8 | 177.6 | 125.4 |

The nearest independent bed to WB6 is the 2–4 cm interval at Kaga–Kurosaki (79.5 km). The nearest single measured value is 2.5 cm at Mikata (107.2 km). For WB6 the three matched fits differ only in how they use that station. Most of the change occurs in the location of individual contours.

| WB6 treatment | Sites | Field median at WB6 (cm) | Median-map integral (km³) | 4 cm reach (km) | 8 cm reach (km) | 16 cm reach (km) |
|---|---:|---:|---:|---:|---:|---:|
| Previous 6 cm point | 117 | 6.61 | 605.00 | 1,028.4 | 462.9 | 262.4 |
| Occurrence only | 116 | 6.50 | 605.05 | 1,015.1 | 455.5 | 259.7 |
| Conditional ≤6 cm sensitivity | 117 | 6.54 | 606.03 | 1,014.5 | 459.1 | 261.9 |

Each reach is the distance from the registered vent to the outermost median-field crossing on the WGS84 geodesic through that core. The search uses 10 km steps to 2,500 km, followed by bisection at the outer crossing. Rounding to 0.1 km describes numerical precision. Survey spacing and extrapolation govern geological precision. The adaptive integral in the comparison and the independently rendered map integral can differ slightly. All sensitivity rows retain their effective input hash and fit and integration checks. [Tōya scenarios](toya-refits.csv) · [Aso-4 scenarios](aso-4-refits.csv) · [Replay](../../../benchmarks/wrapped_angular/core_reinspection.py)
