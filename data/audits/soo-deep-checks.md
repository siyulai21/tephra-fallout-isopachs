# Section checks for seven eruptions · 1 January 2027

[Deep sections at Sōo](soo-deep-walls.md) · [Fuji](fuji-enryaku/README.md#rechecking-the-paired-sections-1-january-2027) · [Fujino](shikotsu-1/fujino.md) · [Chūrui](toya/bansei.md) · [Yakima](mount-st-helens-1980/reinspection/TIMING.md#the-axial-station-north-of-yakima) · [Alaska](novarupta-1912/NORTH-PACIFIC.md#martins-1912-field-observations)

## Volume and prediction

Compare with [the preceding registers](https://github.com/siyulai21/tephra-fallout-isopachs/tree/0858c0e55/data/inputs). Keep the registered section model, vents and standard geographic blocks and distal quarter. No field choice depends on a better fit. Values below give integrated bulk volume in km³ and mean absolute log error at measured sections. Lower error is better. Minima, intervals and ceilings are scored separately on the [case pages](../../eruptions/README.md). A dash means no measured test section.

| Map | Volume before → now | Blocks | Distal |
|---|---:|---:|---:|
| Fuji Enryaku | 0.03420 → 0.03590 | 0.694 → 0.774 | 0.212 → 0.169 |
| Sakurajima P15 | 0.26851 → 0.27578 | 0.599 → 0.588 | — |
| Sakurajima P17 | 0.28807 → 0.27567 | 0.482 → 0.577 | 0.873 → 0.440 |
| Tōya | 38.42604 → 38.42644 | 0.965 → 0.965 | 0.415 → 0.415 |
| Shikotsu 1 | 359.066 → 357.971 | 0.632 → 0.634 | 1.182 → 1.173 |
| Shikotsu 1 joint | 195.308 → 199.147 | 0.681 → 0.675 | 1.734 → 1.751 |
| Mount St. Helens | 1.907 unchanged | 1.361 unchanged | 2.040 unchanged |
| Mount St. Helens joint | 2.170 unchanged | 1.485 unchanged | 1.927 unchanged |
| Novarupta | 32.187 → 33.115 | 0.947 → 0.912 | 0.776 → 0.769 |
| Novarupta joint | 31.475 → 33.528 | 1.019 → 0.981 | 0.868 → 0.855 |

Membership changes can dominate those contrasts. For a second comparison, fix the current folds and withhold the same IDs from both editions. Score only unchanged sections in common. Include the two removed Fuji sites in the earlier training set. Each pair below gives the earlier and current errors. The paired exercise reuses field data and gives no independent validation.

* Fuji worsens on 16 blocked measurements (0.726 → 0.774). Five distal measurements barely change (0.1691 → 0.1687). Restoring B10 alone gives 0.03623 km³, B11 alone 0.03281 and both 0.03420. The 8 cm maximum reach varies from 12.27 to 12.33 km, but the 32 cm reach rises from 1.19 to 1.54 km with B11 alone, exceeding the 20% criterion. No 128 cm crossing. The western correlation remains the more consequential uncertainty.
* P15 has only three common blocked measurements (0.580 → 0.588). The five common blocked ceilings and three distal ceilings have zero errors in both runs. P17 worsens across 29 blocked measurements (0.537 → 0.577) and improves on just three distal measurements (0.740 → 0.440). At seven common blocked and four distal ceilings the errors fall from 0.109 to 0.094 and from 0.135 to 0.099.
* For Tōya the 74 unchanged blocked measurements give 0.9761 → 0.9760. Moving H19-1 by another 150 m in each cardinal direction gives 38.4261–38.4270 km³. Omitting it gives 39.4163. Preserve the relocated pit and the separate discontinuous H19-3 lenses as documented in the audit.
* Shikotsu has 247 common blocked and 63 distal measurements. Their errors reproduce the displayed changes within rounding. Omitting OKP1 restores both preceding volumes. A 200 m cardinal shift gives 357.94–358.00 km³ for the whole and 198.72–202.79 for the joint field. At S036 the paired joint distal error rises by 1.45 log units. The long offshore reach remains uncertain.
* At Mount St. Helens, the changed phase attribution leaves the observed whole, fits and errors unchanged. The nearby weather evidence gives time constraints without a secure A3 partition.
* At Novarupta the 75 common blocked measurements improve from 0.993 to 0.944 and the 24 distal ones from 0.792 to 0.784. Joint errors change from 1.091 to 1.013 and from 0.882 to 0.880. The standard blocked interval error instead rises from 0.946 to 1.096. On the nine common intervals it falls from 1.110 to 1.096.

## How much do the Sōo clusters matter?

Follow the [design](soo-deep-walls.md#comparisons-fixed-before-fitting). The ceilings assume sufficient retention of the primary bed within its mapped soil. The 34 constraints share four excavations. Dense spacing could give one profile family disproportionate influence. The table gives km³. The paired displacement test shifts the new locations together.

| Alternative | P15 | P17 |
|---|---:|---:|
| Registered | 0.27578 | 0.27567 |
| Omit new limits | 0.26851 | 0.28807 |
| Omit TATE | 0.29964 | 0.27756 |
| Omit NHD | 0.27732 | 0.27726 |
| Omit NOK | 0.27824 | 0.27728 |
| Omit SKY | 0.27920 | 0.27955 |
| Omit report 139 | 0.30999 | 0.28165 |
| Use only TATE4, NHDA5, NOK1 and SKY14 among additions | 0.31243 | 0.28326 |
| Double the new limits | 0.32547 | 0.28533 |
| Shift 200 m E, W, N or S | 0.27316–0.27835 | 0.27556–0.27579 |

The largest volume difference from the adopted field is +18.0% for P15 with doubled ceilings. At sampled sites the largest symmetric prediction ratios are 1.42 at P15-17 and 1.40 at P17-80. Neither exceeds the stated thresholds. On P15 using just one cut per excavation matters more than omitting the additions together. Check field correlation and retention independently of these tests.

## Martin’s blanket measurements

Both maps underpredict all seven depths. At Douglas, 27.94 cm reported, the single and joint fits give 7.31 and 7.11 cm. Takli has 91.44 against 67.46 and 74.08 cm. Even the five island logs with ordered layers may share settling, exposure and site selection effects. The samples are local and the locations approximate. Do not infer a separate ash pulse from the shortfalls.

| Treatment | Single km³ | Joint km³ |
|---|---:|---:|
| All seven as reported | 33.115 | 33.528 |
| Omit seven | 32.187 | 31.475 |
| Omit the five Kodiak and Afognak group logs | 33.106 | 31.892 |
| Omit Douglas | 32.321 | 32.172 |
| Omit one other log at a time | 32.887–33.390 | 32.586–33.621 |
| Douglas as a minimum | 34.004 | 33.012 |
| All seven as minima | 33.329 | 32.816 |
| Move proxies E, W, N or S together | 32.738–33.404 | 33.141–33.985 |

Use 1 km at Douglas, 4 at Takli and 10 at each other locality for the translations. These are sensitivity distances. Unknown drift direction and rainfall effects preclude a uniform minimum interpretation. Douglas has the strongest individual effect on volume. Inspect its exact churchyard location and compare with nearby upland logs before inferring the original ash depth.

## Geological review

Retain all 22 maps with these qualifications. The peak stays at each registered origin. Displayed contours close and nest. Check the whole and joint maps with and without stations against relief at full, regional and vent scales. Thin diagnostics at 0.1 and 0.25 cm extend beyond the displayed maps. A sharp closure can be plausible even where its exact distance is weakly constrained.

### fuji-enryaku

* **Single**. The 8 cm envelope contains 19 of 20 positions on the northeast fan. The 16 cm line closes upslope of the thinner outer sites. FJ702-127 has 9 cm against 8.94 fitted. Sparse brackets and a 65% tail leave the proximal fall and outer volume uncertain.

### sakurajima-p15

* **Single**. The east to southeast 2–16 cm contours enclose the Sōo walls along the northern flank of the fan. The fitted 6.9 cm at TATE4 respects the 23 cm ceiling. All 35 sites lie inside the 2 cm line, with few constraints farther south. The tail carries 60% of volume.

### sakurajima-p17

* **Single**. The 4 cm envelope contains 49 of 51 sites. The inner 32 cm loop spans the near eastern flank and ends west of TATE4, where 11.5 cm fits under 40 cm. About 30% of volume lies in the tail. The north side relies heavily on conditional ceilings.

### toya

* **Single**. The 4–16 cm loops extend across Hokkaido and southwest over northern Honshu. The relocated 6 cm at H19-1 lies near the 8 cm line and the field gives 8.47 cm there. The offshore sides are poorly sampled and 23% of volume lies in the tail.

### shikotsu-1

* **Single**. The long southeast 8 cm loop contains 465 of 479 modeled positions. The field reaches 13.8 cm at OKP1 against at least 20 cm. Marine points limit the southeast reach unevenly. The tail adds 12% of volume.
* **Subtotal**. The 0.5–256 cm named sum follows the Hokkaido pumice belt. Only the Spfa1 package maps independently. Low margins on the seaward side rely on continuation beyond land logs.
* **Joint**. The 4–1024 cm joint map broadens over the Pacific. The predicted 19.1 cm at OKP1 is close to its minimum only with unassigned material. The large difference from the whole fit cautions against treating the offshore margins as known.
* **Spfa1_package**. The 8–256 cm fan trends east across the Ishikari and Tokachi sections. At OKP1 its 8.36 cm falls well below the Spfa1 minimum alone. Retain the northern shortfall and check the correlation farther north.
* **Unassigned**. The southeast residual carries 177.78 of 199.15 km³. The outer 1 cm loop extends far beyond core support. Unresolved beds and package misfit can both contribute.

### mount-st-helens-1980

* **Single**. The 0.5–8 cm loops run east-northeast along the weather and field stations. The half-centimetre floor encloses 267 of 369 modeled sections. The field gives 3.74 cm at DZ20_20 against 1.9 cm. The far eastern tail remains weakly located.
* **Subtotal**. Only A3 supports a named map. The 0.5–2 cm lobe points north of the main dispersal axis. Proximal ranges do little to locate its thin outer edge.
* **Joint**. The 0.5–8 cm joint loops preserve the eastward reach. A3 widens the northern shoulder. At DZ20_20, 3.85 cm includes just 0.03 cm assigned to A3. Timing does not establish a local A3 thickness.
* **A3**. The northern 0.5 and 1 cm lines fit the near-vent distribution of the early bed. Eleven ranges among thirteen observations and a 73% tail leave magnitude and extent uncertain.
* **Unassigned**. This component accounts for 1.99 of 2.17 km³ and follows the main eastern transect. Press accounts and weather records cannot distinguish individual pulses. Treat the thin distal closure as extrapolation.

The same shapes remain after changing the attribution. Recheck the 5% chord runs on the archived prediction grid with 500 equally spaced perimeter samples, a half-step shift, then 1,000 and 2,000 samples. Outward counts persist. At 0.1 through 4 cm the whole and unassigned fields close sharply at both ends. The shorter closure lies 9–43 km west. The joint field has both turns only at 2 and 4 cm. A3 smooths the upwind side and gives a northern indentation below 1 cm. At 8 cm only the downwind turn remains. The short-chord flags recur at these same tips and shoulder.

* **0.1 cm**. The eastern closure is over 400 km from COOP-245596. Its 1.27 cm supports transport far to the east but cannot locate this tip. The north shoulder lies beside the thin 0.05 cm at DZ21_1.
* **0.25 cm**. The 0.635 cm minimum at ISD-72775524112 allows the lobe to continue east. The tip lies at least 70 km beyond its nearest control. Northward taper is compatible with DZ20_32 at 0.1 cm but the airport minimum to the east is underpredicted.
* **0.5 cm**. The 0.229 cm at COOP-243984 is consistent with thinning near the eastern tip but the single fit still gives 0.46 cm at this station. The shoulder misses the LTM001 minimum of about 1.03 cm. Test it with northern sections.
* **1 cm**. The distal turn is consistent with the elongated plume. Nearby mixed USGS sections and the Rasser ceiling give weak control of the precise edge.
* **2 cm**. LAM001 gives a 2.2 cm minimum close to the turn in the total fields. The residual has no equivalent direct reading. Its nearest support is W7 at roughly 14 km.
* **4 cm**. The tight eastern turn persists near the WH9 and CRA sites. WH9 records 1.15 cm against 3.9 cm in the whole field. The CRA minima do not require 4 cm.
* **8 cm**. The innermost tips differ between layers. CAREY1 reaches 20 cm and CAREY20 only 3.6 cm, with RBW-042 at 4.5 cm. Strong local variation limits the position of this pinch.

### novarupta-1912

* **Single**. The 1–512 cm southeast fan includes 152 of 153 sites at its outer line. The 2 m partial section at PP117 exceeds the local 75.8 cm fit. The Pacific tail contributes 41% of volume and lacks a distal enclosing transect.
* **Single / 32 cm**. The 91° outward turn near 95 km east and 42 km south lies about 5 km from P-NARROW_CAPE. The local 9 cm soil conflicts with 31 cm fitted. Uganik Island has 30.48 cm and supports the regional scale but cannot pin the tip to that soil.
* **Subtotal**. The 0.5–512 cm sum combines near-circular H, northwest E and southeast A and C. Its northeast indentation persists across levels and follows the change in bed dominance.
* **Joint**. The 1–1024 cm field extends to the southeast across Kodiak. At the upper Lethe the 93 cm estimate still misses the 200 cm minimum. The seven undifferentiated depths test the total without defining new letter-unit contacts.
* **H**. The 2–16 cm H loops are nearly concentric within the proximal network. Few sites constrain the western margin and about 72% of volume is in the tail.
* **E**. The 1–8 cm E field extends northwest toward the Mageik and Katmai sections. At West Mageik only the cream 3–4 cm interval isolates E. Its pooled neighbours cannot extend that measurement.
* **A**. The southeast 8–64 cm A loops align with proximal logs toward the coast. Sparse crosswind observations and a 58% tail leave the width uncertain.
* **C**. The compact 64 and 128 cm C loops follow the thick proximal sections south of the vent. Thin extensions rely on a 53% tail. The undivided island deposits do not locate C separately.
* **Unassigned**. Unresolved deposits carry 32.05 of 33.53 km³ and nearly all of the predicted thickness at the five more distant island logs. The long oceanward wing reflects grouped reports and component errors.

In the named subtotal the northeast indentation on 0.1, 0.25, 0.5, 1, 2 and 4 cm lies about (40,46), (32,35), (25,29), (20,23), (15,20) and (12,16) km east and north of the vent. Each has a single inward run at 5% and none reaches 45°. The shorter chords follow the same waist. K192 has at least 19 cm in the whole deposit. Neither K192 nor the more distant Douglas blanket resolves that subtotal.
