# Checking the 1992 Novarupta volume estimates

18 December 2026 UTC · [Implications for the map](README.md) · [Station audit](../../data/audits/novarupta-1912/README.md#the-printed-stations)

## Which volume?

Compare **primary fallout as accumulated** from 6–8 June 1912 including delayed settling. A late bed can include material ejected hours earlier. Two papers report the same surveys from different perspectives.

* [Fierstein and Hildreth (1992)](https://doi.org/10.1007/BF00430778), pp. 676–682. Figure 18 and Table 5a give the separate fall packages. Read across the first three volume columns for the amounts to the change of slope, beyond that break and in total. Read Table 7 for the percentages beyond each 1 cm contour. The [archived article](https://zenodo.org/records/1232468) in captures dated 2020-12-04 and 2026-01-09 gives the same 39-page scan, SHA-256 `0e38b4d542cab2ea60c6a26b1cf70019fd645a179ca79df95f7e504aa894cd67`. Subtract 645 from the printed page for the PDF position.
* [Fierstein and Nathenson (1992)](https://doi.org/10.1007/BF00278005), pp. 160–161, 164–165. Equations 9–17 and Table 6, two slopes, entries 10–13. The last contour treated as reasonably closable is 1 cm in each case. Material beyond it comes from extrapolating the outer slope. SHA-256 of the copy checked against the print layout `3b41438f8290e2c4d2c68ba1b7e201380a279829f124100707e15b8c23fc8259`.

| Fall package | Accumulated km³, Table 5a | Outside own 1 cm, km³, Table 6 | Calculated share | Printed share, Tables 6 and 7 |
|---|---:|---:|---:|---:|
| A | 5.10 | 0.48 | 9.41% | 9% |
| B1–3 | 2.33 | 0.33 | 14.16% | 14% |
| CD + E | 2.70 | 0.20 | 7.41% | 7% |
| FG + H | 7.05 | 0.80 | 11.35% | 11% |
| Sum before overlap | 17.18 | 1.81 | 10.54% | |

The third value really is **7%**. Appendix 1, p. 682, gives 1.03 + 0.68 + 0.79 + 0.20 = 2.70 km³ before composition and density adjustments. Only the last term lies outside 1 cm. The prose range of 9–14% on p. 679 and in [Hildreth and Fierstein (2012), p. 87](https://www.arlis.org/docs/vol1/D/795250655.pdf#page=103) misses this row. The latter copy has SHA-256 `e2fdedb34c0ab3166e0a1d057876d28157f7a7d7ae455401eee13f5c4a41c57c`. Table 6 alone gives 1.81/17.2 = 10.52% using its coarser totals. The earlier [14% test](../../data/audits/novarupta-1912/RESULTS.md#how-much-fallout-is-thinner-than-1-cm) used only the largest rounded share.

**Reassignment changes the question.** Table 5a subtracts 1.55 km³ of rhyolitic ash from later packages and assigns about 1.40 to A and B, allowing 10% of the 1.55 for co-ignimbrite ash. Dacite transfers of 2.47 cancel. This yields 6.15, 2.67, 4.76 and 3.44 km³ by eruptive origin (17.02 km³). Table 7 gives B as 2.68. The accumulated B intervals in Appendix 1 sum to 2.32. Retain these small discrepancies. We use neither the adjusted series nor dense-rock equivalents for comparison. Table 5b also changes integration method, precluding subtraction to estimate a tail.

## Reintegrating the layers

Use $u=\sqrt{\mathrm{area}}$ in km. For $t=a\exp(-ku)$ in cm the volume from $u$ outwards in km³ is

$$
J(a,k,u)=10^{-5}\int_u^\infty 2x a e^{-kx}\,dx
=2\times10^{-5} a (1+ku)e^{-ku}/k^2 .
$$

With distal coefficients $b,l$ and break $s$, the total is $J(a,k,0)-J(a,k,s)+J(b,l,s)$. The thin part is $J(b,l,\log(b)/l)$, excluding the centimetre under the thicker deposit. The [arithmetic](../../benchmarks/novarupta_layers.py) gives the following results with all printed coefficients and breaks taken literally.

| Package | Total km³ | Thin km³ | Thin share |
|---|---:|---:|---:|
| A | 5.10257 | 0.48098 | 9.43% |
| B1–3 | 2.30675 | 0.32960 | 14.29% |
| CD + E | 2.71447 | 0.20528 | 7.56% |
| FG + H | 6.96213 | 0.79062 | 11.36% |

Literal replication fails in the last places. For example the third share rounds to 8% and the last total to 7.0, versus 7% and 7.1. The literal sum is 17.08592 km³. Joining the lines at their intersections gives 17.08644. In both cases the thin volumes sum to 1.80648.

**Rounding can explain the accumulated results.** The [numerical tests](../../tests/test_novarupta_layers.py) supply continuous examples within half the last place of each coefficient and break. They reproduce all four total, outer and ratio entries of Table 6, the two sides of each break and their totals in Table 5a, and the accumulated thickness bands of Appendix 1 at displayed precision. These examples were chosen to fit the numbers. The original unrounded parameters remain unknown. A separate process estimate remains unexplained. Extending B's inner line alone to infinity gives 0.975 km³ against 0.81 for the strictly plinian column. We have no basis for equating that extrapolation to the dashed fit in Fig. 18.

**Conservative comparison.** Vary all intercepts and rates independently by half the last displayed digit. A continuous two-slope profile takes the higher exponential at each $u$. Smaller intercepts and larger rates give a lower profile, and conversely for the upper. The cap, excess and total are monotone in this ordering. Thin volume generally lacks that property, but here its formula $2\times10^{-5}(1+\log b)/l^2$ has the same extrema. The entire unbounded-plane correction beyond Earth's area is below $10^{-98}$ km³. Dropping the additional constraints on printed breaks and outputs gives an intentionally broad comparison. Ratios at profile extrema need not bound the fractions.

If a cumulative 1 cm footprint of area $M$ is specified, even the thickest $M$ km² from each layer can only contain part of that layer's volume. The rest bounds the thin amount from below. For areas here, sum $J(b_i,l_i,\sqrt M)$ from the lower profiles. Bound it above by the smaller of the maximum thin sum and the maximum cap sum less $10^{-5}M$. The [replay](../../benchmarks/novarupta_layers.py) gives necessary ranges of about 0.920–1.855, 0.286–1.855 and 0.125–1.382 km³ at 120,000, 218,922 and 305,739 km². No claim of attainable endpoints. Changing slopes by more than printing precision can matter. At the favourable limits a further 6.5% reduction of all outer rates would raise the cap ceiling by a factor $1/0.935^2$, enough to remove the interior cap objection alone. It would also change the totals.

## How large was the 1 cm footprint?

[Design](FOOTPRINT.md) · Fierstein and Hildreth, pp. 646 and 648, Figure 2. Include offshore areas and thicker interiors. The outer dashed contour is labelled 1 cm. Connect broken segments across labels and the western closure near Naknek. Without an interpolation across these gaps no unique area follows.

* A reader given only the figure and caption estimated **218,922 km²** by polygon area. The 0–100 km bar measured 652 pixels at 1152 dpi. Horizontal strips at 192 dpi gave 219,419 at that scale. Alternative western joins changed the estimate by less than 400 km². A combined variation in stroke placement, joins and bar endpoints gave roughly 209,000–228,000. A reader who had seen the text measured 217,300 and 218,600 on separate renders.
* Our further check used Poppler `pdftoppm -f 3 -singlefile -scale-to 3000 -x 150 -y 310 -W 1350 -H 1150 -png`. The outer centreline gave 528,903.5 square pixels with a 156 pixel bar, or 217,334 km². The inner **3 cm** contour gave 97,306. Varying the outer line by a 10 pixel buffer either way and the bar from 153 to 159 pixels gave 197,347–239,023 km².
* As a scale check, fit a similarity by least squares from the six town squares to WGS84 Lambert azimuthal equal-area coordinates centred on 58.2654°N, 155.1591°W. Match by feature ID in [USGS GNIS Alaska](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_AK_Text.zip), `Text/DomesticNames_AK.txt`, ZIP SHA-256 `f955feecacd4e62edb1b86f55cf490daba3c70c4433b191e5136f567483322ff`. With crop pixels right and down use Anchorage 1398242 (805,33), Homer 1413141 (655,309), Seldovia 1413937 (623,373), Naknek 1406798 (153,438), King Salmon 1404738 (177,466) and Kodiak 1404875 (572,641). Reverse pixel y. The scale is 0.62716 km/pixel with 8.09 km root mean square error, maximum 15.8 at Seldovia. This gives 208,035 km², or 204,835–213,130 omitting each town in turn. A full affine fit gives 206,418 and a leave-one-out range of 200,055–211,635.

**Flag the conflict.** The difference from the text's 120,000 km² survives the 20% criterion. The printed lines, town names and scale cannot establish the projection, original planimeter result or reliability of the inferred offshore boundary. These are graphical sensitivity checks. Decline to use either area to choose among fits or infer a local observation.

## Review record

18 December 2026 UTC. The first five assignments began separately with the [reader guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at `fea776a7dbccc85af3688a57fa5afac9869ffbed` and only the question and sources identified below. Each used one numerical thread, private scratch and a saved design before inspection. No prior project estimates or shared drafts. The two literature readers could follow public citations and thus saw some of the same evidence. SHA-256 values identify the saved answers before comparison. This page preserves the substantive readings and the director's reconciliation. The private working files, scans and tracings are outside Git. Retrieval of those files in another session is unconfirmed.

| Assignment and stopping rule | First result and subsequent check | Answer SHA-256 |
|---|---|---|
| Original distal fractions, Fierstein and Nathenson. Match within half the last digit or flag. By 21:43 UTC, <450 MB. | Indexed text gave 9, 14, 7, 11%. The search also exposed the later prose range. Full derivation led to the rounding examples. Director checked the print layout, equations and arithmetic. | `49ec5cda5b8f8a860542431e20a4a0f630ad4610006c50b3a6e8c6f0be2a5e75` |
| Deposited and erupted quantities, Fierstein and Hildreth. Check headings, footnotes and arithmetic. By 21:43, <450 MB. | Indexed text gave 17.18 versus 17.02 and four tails summing to 1.81. The reader recovered the scan and found the area conflict. The director checked the tables and figure. | `d3fb2a2a18ab7ab29f13cd8acddff8c619884bcea5e4b146cf58ec2afdfe6cb7` |
| Numerical integration, only the [grid](PLAN.md) and interpolation convention. Require 0.1% agreement. By 21:39, six CPU minutes, <200 MB. | $V=20.530088$, $D=6.621605$, $C=9.678996$ km³. Matched spatial and thickness integrals. | `1aab03f82e170605983850ea1baeef9fc9d34828bd92d1461ff15b36e9cc3765` |
| Printed field data, Table 3a and same article. Flag ambiguous entries before [sheet](../../data/sources/novarupta-1912/stations.csv) comparison. By 21:48, <220 MB. | All 30 matched at print precision. Both readings distinguish the FGH samples. Section 64 lies upwind to the northwest, correcting the first note's directional description. | `5b9e96a37626dd3663e0a32d824f4eda044fc6a49b7243fba85677876cf97044` |
| Only Figure 2 with its caption. Require area methods within 5%, arithmetic within 0.1%. By 21:49, <200 MB. | About 220,000 km² at bar scale. A known rectangle passed and strip and polygon results agreed. No text or fitted area seen. | `e8daf3ab97c317a6ea6b7727157bbdb2a04fc9b6ca818d8733cadb14f1cf6a4d` |

**Grid check.** The numerical reader clipped in angle on each cell of the periodic log-bilinear surface and integrated radially by Gauss–Legendre quadrature. Reversing the order with 32 nodes gave the same results to displayed precision. Independently integrating area from 0 to 1 cm gave 9.67899588 km³ at 32 azimuths per angular interval and 4,096 panels with eight nodes each in negative log thickness. Include the complete disk below the grid minimum. All 44 outward increases occur on the last radial step far below 1 cm. A first-crossing convention could still fail at smaller thresholds. The survey code keeps all crossings. On 35 maps the largest difference from two scrambled spatial samples per map was 0.04374% of total volume. This last check applies to the volumes. The separate Novarupta area check used the grid itself.

**Informed critique.** The sixth reader had the proposed conclusion and the working comparison, code, tests and published grid. Budget two CPU minutes and 100 MB by 21:55. Answer SHA-256 `c9d457e71c01d0c5e488246b086fe78dfc4dc4082458df3da6907ffa38002552`. With eight subdivisions per cell axis, clip at 643 km and multiply each subcell area by its least corner thickness, allowing $10^{-10}$ in log10 cm outwards. Count thin volume only where the highest corner remains below 1 cm. Cap the least thickness at 1 for the other bound. This gives at least 1.9619 and 5.0463 km³ respectively. Our separate angular envelope confirms the first inequality more tightly. The reviewer identified dependence between the two draw conditions and the wide range of selected totals. We retained the original test, checked individual changes on refinement and added the narrower comparison. The reviewer did not adjudicate field evidence.
