# Bahía Craft, Las Piedritas prodelta

The [KAL station review](TEPU.md#layer-identifications-at-ten-undivided-kal-sections) identifies a second-pulse contribution to ten land totals. All measured amounts and the T7 interpretation remain unchanged.

## A buried 2015 fall in PIE1-10422

[Losano et al. (2024)](https://doi.org/10.1002/dep2.274), pp. 5–6, 8
(Fig. 6) and 11 of the [repository PDF](https://hdl.handle.net/11336/242901),
describe a 46 cm core from Lago Nahuel Huapi taken in April 2022. On p. 6
they locate the core at 40°47′07.8″ S, 71°37′47.2″ W (−40.785500°,
−71.629778°). Assume WGS84 for the reported angles. At 102.75 km from
Calbuco toward 54.3°, this core lies 2.64 km from the prior nearest
record RT2-c1. Neither the nearby wet meadow nor an upstream outcrop
is the core position.

T7 is the upper fine brown ash, with 80% vitric fragments and 20%
minerals. The authors attribute this bed to Calbuco 2015 from its
petrography and glass morphology. They distinguish eight primary
lacustrine units with no evidence of reworking from remobilised material
on land. Organic-rich background sediment brackets T7 on both sides.
Use a complete local section with an undifferentiated distal bed and
unknown pulse attribution. There are no logged 22, 23 or 30 April
subcontacts. The deeper Calbuco beds T3 and T4 predate this eruption.
T6 belongs to the 2011 Puyehue–Cordón Caulle eruption.

## Why the reading is an inferred 0.3–1 cm range

The paper reports a magnetic susceptibility peak at **3 cm depth**.
The reading comes from the bounded bright layer in the X-ray and its
matching tephra band in Fig. 6. The authors recorded the radiograph
before splitting the core. They measured susceptibility every 0.5 cm
and took bulk organic matter samples every 1 cm. Neither increment
defines the thickness of T7.

1. Extract the embedded JPEG from PDF page 8 with
   `pdfimages -f 8 -l 8 -j article.pdf fig6`. Use the 4134 × 2165 image,
   zero-based pixels from the top left. The 0, 5 and 10 cm ticks fall
   at y ≈ 179, 384 and 589, giving 41 pixels/cm.
2. At x = 430 the T7 shading spans y = 295–309, about 0.37 cm.
   The band for T6 spans y = 445–585, about 3.44 cm. The text gives
   6.5–10 cm for T6. This checks the scale and the use of variable
   bed bands across the profiles. The shading alone is imprecise.
3. The radiograph shows a bright lens with a less distinct lower edge.
   Check the central core away from the wall. Convert the JPEG to
   grayscale (Pillow L) and average each row over columns x−7 to x+6
   inclusive. Use mean brightness at y = 250–269 as the local background
   and the maximum at y = 290–324 as the peak. In y = 275–339 compare
   the bright interior with its diffuse margin at two fractions of
   peak contrast above background. These thresholds test reading
   sensitivity and do not identify chemical contacts.

| x | Half contrast, y inclusive | 20% contrast, y inclusive |
| ---: | ---: | ---: |
| 260 | 295–317 | 293–329 |
| 300 | 297–320 | 295–327 |
| 340 | 300–322 | 296–330 |

The bright interior is about 0.56–0.59 cm and the wider band
0.80–0.90 cm. Round outward to include both the narrow plotted band
and the diffuse radiographic span with edge uncertainty. Retain a
single **inferred interval of 0.3–1 cm**. The endpoints express reading
uncertainty, not reported field extrema. The ranges from neighbouring
land sites play no part in the reading.

| Source | SHA-256 |
| --- | --- |
| Losano et al., CONICET 11336/242901 | 92736063c9d702f8cb71b4c023948d9d5fadf5ceb66b18f48fb8201219f3e62c |
| Embedded Fig. 6 JPEG | c71b7ce966652676d9f3de79f4a5d1ea38bb3fdac1314d327ca77da82723f29c |

## Separate check on unresolved land stations

The uncertain [KAL18 and KAL21 positions](TEPU.md) remain open.
[Castruccio et al. (2016)](https://doi.org/10.1007/s00445-016-1058-8)
Table 4 identifies KAL 18 and KAL 21 as 2015 pyroclastic density
current samples, alongside KAL 19B and KAL 22B. Their numbering cannot
by itself locate the airfall measurements in Romero et al. A position
tied to the fallout section is still needed.

## Regional fit after the field review

The [current map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/calbuco-2015/results/angular-reach+regional-flanks/deposit.png) uses 257 regional observations. There are 279 entries in the phase register. With Angular Reach and regional flanks, the whole-Earth median map integral changes from [0.3825 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/2d6c31bc630db1ad4f19b26f5d083991d1cfc515/eruptions/calbuco-2015/results/angular-reach+regional-flanks/README.md) to **0.3827 km³**. The prior fit omits only the new observation, so the volume comparison also measures its influence.

The nested northeast lobe reaches across the lake district, but the 1 cm display floor encloses just 110 of 257 sites. The 0.48 cm median at Bahía Craft fits the 0.3–1 cm interval beyond the plotted line. The unsampled 239° sector and weak quadrant coverage limit extrapolation.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.328 (188) | 94.1% | 1.758 (8) | 1.348 (7) | 2.844 (54) |
| Quadrants | 2.022 (188) | 74.4% | 4.061 (8) | 0.046 (7) | 6.108 (54) |
| Outer distance band | 1.531 (35) | 100.0% | 1.270 (2) | 0.113 (4) | 2.175 (24) |

Measured negative log loss before and after the change, in table order, was 1.324 → 1.328 · 2.022 → 2.022 · 1.589 → 1.531. Smaller values indicate better prediction. Compare like observation types. The 95% column is measured coverage averaged across populated folds. Outer holdout membership compared with the previous edition — Added `V-Cz.7`. [Predictions by fold](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/calbuco-2015/results/angular-reach+regional-flanks/folds.csv).
