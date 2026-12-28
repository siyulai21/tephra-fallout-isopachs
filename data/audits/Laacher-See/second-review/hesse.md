# Two Hessian sections of Laacher See Tephra

The German section logs resolve two sites that [the earlier review](localities.csv) held out. Each adds one thickness to the [reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0b8a42a9f7e4e5f6d40649a024b9cda5441c97cb/data/inputs/laacher-see-hesse-reported.csv) and one undivided bed to the [phase register](../../../inputs/laacher-see-phases.csv). The [receipt](hesse-provenance.json) identifies the source files, surveys and remaining [495 probes](archive-core-probes.json). The [previous survey](nussbaumer-provenance.json) used neither thickness.

| Section | Typical preserved bed | Position in WGS84 | Basis |
| --- | ---: | --- | --- |
| LST-240 · Bad Soden | 15 cm | 50.1438664° N, 8.5026918° E | Excavation section midpoint, Fig. 1 |
| LST-361 · Zwingenberg A | about 2 cm | 49.7068037° N, 8.5809723° E | Borehole A, Fig. 1 |
| ZWI-B · Zwingenberg B | occurrence only | 49.7081608° N, 8.5833176° E | Borehole B, Fig. 2 |

The preserved band is enclosed at each accepted section. This supports local completeness, independently of the ash's volcanic member. Both are `undifferentiated_distal` with unknown phase attribution. No particular LLST, MLST or ULST package can be isolated from these logs.

## Bad Soden am Taunus

[Röhr (1987), Geologisches Jahrbuch Hessen 115, 239–244](https://doi.org/10.23689/fidgeo-11917), pp. 239, 242–243 and Figs. 1–2, describes the 1985 Kronberger Straße excavation. The abstract and field description agree on a usual thickness of **15 cm**. The layer rarely expands to 20 cm and also thins locally. The 20–30 cm mixed deposit listed in LSTbase 240 cannot represent a typical primary section. Use one representative bed through the intact lake succession between the underlying chalk or silt and overlying carbonate sand. Exclude the scours, lenses and disturbed eastern shore where waves and organisms mixed material. Local redistribution in the lake remains possible.

In the west the lower pale pumice makes up about a quarter to half the bed. A darker, finer ash lies above it. The study does not pair an internal boundary with the typical total at a single station. Keep the units together. The variably swollen deposit supplies neither a second reading nor a lower bound of 20 cm.

### Locating A–B

[Plan, inverse-projected point and enlarged detail](bad-soden.svg) adapted from Christian Röhr, p. 240, Fig. 1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figure numbers identify the plan and section, with just one A–B profile. The red ring marks its midpoint, an excavation-scale proxy. The paper gives no coordinates for an individual 15 cm reading.

* Render PDF page 2 at 2700 pixels on the long edge, unrotated MediaBox 479.76 × 685.68 pt. Crop 1080 × 904 at (454, 288). The command is `pdftoppm -scale-to 2700 -f 2 -l 2 -singlefile -x 454 -y 288 -W 1080 -H 904 -png 17677.pdf soden`. The PNG SHA-256 is `a1c64638e523113b3f5793b1470e19cbd3af126d0d2dd151f39d64d55b128810`.
* From the crop's upper left, x increases east and y south. The grid cross (781.5, 178.5) reads 346460 / 555660 in tens of metres. The 60 m bar spans x = 213.5 to 411.5. The endpoints (385.5, 435.5) and (689.5, 399.5) give a midpoint (537.5, 417.5). Thus E = 3464600 − 244 × 60/198 and N = 5556600 − 239 × 60/198, or **3464526.06 / 5556527.58 m**.
* The line measures 92.8 m on the plan. Fig. 2, p. 241, gives 91.4 m horizontally (715 pixels against 156.5 per 20 m). Its vertical exaggeration is about fourfold. All thicknesses come from the text. A separate 1350-pixel rendering gives midpoint (497, 352), cross (617.5, 233) and 99 pixels per 60 m, a shift of 0.96 m. This checks repeatability only. A single control cannot establish an independent registration error. Allow at least half the profile length, roughly 50 m, for location within the excavation.
* The location between the station and Königsteiner Straße is 360 m from the LSTbase locality, 15.85 km from the nearest prior thickness (LST-311). The inverse transform of the stored position returns (537.50, 417.49).

## Zwingenberg in the former Neckar floodplain

[Hoffmann & Krzyzanowski (1984), Geologisches Jahrbuch Hessen 112, 77–81](https://doi.org/10.23689/fidgeo-12295), p. 78, Fig. 1 and accompanying text, place the **approximately 2 cm** band in Aufschluss A of the NE–SW transect. The 3.50 m value is burial depth. The nearly pure pumice tuff occurs within Allerød loams and clays (units 7 and 6). Augite, brown hornblende and titanite support identification as Laacher See ash. The discrete enclosed band supports a local bed thickness, with some risk of overbank redistribution. No geochemical member identification follows.

The NW–SE label in LSTbase 361 belongs to the other transect, Fig. 2, p. 79. There the evidence at B is an admixture. The key gives R346985 H550788 at A and R347002 H550803 at B, **227 m apart**. Keep B as an independent occurrence without a thickness. Neither the host interval nor other macroscopic traces give additional measured beds. A is 916 m from the compiler point and 15.75 km from the nearest previous observation (LST-334).

For both studies the conversion assumes DHDN Gauß–Krüger zone 3, EPSG 31467, with ten metres per final printed digit. Transform easting and northing to EPSG 4326 using pyproj with `always_xy=True`, DHDN to WGS 84 (2). The papers do not independently confirm the datum. Extra digits support reproducible overlays.

## Other leads and sensitivity

The FID GEO search included Laacher Bims, Bimstuff, LST and Alleröd records from Hessen and Berlin–Brandenburg. Hahn & Opp (2011), Table 1, overlaps the register. Strahl (2005), pp. 88–90 and Fig. 1, indexes occurrences across 41 profiles. Pechsee and Langes Fenn still need a measured layer tied to a specific core. The [gully deposits](https://doi.org/10.23689/fidgeo-4332) mix channel material. At [Nahe](https://doi.org/10.1111/bor.12468) varve thickness alone cannot bound the ash.

In a sensitivity calculation with Steered Phase Shapes, 1,440 angles, 385 radii and segmented thinning, the earlier survey gives 22.37 km³ and the two added beds give 21.91 km³. Omitting Bad Soden gives 22.16 km³ and omitting Zwingenberg gives 22.06 km³. Using the rare 20 cm swelling instead gives 22.07 km³. Treating both readings as ceilings gives 21.51 km³. See the [publication fit](../../../../eruptions/laacher-see/results/steered-phase-shapes/README.md) for the full-resolution result and holdouts.
