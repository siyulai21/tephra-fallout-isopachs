# Glacier Peak B fallout in the Cascades and northern Rockies

[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#glacier-peak-b/Single) · [Results and validation](../../../eruptions/glacier-peak-b/README.md) · [Reported sections](../../inputs/glacier-peak-b-reported.csv) · [Survey input](../../inputs/glacier-peak-b-fitting.csv) · [Phase register](../../inputs/glacier-peak-b-phases.csv) · [Station decisions](stations.csv) · [Sources and hashes](provenance.json) · [Sensitivity](sensitivity.csv)

**Steered Phase Shapes Single estimates 15.77 km³ of bulk airfall** from 26 sections at 24 positions. The extrapolation beyond 0.707 cm adds 6.29 km³ (39.9%). Many eastern beds could instead be G. Removing the six Wyoming beds explicitly labelled B or G gives 12.10 km³. Withholding the western block leaves too little information to fit Single. The spatial score thus excludes the three thickest observations.

## Eruption boundary

The [USGS eruption history](https://www.usgs.gov/volcanoes/glacier-peak/science/eruption-history-glacier-peak) distinguishes six explosive eruptions late in the Pleistocene. [Porter (1978)](https://doi.org/10.1016/0033-5894%2878%2990011-X) documents intervening beds and different dispersal directions. [Carrara (1989)](https://doi.org/10.3133/b1902), pp. 9–10 and fig. 4, describes distinct G and B plumes and identifies B toward Lost Trail and Cub Creek. [Kuehn et al. (2009)](https://doi.org/10.1016/j.yqres.2008.11.003) give 13,710–13,410 cal yr BP as a shared two-sigma age bracket. The chronology alone cannot distinguish the eruptions.

This edition takes the entire younger **B** fall. The Phelps Creek section records B above T, M, N–C–F, [G](../glacier-peak-g/README.md) and I. Those other beds, including the chemically distinct Irvine deposit, supply no thickness to B. No source resolves an internal package of B that can be mapped independently. The three western B totals use `ALL` and `cumulative_all`. The 23 distal sections retain `undifferentiated_distal` with ambiguous B attribution in 21. No internal pulse can be assigned even at Wildcat and Williams. There is one Single layer and no joint interpretation.

## Inventory and coordinates

Read the [Kuehn station table S1](https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0033589400005779/resource/name/S0033589400005779sup001.pdf) alongside [glass analyses S2](https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0033589400005779/resource/name/S0033589400005779sup002.pdf) and [dated horizons S3](https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0033589400005779/resource/name/S0033589400005779sup003.pdf). The publisher declined fresh supplement requests. I re-extracted S1 from the archived copy and used the earlier S2 and S3 text extractions. The [shared inventory](../glacier-peak-g/stations.csv) retains S1 page, N, positive W, bed and literal thickness cell for every key. Join by Key to the [B decisions](stations.csv) for depth to base in metres and the B selection. The 135 numbered sites skip 64 and 110, site 51 adds two more logs and u01–u21 are unnumbered. Of 158 records, 20 contribute, 30 lack a B width, 58 concern other beds, 29 are unresolved and 21 have explicit holds. Six further sections come from Morgan and Larsen.

Read each multi-line cell horizontally and keep the **cm** column separate from depth in **m**. Preserve approximate readings in the notes, including each of the six separate ~1 cm entries. Blanks, depths, names, sample codes and occurrences carry no implied thickness. Elkwater sample B is G. Cold Springs Canyon conflicts with UA1409 G. Yakima Canyon's 1.1 and the offshore TT063-13 interval 4.01–4.05 are in the depth column. No contour supplied an observation.

Use the [Glacier Peak summit](https://volcano.si.edu/volcano.cfm?vn=321020) at 48.112° N, 121.113° W as vent proxy. Convert west longitude to negative once. Distances in the ledger are WGS84 geodesics from the adopted point to a locality control in the [USGS names register](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_National_Text.zip) or [Neotoma](https://www.neotomadb.org/). A town, pass or lake centre checks the area only. Keep the paired S1 position where no better primary site record is available. The original individual maps for Gough and Foit could not be confirmed. There was no phase-map overlay or cross-coordinate addition.

## How each section enters

The section flag describes local preservation. For all 26 I judge the reported B horizon to be captured, conditional on its identification and on retention at the site. This includes ceilings where the recovered material may exceed primary deposition. None of the retained logs reports a missing B contact from erosion, excavation or a core ending in the ash. A bounded thickness need not be a precise primary measurement. The fit uses 14 measurements, three ranges and nine upper limits.

### Washington and Montana

* Trinity (116) has 111 cm of B, UA147, above T. The detailed succession and finite thickness support using the full bed despite incomplete information on cover. Its position is 128 m from Trinity and 19.95 km from the vent. It is the only section within 80 km.
* Chelan Falls and Orondo (76 and 103) report about 30–40 and 18 cm of B. Gough's separate B identifiers T-1.2.4 and T-2.4.1, the underlying M and G beds and charcoal 95 and 75 cm above B (S3 Beta-61557 and Beta-66788) support complete sections. They are 17.805 km apart despite the repeated **G** key T-1.2.6. Town centres are 5.19 and 3.74 km away. Neither point was moved to the town.
* [Foit et al. (1993)](https://doi.org/10.1139/e93-042) report two Glacier Peak beds at Kearns, Lost Trail, Marys, Wildcat and Williams and caution that conventional microprobe chemistry alone does not identify B. Use the upper bed with the separate G below and sediment above. S3 places dated material around the pairs. Keep Kearns' third, basal trace separate. Wildcat falls within Neotoma site 10416. Williams lies 2.25 km from the lake centre, in the fen locality. S2 calls UA1292 distal B. At Wildcat the B ceiling is 0.2 cm, distinct from the 0.1 cm G ceiling.
* The three Marys logs share S1's rounded coordinates 0.53 km from Lolo Pass. S3 WSU-4260 and WSU-3866 concern separate cores. Core 1 has possible rewash at 3.36 m above B at 3.55 m. Core 2 lists B and G depths only 2 cm apart despite a G minimum over 5 cm. Do not derive a width from that spacing. Retain the explicit 5 and 10 cm B readings as conditional ceilings because both could include focusing relative to the nearby fen (<0.2 cm). Leave the upper rewash out. Keep all three IDs together in each split.

### Idaho and Yellowstone

* [Bloomfield (1983)](https://preserve.lehigh.edu/_flysystem/fedora/2023-11/preservebp-7979882.pdf), fig. 7, pp. 70, 72, 85 and Appendix II p. 122, distinguishes PC813 from PC812. S-1 lies between banded silt and silty peat in PC-81-3 with a sharp wavy lower contact. Use 166.9 − 166.1 = **0.8 cm**. Its petrography and 1.67 m depth match the Pole Creek report. S1's tentative ~3 cm and rounded 1.66–1.67 m depths are alternatives. S1 locates the kettle in the mapped drainage near Pole Creek Ditch. The later [Cotter et al. record](https://doi.org/10.7202/032645ar) could not be checked in full.
* [Morgan et al. (2023)](https://doi.org/10.1130/B36190.1), figs. 1 and 4A–B, pp. 552–554, 561–563, [Tables S1–S3](https://doi.org/10.1130/GSAB.S.19497224), locate the dome, Frank–Dot, Alder and Cub Creek cores. Their piston and pond logs show five Glacier Peak occurrences. YL16-2A/2C, 3A, 4A/4C, 5A, 6A and YL92-1C, 2A and 3A supply no further identified B. YL16-6A contains reworked local glass. The three short gravity cores give no B thickness. The authors place Yellowstone glass between G and B. Use B only conditionally.
* Use Morgan's position for Alder (0.199 km from S1), retaining S1's 1 cm within the limnic section. YL16-1A has a discrete white 0.1–0.2 cm bed at 2.0 m, below a separate tsunami deposit. At Lewis LL2 retain only the lower 0.3 cm. Neotoma 24553 differs by 0.56 km.
* Morgan S1 explicitly identifies YL92-1A with FD-II. The Frank–Dot name, study, year and position (0.293 km from S1 no. 134) support matching FD2-92. Keep one reading at the registered hole, between the islands. The logged **1–2 mm** at 8.54 m replaces the older 3 cm at 8.43 m. The thin bed shows small displacements but is present just above the base of the 8.57 m core. Fractures end 4 cm above it. The chemical table's 8.62 m exceeds that length. Use the explicit lithologic description.
* Kuehn S1 p. 7 and S3 (CAMS-4973) both identify FD2-92 as **134**. In S1, 66 is Cold Springs Canyon. S1 cites Tiller (1995) and [Theriot et al. (2006)](https://doi.org/10.1666/02075.1). A reported **0.3 cm (3 mm)** in Theriot would imply a tenfold transcription error in S1. I could verify the citation but could not inspect that passage. Morgan's direct description supplies the fitted range. These values refer to one horizon.
* The old Cub Creek UA648 position is 4.07 km from CUB17. Its ~0.82 m is a depth only. Both CUB17 cores plot inside Neotoma 519 and show ash. Only 1B gives a usable width. The 4.95–4.97 m bed dips about 14°, has an uneven base and may contain washed-in ash. Use **≤2 cm** assuming retention, with enclosing sediment and the later Mary Bay deposit above. The S2 sample depth of 8.55 m exceeds the 5.35 m core. Never transfer the width to 1A or UA648.
* At Cygnet, Divide, Emerald, Fallback, Lily and Mariposa, [Whitlock (1993)](https://doi.org/10.2307/2937100) and S1 identify separate buried markers. Use S1's individual approximate widths as conditional B readings given the southeastern plume and nearby B glass at Cub Creek. These are weak assignments. No second thickness comes from the dating horizons. Neotoma sites 528, 681, 776, 796, 1588 and 1651 and the USGS controls distinguish these sites from namesakes. Retain S1 over rounded database coordinates, especially at Divide and the Lily fen.

### Teton lakes

[Larsen et al. (2016)](https://doi.org/10.1016/j.quascirev.2016.02.024), [author copy](https://sites.pitt.edu/~mabbott1/climate/mark/Abstracts/Pubs/Larsenetal16QSR.pdf), figs. 1 and 3, tables 1–3, [NOAA core records](https://doi.org/10.25921/nwn6-q778) and [Larsen et al. (2024)](https://doi.org/10.3389/feart.2024.1391441), figs. 2–3 and [supplement](https://doi.org/10.3389/feart.2024.1391441.s001), figs. S1, S3, S4 and tables S1–S3, constrain four sites. The glass analyses in JEN13-2E and TAG13-2A identify Glacier Peak. Their mean K₂O of 3.04 and 3.05 wt% lies near the B reference (3.00 in Morgan S2). Neither that similarity nor the shared age proves B. Use conditional ceilings given net retention, allowing nonfall sediment within each bracket.

| Core | Marker depth, cm | Basis for ceiling, cm |
|---|---:|---|
| JEN13-1C | 228.5 | 234.5 − 211.5 = 23 between plant material and charcoal |
| JEN13-2E | 184 | ≤2 from the registered photo, inside the 167–191.5 host bracket |
| JEN16-1A | 435 | 448 − 423.5 = 24.5 between plant material and wood |
| TAG13-2A | 34.5 | 42 − 13 = 29 between wood and plant material, with the ash above transitional sediment |

The three Jenny positions are the south shelf, east shelf and central basin. Use the better resolved JEN13-2E record at the eastern site. JEN15-4A, about 4 m away, repeats the marker with a looser 165–190.5 cm bracket. The central composite in fig. 3 incorporates JEN16-1 and JEN21-1. Table S2 gives the same 435 cm marker and correlated sample horizons. Use 1A alone there. The companion 1B and JEN21-1B brackets are 421.5–448.5 and 424–448.5 cm. JEN21-1A, JEN16-2 and JEN15-3 terminate too young. No station combines widths from different drives. Core diagrams mark tephra schematically. Where the individual contact pair cannot be tied to a scaled image, retain the host bound.

**Photographic check.** Use the original 1028 × 1298 image in 2016 fig. 3b, right panel, and 1431 × 1852 page image in 2024 fig. S3. Repeat the [texture comparison](../Mazama/distal-review/jenny-registration.py) with the boxes and scores in [registration.csv](jenny-registration.csv). The three texture tests above and below the layer independently favour JEN13-2, section 1N-2, from the eight comparison strips. The lower window gives 0.745 versus 0.249 for the runner-up. The contact window gives 0.919. With origin at upper left, the 0–10 cm ruler spans y = 15–831. At x = 610–979 the continuous white bed lies inside the deliberately broad y = 251–408 envelope including diffuse margins. Its 157 pixels span 1.92 cm, rounded out to 2 cm. The 4 cm label refers to position along that photograph. No publisher image is redistributed.

## Search limits

English searches used Glacier Peak B, GP-B, Phelps Creek, Late Wisconsin tephra, Rocky Reach, bog, fen, core, borehole and lake names, cruise TT063-13 and Pacific margin drilling, including ODP and IODP. English is the publication and regional language for the US transect. Canadian work was also sought with French terms including *cendres volcaniques*, *téphra*, *tourbière* and *carotte*. I checked USGS, Crossref, OpenAlex, DataCite, library material, Neotoma chronology and site records, NOAA, and the cited field supplements. Some search requests were rate limited. No marine or drilling record yielded both an identified B section and a defensible width. The Porter survey, original Gough logs, McFeely Road and Zangar Junction remain priorities. The older [G inventory](../glacier-peak-g/README.md) also records the blocked map leads.

The [Sheep Mountain study](https://doi.org/10.1016/0033-5894%2884%2990087-5) reports **8 mm** of graded G and an overlying 8 mm redeposit. S1 lists 8 cm there. The [G audit](../glacier-peak-g/README.md#field-changes) now carries the 0.8 cm primary bed. No Sheep Mountain bed enters B. In the combined download the primary width at Frank–Dot cites Morgan. Pole Creek has a direct thesis link in the citation with no verified primary DOI.

## Proximal sections awaiting verification

The [29 December 2026 handoff](https://github.com/siyulai21/tephra-fallout-isopachs/issues/506#issuecomment-8201064133)
transcribes seven widths from [Bégét (1982), OFR 82-830](https://doi.org/10.3133/ofr82830).
The [location worksheet](locator.csv) pairs each **unverified** reading with a trial position.
Page numbers refer to the report PDF. The USGS file and archived scan were inaccessible.
Kuehn S1 p. 4, u08 confirms both units at Carne Mountain but supplies no width.
Check the [report](https://pubs.usgs.gov/of/1982/0830/report.pdf) or the 1981 Washington
thesis (QE3 B416j 1981) for contacts, preservation, orientation and cut locations before
changing either inventory. No trial point enters the catalogue.

**Location tests.** Reproject the USGS historical GeoPDFs at 200 dpi into WGS84 UTM
zone 10N. Read the approximate sheet controls in metres, then convert the offsets to
longitude and latitude. The digits allow repetition of the test. They overstate field precision.

* §1, p. 14. [Holden](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/WA/62500/WA_Holden_241545_1949_62500_geo.pdf) and [Trinity](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/WA/24000/WA_Trinity_244343_1988_24000_geo.pdf) show headwaters and trails.
  The description of a stream cut 30 m south of the trail leaves multiple possibilities.
  Use u08 once, keeping the Trinity station separate.
* §2, p. 15. Use the [Suiattle Pass](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/WA/24000/WA_Suiattle%20Pass_244086_1988_24000_geo.pdf) trail junction checked against Holden.
  The identity of the historic paths still needs confirmation.
* §§4 and 15, pp. 24–25 and 56. On [Glacier Peak](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/WA/62500/WA_Glacier%20Peak_241305_1950_62500_geo.pdf) use a trial point
  southeast of the 6549 ft label and trace Chocolate Creek from the old crossing.
  Verify the spot height, direction of offset and crossing. Treat the two cuts as a group.

**Conditional SPS volumes (km³).** Append each unit to its own register once, with
the three open minima as partial lower limits and the four finite widths as complete
measurements. Exclude intervening ash and leave G absent at §4. Hold the vent and
estimator fixed. Each alternative below starts with all trial readings.

| Scenario | G | B |
|---|---:|---:|
| Published, no trial readings | 70.91 | 15.77 |
| All trial readings | 32.81 | 36.42 |
| Omit §15 | 31.19 | 37.06 |
| Omit both Chocolate cuts | 31.19 | 21.91 |
| Shift together N, E, S or W by the worksheet distances | 32.18–33.46 | 36.05–36.80 |
| Assume vertical widths on a 20° slope at §15, multiply by cos 20° | 32.83 | 36.32 |
| Exclude the 8 cm matrix-rich base of B at §15 | 32.81 | 36.36 |

The open B minimum at §4 has appreciable leverage. The cardinal offsets test sensitivity
to location alone. With all trial readings, the segmented tails still contribute 23.52 km³
for G and 17.11 km³ for B. Predicted G at Dome and Frank–Dot remains 12.92 and
12.84 mm, respectively. B gives 6.03 and 5.88 mm. Each exceeds the entire 1–2 mm
bed reported at its [Yellowstone Lake core](../glacier-peak-g/README.md#southeast-transects).
Do not count these beds a second time in G. The volume response cannot confirm a field reading.

## Map and validation

I checked the 76, 560 and 3,900 km relief tiers with and without stations. All eight 0.5–64 cm levels close. The 64 cm loop reaches about 37 km, supported by Trinity alone at the thick end (111 cm observed, 99.8 fitted). Single fits 17.3 cm at Chelan Falls versus 30–40 observed. Wildcat is 2.36 cm against a 0.2 cm ceiling. The 1 cm loop reaches about 577 km ESE and misses 9 of 12 qualifying measurements. The 0.5 cm loop reaches 953 km toward 110° and encloses 18 of 26 sections. It misses four nominal 1 cm beds in Wyoming. The fit carries a limited-perimeter warning. At Frank–Dot and the dome the fit is about 0.53–0.54 cm, greater than the observed 0.1–0.2 cm. All positions lie between 102° and 132° from the summit after rounding. The opposite flank and crosswind return of the contours have little direct support.

The full-resolution GSHHG mask returns water for the two Yellowstone Lake holes and Alder. Small inland water bodies, fens and shore sites including Jenny, Taggart, Lewis and Cub Creek are generalized as land there. The core registers, site maps and local controls take precedence. No shoreline or station was shifted. The atlas groups 26 sections at 24 locations and preserves all three Marys records. Checks covered the extent with the vent, name and ID searches, popup citations, censored qualifiers, map predictions and both observation and bed downloads.

The [primary results](../../../eruptions/glacier-peak-b/README.md) give mean absolute log errors of **0.726** across 11 of 14 measured beds in spatial blocks and **1.058** for all five distal measurements. The unsupported block includes the three near sections, Wildcat, Williams and all three Marys logs. The two scored ranges average 1.414. Five scored block ceilings and the one outer ceiling have zero violation. Jenny stations can straddle blocks. Neither split is independent validation of a new lake basin.

## Sensitivity and replay

The [69 runs](sensitivity.csv) fix the data choices, splits and thresholds before fitting. Reconstruct the registered phase table with `joint_sps.evidence.reconstruct` using default resolution. Evaluate the segmented Single at all original positions, including any withheld one. R1 and R2 use maximum outer crossings in the fitted projection. V, R1 and R2 flag changes above 20% relative to base. A local flag means a factor above two at any position. Blank results marked unsupported have no fitted field. No scenario determined the accepted reading.

* Omit the listed IDs for each individual or group deletion. Single omissions span 15.18–22.89 km³. Wildcat has the greatest upward effect when removed. Removing all Wyoming, all ambiguous attributions or the proximal three leaves no supported estimate. Removing all upper limits gives 19.91 km³.
* `old-pole` and `old-fd` replace the respective logs with S1's 3 cm, giving 18.40 and 18.38 km³. Both together give 24.27. `pole-1` uses rounded depths. `inventory-fixes` restores S1 coordinates for Alder and FD. `vent` and `registration` shift the vent or all sites 2 km in the named direction. Both sets stay within 15.34–16.44 km³.
* `mary-points` and `cub-point` take the gross core values literally. `mary-thin` halves the two thick core ceilings. `six-range` stresses rounding of the six approximate 1 cm beds with 0.5–1.5 cm intervals. `six-caps`, `western-caps` and `regional-caps` treat those six, sites 43/48/121 or all Wyoming readings as ceilings. The last leaves insufficient support. `unassigned` tries RWL-3 and Lamona as B.
* Treating Chelan's endpoints as exact measurements gives 32.03 and 33.68 km³. This sensitivity to replacing a range with a point argues for keeping the published interval. `trinity-min` and `pair-min` treat 116 or 76/103 as partial. `jenny-host` substitutes the wider sediment bracket. `alternate-drives` replaces the east and central Jenny entries with JEN15-4A and JEN16-1B at their own positions.

**Exploratory check after intake.** Replacing only B09-134's range with a 0.3 cm point at the same position gives 16.98 km³ (+7.7%), including 7.15 km³ in the tail. The 1 and 2 cm reaches become 601 and 340 km. This test is separate from the 69 planned runs.

Run `python -m benchmarks.verify_sources --case glacier-peak-b` and the Glacier Peak B test in [the phase checks](../../../tests/test_phases_schema.py). See the [publication commands](../../../scripts/README.md) for the Single field and interactive atlas.
