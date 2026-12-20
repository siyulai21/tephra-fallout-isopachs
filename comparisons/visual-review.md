# Geological review of the published isopachs

**20 December 2026** · [Reviewed edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/cbc4952db35e5739ca2db5de1a9c6ae22017112b/eruptions) · [Numerical results and source qualifications](principal-volumes.csv) · [Review criteria](../docs/ADDING_METHOD.md#visual-and-geological-review-of-isopachs)

The 37 published plates span 4,583 accepted records, 221 case-specific contour levels and 111 panels. We traced the visible lines in the three views (596 level and panel combinations), checked the figure and grid hashes against their receipts, and queried the median fields at the stations. Notes group adjacent levels where they share a feature. Follow the plate links to see the reviewed shapes and the case links to check the observations and geological scope. The links below follow the current checkout.

**Defer** (27 cases) flags a consequential unsupported extension, a conflict across a group of sites or an unresolved discrepancy in a key feature. Defer geological use of that feature and check its influence on volume. **Caution** (10) indicates more localized discrepancies or limits of legibility and sampling. Keep those qualifications with the interpretation. These are informed judgments about the published footprints. Neither label certifies a reconstruction or changes a fitted field.

Both geological and predictive judgments carry equal weight. The score is geographic mean negative log score on held-out measurements (lower is better). Coverage is for nominal 95% bed intervals. Each populated block has equal weight. Counts use the edition’s measurement classification, including entries still awaiting audit. Compare [minima as one-sided events](field-validation.csv) separately. Median contours can miss individual beds even under a well calibrated model. A blank sector alone supplies neither a zero nor a wind direction.

**Largest gap** runs clockwise from the reported starting bearing, measured from north, to the next fitted station bearing. The fraction integrates the entire median grid over that sector, including thin tails. Compare with the angle divided by 360° for uniform dispersal. The measure misses gaps between distant radii on a sampled bearing and can miss unsupported lobes in smaller gaps. Recompute with [largest_gap](../benchmarks/wrapped_angular/survey_extent.py) using the grid and physical east/north coordinates. Doubling angular quadrature order from four to eight changed no share by more than 0.0001 percentage point.

**Priorities.** [Vesuvius 1631 and El Chichón](../docs/methods/sector-covariance.md) expose opposite-side extrapolation. Mount St. Helens loses the eastern maximum even at the scale of the survey. Separate evidence about depositional phases, secondary thickening and preservation before interpreting any of these shapes as wind transport. All are exposed development cases.

### [Aira caldera-forming eruption](../eruptions/aira-osumi/README.md) · [Plate](../eruptions/aira-osumi/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.177 · Coverage 91.7% · 136 measured · Largest gap 38.8° from 243.2° · 0.4% of volume

**Proximal** The cropped 8–128 cm arcs follow westward thinning, but two southeastern sites with at least 40 m have mapped medians near 5–6 m. **Intermediate** The 128 cm loop follows thick Ōsumi beds, but the cropped 4–64 cm arcs place Sadowara’s 5 cm maximum inside 16 cm. **Full** Island beds constrain the southern side of the 4–128 cm loops, but the 4 cm tip east-southeast lies 189 km from the nearest station. **Next** Check the east-southeast reach against marine cores that distinguish opening pumice from later Aira ash.

### [Aniakchak, 1931 T1](../eruptions/aniakchak-1931-t1/README.md) · [Plate](../eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.889 · Coverage 92.9% · 24 measured · Largest gap 53.1° from 164.2° · 2.3% of volume

**Proximal** The clipped 1–16 cm arcs enclose wall station 38, where no T1 was identified despite a 28.5 cm prediction. Check preservation before inferring absence. **Intermediate** The 1–8 cm lines exit north, while the 16 cm loop misses 41–49 cm beds at northeastern stations 42–44. **Full** Northern beds support the 1–16 cm trend, but the 1 cm line reaches 27 km north while missing eastern 1 cm minima at 52 and 53. **Next** Check preservation and detection limits at station 38 and compare northern reach under the five-site ash omission.

### [Askja eruption](../eruptions/askja-1875/README.md) · [Plate](../eruptions/askja-1875/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 1.536 · Coverage 83.0% · 134 measured · Largest gap 88.4° from 139.5° · 3.1% of volume

**Proximal** The cropped 4–128 cm arcs surround a 256 cm loop that misses 440–480 cm eastern beds yet encloses the 179–200 cm X1 interval. **Intermediate** The 1–16 cm lines exit east. At 6 km along the plume, the 64 cm line misses two 66–70 cm beds amid crowded 32–256 cm loops. **Full** The 1–8 cm loops follow measured thinning to the east coast, while the unlabeled 16–256 cm loops crowd together near the vent. **Next** Check eastern rim registration and the 64–256 cm crossings against the mapped vent area and lake margin.

### [Aso-4 caldera-forming eruption](../eruptions/aso-4/README.md) · [Plate](../eruptions/aso-4/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.373 · Coverage 92.7% · 89 measured · Largest gap 104.4° from 235.2° · 7.8% of volume

**Proximal** The clipped 32 and 64 cm arcs rely on one northern and two southeastern beds, with no station within 80 km of the vent. **Intermediate** The cropped 1–8 cm lines turn east, while the 16–64 cm loops bulge south between isolated southwestern and southeastern cores. **Full** Pacific cores support the 1–8 cm extension east of the 16–64 cm loops, but the southernmost 1 cm point lies 1,160 km from the nearest station. **Next** Check the southern Pacific margin against independent cores and compare the 1–8 cm arcs after omitting CSH1.

### [Changbaishan (Paektu) Millennium Eruption](../eruptions/b-tm/README.md) · [Plate](../eruptions/b-tm/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.273 · Coverage 95.8% · 75 measured · Largest gap 113.4° from 171.5° · 0.7% of volume

**Proximal** The clipped 16–256 cm arcs surround a 512 cm loop enclosing the 150 cm Tianwen bed and rim minima of 1,200 and 1,500 cm. **Intermediate** Northwestern limits constrain the clipped 1–16 cm arcs, but the 32–512 cm loops stretch southeast while 134–135 cm beds due east fall outside 64 cm. **Full** The 16–512 cm loops crowd near the vent, and beyond the sampled 2–8 cm plume the eastern 1 cm tip lies 445 km from fitted sites. **Next** Check the southeastward bend against separate phase records and the offshore reach against cores reporting only ash spots.

### [Calbuco 2015 eruption](../eruptions/calbuco-2015/README.md) · [Plate](../eruptions/calbuco-2015/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 1.425 · Coverage 98.0% · 137 measured · Largest gap 239.0° from 103.0° · 4.9% of volume

**Proximal** The cropped 1–4 cm arcs and closed 8–32 cm loops trend northeast, but the unlabeled 64 cm loop contains only 55 and 58 cm readings. **Intermediate** Northeastern transects constrain the 4–64 cm loops, while the clipped 1–2 cm arcs lack southwestern stations. **Full** The 1–64 cm loops close northeast before an off-map cluster where nearby surveys record 2 cm and 0.4–0.5 cm. **Next** Compare the two surveys near Cz.14 and Cz.15 before extending the northeastern 1 cm line.

### [Campanian Ignimbrite eruption (Campi Flegrei)](../eruptions/campanian-ignimbrite/README.md) · [Plate](../eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 2.219 · Coverage 77.8% · 142 measured · Largest gap 56.4° from 263.1° · 2.1% of volume

**Proximal** The cropped 32 cm arc and 64–512 cm loops extend west over water, while Trecase to the east lies outside 128 cm despite a 500 cm minimum. **Intermediate** Between cropped 2–8 cm arcs and crowded 32–512 cm loops, the southwestern 16 cm bulge encloses both 30–35 cm beds and CET1’s conditional 4 cm ceiling. **Full** The 2–8 cm loops sweep northeast across the Balkans, while 16–512 cm lines cluster near Italy and 21–24 cm Mediterranean beds lie outside 4 cm. **Next** Compare the eastern pumice sections and southern ash cores separately to test how combining the two fallout phases affects direction.

### [Cordón Caulle 2011 eruption](../eruptions/cordon-caulle-2011/README.md) · [Plate](../eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 1.612 · Coverage 84.9% · 75 measured · Largest gap 167.7° from 158.3° · 1.7% of volume

**Proximal** The 1–16 cm arcs turn tightly around northwestern stations, while the southeastern 32 cm loop encloses 55 and 86 cm beds but misses a 38 cm bed. **Intermediate** The 1–2 cm lines exit southeast, and the closed 4–32 cm loops place several 20–28 cm beds between 8 and 16 cm. **Full** The 1–32 cm plume follows southeastern stations, but the 1 cm tip lies about 33 km beyond them and the 2 cm loop misses PC-038’s 3 cm minimum. **Next** Check the 16–32 cm crossings along the southeastern transect and the unresolved zero entries near PC-GPS157.

### [El Chichón eruption](../eruptions/el-chichon-1982/README.md) · [Plate](../eruptions/el-chichon-1982/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.087 · Coverage 96.9% · 63 measured · Largest gap 48.7° from 292.1° · 0.9% of volume

**Proximal** The cropped 1–4 cm arcs track thinner beds north of the vent, but the 4 cm line leaves a 7 cm southwestern bed outside. **Intermediate** The 4 cm loop encloses a 1.5 cm bed east of the vent, while the clipped 1–2 cm arcs cross sparsely sampled southwestern terrain. **Full** Eastern stations support the 2–4 cm loops, but the 1 cm line reaches 57 km south-southwest, 42 km from the nearest fitted site. **Next** Compare the 1 cm reach near 212° with and without ECB-074. The earlier sensitivity followed 244.2°.

### [Mount Fuji Hōei eruption](../eruptions/fuji-1707/README.md) · [Plate](../eruptions/fuji-1707/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 1.255 · Coverage 89.8% · 69 measured · Largest gap 277.7° from 114.7° · 31.8% of volume

**Proximal** The 1–16 cm arcs leave the east frame and the nested 32–64 cm core has just one site inside 64 cm, disputed MK-4 at 60 cm. **Intermediate** The 1–4 cm lines cross the east edge through dense sampling while the 8–64 cm loops crowd together on the unsampled west side. **Full** The 8–64 cm core blurs and the 1–4 cm tips look angular, with 1 cm reaching 41 km past Fujisawa and two thinner sites off frame. **Next** Check the MK-4 and MK-2 unit assignments and trace the 1 cm crossing between Fujisawa and Ichihara on the saved field.

### [Cerro Hudson eruption](../eruptions/hudson-1991/README.md) · [Plate](../eruptions/hudson-1991/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 0.837 · Coverage 88.6% · 122 measured · Largest gap 302.1° from 169.1° · 50.5% of volume

**Proximal** Eight southeast sections constrain the 32 cm rim, but 4–16 cm sweep across the unsampled northwest and 4–8 cm leave the frame. **Intermediate** The 16–32 cm loops follow the southeast transect, but 8 cm encloses the 5 cm Villa Cerro Castillo bed and 4 cm exits east. **Full** The 4–32 cm lines close southeast, but 7–8 cm beds near Los Antiguos lie outside 4 cm and four sites fall beyond the frame. **Next** Check the Chile Chico to Perito Moreno transect on a wider frame and compare these readings with the southern flank around Lake Jeinimeni.

### [Hunga Tonga–Hunga Haʻapai](../eruptions/hunga-2022/README.md) · [Plate](../eruptions/hunga-2022/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 0.131 · Coverage 100.0% · 51 measured · Largest gap 147.3° from 260.1° · 23.7% of volume

**Proximal** Only fragments of 1 cm show, and 2 cm clips east while enclosing the conditional 1.5 cm ceiling on Tongatapu. **Intermediate** The 2 cm loop passes between Tongatapu and thinner beds on ʻEua, while 1 cm clips east and south with only provisional core TM-6 to the west. **Full** The 1–2 cm ovals span a 147° northern sampling gap and 1 cm reaches 164 km east despite a 100 km survey radius. **Next** Check seabed records along the eastern and southern 1 cm rim and verify how the Neiafu roof dusting was measured.

### [Ilopango Tierra Blanca Joven eruption (TBJ)](../eruptions/ilopango-tbj/README.md) · [Plate](../eruptions/ilopango-tbj/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.762 · Coverage 93.8% · 65 measured · Largest gap 19.3° from 201.9° · 5.1% of volume

**Proximal** The round 64 cm line grazes the west and south edges, while 128 cm excludes minima of 600 cm northwest and 550 cm north. **Intermediate** The 32–128 cm loops exclude thick western beds and clipped 8–16 cm arcs smooth over 5–59 cm readings under 4 km apart to the southeast. **Full** Stations obscure the 64–128 cm core, while the 8–32 cm ovals broaden southeast toward offshore cores but leave the 10 cm M11 bed outside 8 cm. **Next** Verify the fallout components at Troncal del Norte and site 169, then compare the 128 cm radius with the full set of proximal minima.

### [Kikai–Akahoya eruption](../eruptions/kikai-akahoya/README.md) · [Plate](../eruptions/kikai-akahoya/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 0.847 · Coverage 86.4% · 159 measured · Largest gap 63.4° from 127.4° · 4.5% of volume

**Proximal** Only a southwest sliver of 16 cm shows, while 32–128 cm leave the frame with Heikenojo’s 73 cm bed inside 128 cm. **Intermediate** The 128 cm line narrows beside the vent then bulges east beyond Takeshima, while the 2–64 cm arcs leave the frame across unsampled sea. **Full** The 32–128 cm core points east of thick Kyushu sections and 2–16 cm sweep offshore, with 2 cm reaching 101 km past the easternmost site. **Next** Seek Unit A marine sections east of Kyushu and check whether the assumed vent and Iwojima minima control the bend near the source.

### [Laacher See eruption](../eruptions/laacher-see/README.md) · [Plate](../eruptions/laacher-see/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 1.695 · Coverage 97.5% · 79 measured · Largest gap 56.1° from 311.9° · 1.2% of volume

**Proximal** The 8–128 cm arcs leave the frame to the north or east, and the 256 cm loop fits thick eastern beds but encloses 100 cm at Brohltal. **Intermediate** The clipped 1–32 cm lines match southwest maar ranges broadly, but the 64–256 cm loops turn northeast and leave 100 cm at Mönchhof outside 16 cm. **Full** The 32–256 cm lines crowd the vent and 1–16 cm spread northeast, where the 1 cm loop encloses three 0.5 cm ceilings. **Next** Check the Mönchhof section and compare the 1 cm boundary with the northeastern lake ceilings and off-frame beds at Rosenow and Horst.

### [Mount Mazama climactic eruption](../eruptions/mazama/README.md) · [Plate](../eruptions/mazama/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.960 · Coverage 87.9% · 47 measured · Largest gap 63.2° from 164.6° · 2.0% of volume

**Proximal** The frame clips 32–256 cm and the 512–1,024 cm loops lean northeast, leaving the west rim’s 1,500 cm minimum outside 1,024 cm. **Intermediate** The clipped 1–16 cm lines bend near Bolan Lake and the 32–1,024 cm loops crowd the vent, leaving 223 cm at Antelope Unit outside 128 cm. **Full** The 16–1,024 cm core blurs and the 1–8 cm northeast fan puts Cypress Hills’ 8 and 12 cm beds near 2 cm while enclosing thinner Yellowstone beds. **Next** Compare the two distal clusters as separate regions and check the west rim minimum at Young section 118.

### [Minoan eruption of Santorini (Thera)](../eruptions/minoan/README.md) · [Plate](../eruptions/minoan/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.530 · Coverage 93.6% · 89 measured · Largest gap 26.3° from 248.2° · 1.7% of volume

**Proximal** The 16–32 cm arcs leave the frame and the 64–128 cm loops reflect thicker eastern fallout, but the 250 cm minimum at Megalochori lies outside 128 cm. **Intermediate** The 32–128 cm loops crowd the caldera while 4–16 cm extend off frame, leaving the 122 cm bed at TR172-1 south of 8 cm. **Full** The 16–128 cm loops exclude the 196 cm V10-50 bed east-southeast of Santorini and 2–8 cm widen toward an unsampled 2 cm tip 668 km east. **Next** Compare TR172-1 and V10-50 with nearby core logs for evidence of separate fallout phases or local sediment concentration.

### [Mocho-Choshuenco, Enco eruption](../eruptions/mocho-enco/README.md) · [Plate](../eruptions/mocho-enco/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.255 · Coverage 91.9% · 41 measured · Largest gap 262.9° from 130.4° · 55.0% of volume

**Proximal** The 8–32 cm lines cross the east and south edges and 64 cm excludes two northeast sites reporting 80 cm and a 150 cm minimum. **Intermediate** The 32–64 cm loops point toward thick eastern sections, but the clipped 8–16 cm lines extend southeast beyond all 42 stations. **Full** All 8–64 cm ovals cross the unsampled west flank and 8 cm reaches 42 km south, 30 km past the southernmost station. **Next** Check for MC15C sections 20–45 km southeast and verify the adjacent northeast sections SD6-228 and SD6-230.

### [Mocho-Choshuenco, Huilo eruption](../eruptions/mocho-huilo/README.md) · [Plate](../eruptions/mocho-huilo/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 0.930 · Coverage 94.4% · 35 measured · Largest gap 128.9° from 132.7° · 16.2% of volume

**Proximal** The unlabeled 512 cm loop encloses both thick eastern flank sections, but the 256 cm line misses three 300–330 cm beds farther southeast. **Intermediate** The 64–128 cm loops follow eastern outcrops, while the 16–32 cm arcs exit east and pass near a measured 13 cm bed west of the vent. **Full** All six loops close smoothly, but the southeast tip of the 16 cm contour lies about 29 km from the nearest station. **Next** Check the southeast thinning beyond the 90 cm section. Keep the western 13 cm measurement distinct from the northern 40 cm ceiling.

### [Mocho-Choshuenco, Neltume eruption](../eruptions/mocho-neltume/README.md) · [Plate](../eruptions/mocho-neltume/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 1.416 · Coverage 94.2% · 57 measured · Largest gap 128.9° from 132.7° · 2.4% of volume

**Proximal** The 128–256 cm contours extend north through thick pumice, while the 8–64 cm arcs wrap south past only two southern measurements. **Intermediate** The 128–256 cm loops close northward, but the clipped 8–64 cm fan excludes the eastern 14 cm bed and 12–15 cm Cu1-5 interval. **Full** The 32–256 cm contours follow the northern survey. The 16 and 8 cm tips reach 88 and 112 km north of the vent, past the last sites at 64 km. **Next** Check the northern taper beyond the 63 cm outcrop and test the eastern edge against Cu1-5 and CLD163.

### [Mocho-Choshuenco, Pirehueico eruption](../eruptions/mocho-pirehueico/README.md) · [Plate](../eruptions/mocho-pirehueico/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 2.157 · Coverage 67.3% · 26 measured · Largest gap 279.2° from 132.7° · 11.4% of volume

**Proximal** The 128 cm loop reaches the eastern pumice sections, but all western turns are extrapolated and the 16–64 cm arcs exit east. **Intermediate** The 64 cm loop closes in a gap 35 km east, while the clipped 16–32 cm band contains 6–9 cm readings on its northern side. **Full** The 64 cm line misses 75–80 cm beds 50–56 km east, the 16 cm tip reaches 97 km east, and thin LT-1A0 lies off-panel to the north. **Next** Recheck the eastern beds at 130207-12 and Cu15-1 against the northern sections before interpreting the smooth eastward taper.

### [Mount St. Helens eruption](../eruptions/mount-st-helens-1980/README.md) · [Plate](../eruptions/mount-st-helens-1980/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 2.500 · Coverage 72.7% · 180 measured · Largest gap 181.9° from 133.1° · 2.6% of volume

**Proximal** The 4 cm loop barely extends 3 km east and encloses one illustrated interval, leaving the 20 cm CAREY1 bed and 14–18 cm transect outside. **Intermediate** The 1–2 cm arcs exit northeast, but the tiny 4 cm loop misses both eastern transects with 4.3–7.7 cm beds 34–50 km east. **Full** The 1 cm line ends 158 km east before the off-panel Ritzville maximum, and all 30 measurements of at least 4 cm lie outside the tiny 4 cm loop. **Next** Test the eastern transects and the off-panel 7 cm JD11 bed separately, keeping partial sections distinct from measurements.

### [Novarupta (Katmai)](../eruptions/novarupta-1912/README.md) · [Plate](../eruptions/novarupta-1912/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.504 · Coverage 95.0% · 60 measured · Largest gap 67.5° from 180.0° · 1.7% of volume

**Proximal** The unlabeled 1,024 cm core contains two minima, the 64 cm line encloses a 19 cm northeastern bed and the 4–128 cm arcs run off the panel. **Intermediate** The 128–1,024 cm lines crowd the vent, while the 2–64 cm fan leaves the 74 cm Kukak Bay bed east of even the 32 cm contour. **Full** The 16 cm loop misses thick Kodiak sections and the 2–4 cm arcs bulge southeast, with part of the 2 cm line about 210 km from any station. **Next** Check the Kodiak and offshore sections separately along the southeast axis, distinguishing the three eastern 2 cm Gulf beds from the unsampled southern arc.

### [Mount Pinatubo climactic eruption](../eruptions/pinatubo-1991-layer-c/README.md) · [Plate](../eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 0.665 · Coverage 96.7% · 147 measured · Largest gap 31.3° from 312.0° · 2.2% of volume

**Proximal** The cropped 4 and 8 cm arcs curve around the northeast flank, but the 8 cm line leaves several eastern 15–18 cm beds outside. **Intermediate** The 8 cm loop closes offshore southwest near an 8.5–9 cm core, while the 1–4 cm arcs continue beyond the western and southern edges. **Full** The westward 1–8 cm fan misses a 3.1–3.4 cm interval just outside the 1 cm line 438 km west and a 1.3–1.6 cm bed off-panel 533 km west. **Next** Check how much of the western SO-140-04 and SO-132-07 beds belongs to Layer C and compare the eastern 8 cm boundary with complete sections.

### [El Reventador (Ecuador)](../eruptions/reventador-2002/README.md) · [Plate](../eruptions/reventador-2002/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 0.885 · Coverage 89.2% · 65 measured · Largest gap 209.5° from 284.1° · 12.2% of volume

**Proximal** The sole 1 cm arc turns east of the vent and exits west and south, with only the 0.4 cm S2 reading to constrain its southeast side. **Intermediate** Both 1 cm branches leave the western edge across an unsampled sector, and the two visible stations constrain only the southern and eastern sides. **Full** The 1 cm outline closes 66 km west and excludes 11 of 28 measurements of at least 1 cm, including western groups S31–34 and S39–43. **Next** Check S2 timing and compaction against the western groups and seek an independent section in the first 40 km west of the crater.

### [Sakurajima An-ei eruption](../eruptions/sakurajima-anei/README.md) · [Plate](../eruptions/sakurajima-anei/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.725 · Coverage 86.4% · 84 measured · Largest gap 107.2° from 202.5° · 1.5% of volume

**Proximal** Only a corner of the 32 cm line and parts of the 64 cm loop show around the round 128 cm core, which misses the northeastern 1,000 cm P2-L09 bed. **Intermediate** The 32–128 cm loops close near the island, but the 240 cm Ushine report lies between the 16 and 32 cm lines where thinner contours continue east. **Full** The 4–8 cm loops stretch east beyond the compact 16–128 cm core, with sparse western support and five distant Japanese records outside the frame. **Next** Verify northeast outcrop locations and the Ushine account against local relief and the much thinner neighboring sections.

### [Sakurajima Bunmei eruption](../eruptions/sakurajima-bunmei/README.md) · [Plate](../eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.466 · Coverage 90.6% · 104 measured · Largest gap 182.1° from 117.9° · 12.2% of volume

**Proximal** The 128 cm loop follows thick northern beds but misses two 310 cm readings, while 8–64 cm arcs cross the poorly sampled southern flank. **Intermediate** The 4–16 cm arcs exit east, but the 32 cm loop reaches the 8 cm Kg1 bay core while missing nearby 40–60 cm mainland beds. **Full** The 4–128 cm loops stretch east-northeast, yet the 32 cm line excludes 19 of 43 measurements at or above that level, all 16–27 km east. **Next** Compare the eastern mainland cluster with Kg1 and check northern sections for density-current interbeds before interpreting the inner loops.

### [Sakurajima Satsuma eruption](../eruptions/sakurajima-satsuma/README.md) · [Plate](../eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 0.909 · Coverage 100.0% · 50 measured · Largest gap 41.4° from 326.6° · 6.6% of volume

**Proximal** Only the northern corners show 16 cm and the 32 cm arc clips the south edge after passing eastern beds of 14–50 cm. **Intermediate** The 32 cm loop closes in the bay while the 8 and 16 cm arcs leave the frame southward across a sampling gap. **Full** Tanegashima supports the southern 8 cm reach, though the map gives 9 cm at a 15 cm minimum and the western 8–32 cm arcs have few checks. **Next** Withhold Tanegashima as a group and compare the southern 8 and 16 cm limits.

### [Shikotsu caldera-forming eruption](../eruptions/shikotsu-1/README.md) · [Plate](../eruptions/shikotsu-1/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.269 · Coverage 95.8% · 238 measured · Largest gap 72.2° from 209.2° · 0.4% of volume

**Proximal** The clipped 32–256 cm arcs open toward metre-scale beds east of the lake, with little control to the west. **Intermediate** The 8–32 cm arcs leave the frame to the southeast and dense eastern stations obscure parts of the closed 64–256 cm loops. **Full** The 32–256 cm lines crowd Hokkaido while cores southeast of Japan record 28 cm outside 16 cm at PC2 and 15 cm outside 8 cm at PC3. **Next** Compare the 8–32 cm outlines with the existing four-core omission and check the 28 and 7 cm Pacific beds separately.

### [Tajogaite eruption, La Palma](../eruptions/tajogaite-2021/README.md) · [Plate](../eruptions/tajogaite-2021/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.083 · Coverage 99.2% · 262 measured · Largest gap 13.3° from 273.3° · 2.9% of volume

**Proximal** Only corners show 16 cm and the small 32 cm loop misses LP27 northeast of the vent, with 190 cm measured versus 28 cm mapped. **Intermediate** The clipped 2–4 cm arcs and inner 8–32 cm loops follow both dispersal axes, but two 80 cm beds southwest lie outside 32 cm. **Full** Symbols obscure the inner 8–32 cm loops while 1–4 cm extend offshore southwest and four southern 0.1 cm sites fall inside 1 cm. **Next** Compare the northeast and southwest high beds by survey and check the southern 0.1 cm sites against the outer contour.

### [Mount Tambora eruption](../eruptions/tambora/README.md) · [Plate](../eruptions/tambora/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.352 · Coverage 95.8% · 26 measured · Largest gap 59.1° from 286.5° · 22.0% of volume

**Proximal** The 64 cm loop misses Sanggar’s reported 90 cm and the clipped 32 cm arc encloses Bima’s 10 cm east of the vent. **Intermediate** The 16–64 cm loops widen westward toward Lombok while the clipped 2–8 cm arcs have few southern checks. **Full** The 16–64 cm loops favour the sampled west, while 1–8 cm extend across a broad gap south and east of Sumbawa. **Next** Compare east and south contour distances across the existing alternatives for mixed marine ash and disputed coordinates.

### [Taupō eruption](../eruptions/taupo-232/README.md) · [Plate](../eruptions/taupo-232/results/wrapped-angular-covariance/deposit.png)
**Caution** · Geographic score 1.233 · Coverage 89.7% · 137 measured · Largest gap 142.3° from 197.6° · 13.4% of volume

**Proximal** The 2–8 cm loops cross the unsampled lake west of the vent and the 1 cm arc exits north and south of the shore stations. **Intermediate** The 2–8 cm loops narrow beside the lake and the northern 1 cm arc leaves the frame west of two 1.5 cm Palmer Mill Road beds. **Full** The 1 cm tip bends northwest beyond sampled ground while all three 1.5–2.5 cm Palmer Mill Road beds lie outside 2 cm to its east. **Next** Check the northern 1–2 cm turn against the Palmer Mill Road group and plausible vent positions for Rn-C.

### [Tōya caldera-forming eruption](../eruptions/toya/README.md) · [Plate](../eruptions/toya/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.403 · Coverage 93.9% · 45 measured · Largest gap 46.0° from 98.2° · 17.1% of volume

**Proximal** The 8 and 16 cm arcs clip the frame, with the eastern 1 cm Tomakomai bed and two nearby 30 cm sections all inside 16 cm. **Intermediate** The clipped 2–8 cm arcs surround a closed 16 cm loop, but the western Matsumae Plateau core records 1–2 cm where the map gives nearly 7 cm. **Full** Southern sections support the 2–16 cm elongation, yet both 8–10 cm Onikobe beds fall beyond 4 cm and eastern Hiroo’s 30 cm falls outside 8 cm. **Next** Compare separate coastal and marine checks at Tomakomai and Matsumae and test the southern edge against the Onikobe pair.

### [Veiðivötn, 1477 CE](../eruptions/veidivotn-1477/README.md) · [Plate](../eruptions/veidivotn-1477/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.852 · Coverage 84.4% · 21 measured · Largest gap 138.8° from 164.9° · 4.2% of volume

**Proximal** The 32–256 cm loops surround the fissure midpoint while the clipped 1–16 cm arcs place southern section 7’s 1–3 cm bed inside 8 cm. **Intermediate** The 8–256 cm loops close inside clipped 1–4 cm arcs, with nearly 4 cm mapped at Askja’s 0.7 cm ceiling beside an 8–12 cm bed. **Full** The 1–2 cm loops extend offshore northeast, Kvísker’s eastern 10 cm bed lies between 4 and 8 cm and 16–256 cm crowd the vent. **Next** Compare the 1–8 cm reach with the existing discontinuous-bed omission and test how the fissure geometry affects the inner loops.

### [Somma–Vesuvius, 1631 eruption](../eruptions/vesuvius-1631/README.md) · [Plate](../eruptions/vesuvius-1631/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.055 · Coverage 100.0% · 22 measured · Largest gap 213.9° from 125.6° · 64.0% of volume

**Proximal** The 16 cm line misses all 14 minima and two of three measurements at least that thick. The 4–8 cm arcs run off frame. **Intermediate** The 8 cm lobe bends southeast beyond T97 while the 4 cm line crosses the southern edge. Only T56 anchors the 16 cm footprint. **Full** The 4 cm contour encloses 72 of 73 sites yet extends farther south than east. Both 4 and 8 cm reach their maxima in a 214° gap. **Next** Compare the Somma rim and eastern transects with phase-specific accounts and seek surveyed controls to the south and west.

### [Somma–Vesuvius, Pollena eruption](../eruptions/vesuvius-pollena-472/README.md) · [Plate](../eruptions/vesuvius-pollena-472/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 0.616 · Coverage 100.0% · 37 measured · Largest gap 222.6° from 105.6° · 13.3% of volume

**Proximal** The clipped 4–32 cm arcs skirt the 64–128 cm loops, with 15 cm mapped north of the vent at Sond_Palma7 against a 115 cm minimum. **Intermediate** The clipped 4–16 cm arcs and closed 32–128 cm loops point northeast, but the Stir cluster of 50–115 cm minima lies outside 32 cm. **Full** Only Ariano’s 12 cm bed supports the 4–8 cm northeast extension beyond 25 km, with 16 cm between clusters and 32–128 cm crowded near the vent. **Next** Compare the Ariano omission, which shortens the sampled 4 cm reach by 35 km, and verify the Palma and Stir minima by group.

### [Youngest Toba Tuff eruption (YTT)](../eruptions/ytt/README.md) · [Plate](../eruptions/ytt/results/wrapped-angular-covariance/deposit.png)
**Defer** · Geographic score 1.755 · Coverage 90.4% · 71 measured · Largest gap 68.0° from 81.9° · 14.4% of volume

**Proximal** The 256 cm loop surrounds Lake Toba and 128 cm clips the southern corners, with only Haranggaol’s 250 cm minimum in view. **Intermediate** Inside clipped 8–16 cm arcs the 32–256 cm loops look smooth, yet BAR94-25 northwest of Toba records 8–9 cm against 44 cm mapped. **Full** The 1–16 cm ovals extend northwest, but 10–12 cm at Tejpur and Morgaon fall outside 2 cm while 32–256 cm crowd Sumatra. **Next** Compare the Indian beds and western ocean cores by region and test whether the northern 1 cm limit shifts with those groups.
