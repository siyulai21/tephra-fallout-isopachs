# Ōruanui Ash southwest of Taupō

[Six field logs](tongariro.csv) add three minima and three measurements. They extend the land coverage into the Tongariro and Ohakune areas. The closest earlier control is over 21 km from every new section. All six retain **unknown** phase attribution. The authors identify Ōruanui Ash, with no demonstrated match to individual F1–F10 units.

## Which ash belongs to the fall?

[W. W. Topping (1974), *Some Aspects of Quaternary History of Tongariro Volcanic Centre*](https://doi.org/10.26686/wgtn.19252133) preserves the field descriptions in Appendices 1A–1B and journal reprints. [Topping & Kohn (1973)](https://doi.org/10.1080/00288306.1973.10431367), p. 390 (PDF leaf 57), distinguish basal shower-bedded Ōruanui Ash and its accretionary aggregates, called chalazoidites, from the massive Ōruanui Breccia flow deposit. Their regional correlations use mineral assemblages and titanomagnetite analyses 41–42 against 39–40. Individual sections lack independent dates or pulse fingerprints. Use the [modern age and ten-unit framework](README.md#which-deposits-count) for this eruption.

[Wilson (2001)](https://doi.org/10.1016/S0377-0273%2801%2900239-6), pp. 138–140, describes mixed fall and current deposition in F3 within roughly 30–40 km, particularly to the east. At Poutu and Te Ponanga Saddle the retained widths depend on the authors’ airfall assignment and shower bedding. Aggregates alone cannot identify the transport mechanism. If a current added material to these beds, even the minima could overstate fallout. Treat their upper portions as uncertain and check sensitivity. None of the three partial sections establishes preservation of the later ash.

| Log and source pages | Grid and height | Distance from vent | Closest earlier section | Retained width |
|---|---|---:|---|---:|
| TK73-PO · 17, pp. 259, 262–263 | N112/239901 · 594 m | 36.70 km | W01-1996 · 28.86 km | ≥57 cm |
| TK73-TS · 87(a), pp. 272–274 | N112/224983 · 744 m | 30.55 km | W01-1996 · 21.79 km | ≥30 cm |
| T73-164 · 164, pp. 292, 294 | N112/064823 · 1,204 m | 50.81 km | W01-1996 · 32.37 km | ≥11 cm |
| T73-455 · 455, p. 311 | N121/907518 · 615 m | 81.95 km | W01-2687 · 29.78 km | 13 cm |
| T73-456 · 456, pp. 311–312 | N121/912511 · 603 m | 82.25 km | W01-2687 · 29.04 km | 13 cm |
| T73-505 · 505, p. 312 | N121/885469 · 570 m | 86.81 km | W01-2687 · 29.27 km | 18 cm |

**Poutu.** Section 17 is a road cut 5.7 km west of Rangipo. Read the log from the sharp contact with alluvium upward. Four shower-bedded intervals of 120, 40, 100 and 310 mm give 570 mm. The upper 310 mm contains chalazoidites. Topping & Kohn pp. 393–394 give the same total but the itemized description misses the 100 mm. The original log on p. 262 (leaf 333) and [Topping (1973)](https://doi.org/10.1080/00288306.1973.10431368), pp. 421–422, resolve the arithmetic. Count once. Exclude the overlying 390 mm of massive breccia and the 820 mm of current-bedded Hinuera gravelly sands above erosion. Removing the entire aggregate-rich top leaves a basal minimum of 26 cm.

**Te Ponanga Saddle.** The east-side cutting near the summit, north of Lake Rotopounamu, has 300 mm of shower-bedded fine and coarse ash with chalazoidites (p. 274, leaf 345 and Topping & Kohn p. 394). The underlying ≥1.5 m of boulders, cobbles and pebbles in silt is outside the ash. The overlying 600 mm of pebbly sands and silt could have removed late fall. Keep a minimum. The separate elevational observations at N102/238004 and N102/244009 on p. 390 give no bed widths.

**Pukeonake.** At the crater exposure, 110 mm of basal shower-bedded fine to coarse rhyolitic ash rests on scoriaceous olivine andesite blocks (p. 294, leaf 365). The overlying entry labelled 4.05 could contain breccia, ash or both. The footnote places airfall chalazoidites above the basal beds toward the eastern end without quantifying them. Exclude that ambiguous interval and the 2.48 m of laminated and reworked deposits above it. A local width for the gross host cannot cap the entire airborne sequence. The field log’s 1,204 m elevation slightly exceeds the 1,200 m regional generalization on p. 390. Keep the specific observation.

**Ohakune and Rangatau Lakes.** Read the millimetre column on pp. 311–312 (leaves 382–383). The railway exposure on the west rim of the largest explosion crater has 130 mm of fine rhyolitic ash coarsening at the base between 180 mm and 1.20 m of brown ash. The southern quarry, 0.79 km away, has its own 130 mm bed with a medium-ash base and chalazoidites. The open lower limit on ≥100 mm of brown ash applies to the underlying unit. The 580 mm above the target contains scattered coarser ash and lapilli. These are two closely spaced observations with correlated preservation. At the northern Rangatau maar, 180 mm of fine and medium rhyolitic ash lies between andesitic ejecta and 1.74 m of brown ash. At all three, infer a locally complete retained bed from distinct bounding units and no described truncation or reworking of the target. The description cannot rule out ancient erosion, compaction or a missing fine tail.

## Reproducing the positions and screening other logs

For NZMS 1 EEE NNN, add 100 × EEE and 100 × NNN yards to (300000, 300000) on sheet N112 and (200000, 300000) on N121. Apply the inverse EPSG 27291 North Island Grid projection and NZGD49 to WGS84 (2) as in [initial_ash](../../../benchmarks/phase_sources.py). Check the sectors against the road, crater-rim and railway descriptions. Distances are WGS84 geodesics against the model vent and the prior 68 sections. Grid references have ~91 m increments. Coordinates carry extra digits for reproducibility.

* Topping & Kohn p. 390 report 2.7 m of exposed breccia on Rotoaira Road (N112/176979), a lens between possible flow units at N112/125924, alluvial matrix and gravel at N122/175575 and reworked ash in the Waipakihi Valley at N112/431846 and N112/377795 (2.4 m). Each lacks an isolated primary bed. The Okupata section (Topping p. 422) and Ōtamangakau Canal logs (thesis pp. 281–282) likewise leave breccia or underlying beds. At section 62 the 110 mm belongs to a unit **below** the ash.
* The younger Taupo Pumice at Poutu, Te Ponanga and Pukeonake is discussed [separately](../taupo-232/TONGARIRO.md). Neither eruption gains a numerical absence from gaps or uncertain mixed hosts.
* The 30 December 2026 search included Ōruanui/Oruanui Ash, Tongariro, Aokautere, Kawakawa, Ohakea Loess and Chatham Rise across New Zealand repositories, OpenAlex, Crossref and DataCite. Publisher access failed for the Campbell and Palmer papers listed in the [land leads](README.md). The [Chatham](chatham.md) and [Leg 181](README.md#mairangi-north-and-leg-181-28-december-2026) contact problems remain. No new quantitative station follows from a core sample interval alone.

The [receipt](paoanui-provenance.json) records the earlier table digests under **before_tongariro** and the [thesis PDF](https://ndownloader.figshare.com/files/34208948) SHA-256 under **source_sha256**. Run `python -m benchmarks.minimum_fit_inputs --phase-sums taupo-oruanui` to verify the [phase register](../../inputs/taupo-oruanui-phases.csv) against all 72 reported constraints and the two excluded partial ceilings.

## Sensitivity to the Poutu contact

The [revised fit](../../../eruptions/taupo-oruanui/README.md) raises Single from 264.45 to 309.22 km³. The extrapolated tail accounts for 37.22 km³ of that increase, growing from 126.06 to 163.28 km³. Joint falls from 224.62 to 215.22 km³. The maps still resolve the southern sites poorly. Single predicts about 28 cm at each 13 cm Ohakune bed and 26.56 cm at the 18 cm Rangatau bed.

Vary one assumption at a time in the section register, retaining the same model settings. Values are bulk km³. These checks test possible errors in reading the exposures. They give no confidence limits.

| Alternative | Single | Joint |
|---|---:|---:|
| Use just the basal ≥26 cm at Poutu | 267.98 | 214.76 |
| Omit Te Ponanga Saddle | 307.13 | 215.15 |
| Omit west rim 455 | 303.32 | 218.58 |
| Omit south rim 456 | 303.26 | 218.58 |
| Treat 455, 456 and 505 as partial sections | 256.41 | 225.96 |

The outer holdout also changes from 16 to 18 measured sections. To isolate the data change, assign both editions to the revised geographic folds by section ID and compare mean absolute log error on common measurements. On 37 block targets Single moves from 1.762 to 1.798 and Joint from 1.372 to 1.387. On 18 outer targets Single moves from 3.556 to 3.687 and Joint from 1.943 to 1.548. The apparent improvement in published block scores disappears on the common targets. Check the origin of the upper 310 mm at Poutu before giving weight to the larger distal volume.
