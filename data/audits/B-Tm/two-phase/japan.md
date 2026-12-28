# B-Tm in dunes and peat from Shariki to Biruwa

[Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0b8a42a9f7e4e5f6d40649a024b9cda5441c97cb/data/inputs/b-tm-transect-reported.csv) · [Fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0b8a42a9f7e4e5f6d40649a024b9cda5441c97cb/data/inputs/b-tm-transect-fitting.csv) · [Phase register](../../../inputs/b-tm-phases.csv) · [Site readings](japan.csv) · [Checksums](transect-provenance.json) · [Earlier audit](README.md) · [Current results](../../../../eruptions/b-tm/README.md)

Four additional exposures span **442 km** from western Tsugaru to eastern Hokkaido. One existing port measurement becomes a range. The resulting 158 sites include 76 measurements, 34 ranges, 34 minima and 14 ceilings. The 166 phase rows keep the same 15 direct P1 and 28 direct P2 readings. None of the five logs identifies an eruptive pulse. Each brackets the preserved local layer at the point of observation. Use one complete section with undifferentiated distal ash and unknown pulse attribution in each case. Patchiness away from the exposure and possible postdepositional modification limit interpretation of the original fall.

## Field evidence

The [Japan Association for Quaternary Research inventory (1996)](https://quaternary.jp/books/Inventory_of_Quaternary_Outcrops_-Tephras_in_Japan-_JAQUA.pdf) is the source for the descriptions and site maps. The first page number below is printed, the second counts PDF leaves. Checksum SHA-256 `aad9add225d4d81ed6e29f0067030e3d4050849e45600714bfd6a2c20cac7440`. I searched the [Japanese transcription](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html) for B-Tm and 白頭山 and checked the original scans. The measurements below are log readings. The association publishes the illustrations separately at the link above.

| Site and log | Preserved bed | Selection and limitations |
|---|---|---|
| BT-TH01 · 遠藤邦彦 TH-1 pp. 138 / 159, July 1985 | 2–3 cm | The school cut at 車力 has lenticular bubble-wall glass ash at the base of the younger dune sand. Thin soil locally separates it from subsequent dune migration. Use the observed lens range. Wind redistribution or truncation could bias it. The nearest earlier point, old-040, is 14.2 km away. |
| BT-HK33 · 遠藤邦彦・鈴木正章・藤井亨 HK-33 pp. 135 / 156, July 1995 | 4 cm | At the Tazawa sand pit in Esashi a nearly continuous fine ash lies in the upper part of the black sandy Ho soil. Exclude younger Ko-d and Os-a patches. The authors discuss conflicting regional ages. The inventory explicitly correlates this bed to B-Tm. The older Machida NJ1 at Otobe (old-029) has the same thickness 7.3 km away. Its 20 km position tolerance allows overlap, but the named locality and field date differ. Test removal below. |
| old-052 · 町田洋 WS-1-2 pp. 4 / 25, 1979–80 | 2–3 cm | A somewhat discontinuous white bed in peat between Ta-b and Ta-c on the east inner quay at Tomakomai. This detailed reading contains the 2 cm compiled by Yang (2021) S1 row 23, Costa (2024) P20 and the earlier [station index](sites.csv). Keep the established position of section t from Machida (1983) Figs. 1, 3 and McLean (2016) §2.1. The guide fix is within 0.09 km. One section only. |
| BT-HK24 · 鈴木正章・上屋真一 HK-24 pp. 125 / 146, August 1992 | 0.2–1.3 cm | The Yukamboshi E9 excavation on the left bank in Eniwa places YuK-3 between YuK-2 and Ta-c1. Use the authors’ B-Tm correlation subject to the anomalously old 1,210 ± 50 BP date immediately above. Use the composite log once. The older point old-065 is 2.33 km away with no demonstrated link to this excavation. |
| BT-HK10 · 町田洋 HK-10 pp. 109 / 130, June 1994 | 0.1–1 cm | At Biruwa the alkaline ash in peat lies a few centimetres below Ma-b. **数mm** describes bed thickness. Use the enclosing 1–10 mm decade as a conditional range, without choosing a central reading. [Nakamura (2007)](https://doi.org/10.14866/ajg.2007s.0.171.0) also places B-Tm under Ma-b. Keep the JMA-V01 hole 9.37 km away distinct. |

### Reading YuK-3

The text gives a layer identity and no numerical thickness. Render PDF leaf 146 with Poppler using `-scale-to 5020 -x 340 -y 2630 -W 1060 -H 1100 -singlefile`. Pixel positions start at the upper left of that crop. Inspect the **総合柱状図** at x 365–439. The 0 and 20 cm ticks at x 218–254 occupy rows 820–824 and 990–993. YuK-2 is the upper dark band at 461–472. The two principal lines of **YuK-3** occupy 482–485 and 488–491. Centre separation about 6 pixels implies about 0.7 cm. Allowing the intervening gap up to the entire ink envelope (2–10 pixels) and 166–174 pixels per 20 cm gives 0.23–1.21 cm, rounded outwards to tenths. As a check the peat between YuK-4 and YuK-5 spans roughly 11–16 pixels at rows 574–587, compatible at drawing precision with the reported approximately 2 cm. Line thickness matters at this scale. Neither the drawn centre separation nor the date supplies an exact thickness.

### Recovering site positions

Use the original header DMS and station inset together. The 1996 sheet coordinates are consistent with the Tokyo datum, inferred from the topography. Transform EPSG:4301 to 4326 in longitude, latitude order. The rounded output in the [ledger](japan.csv) is for reproducibility. Allow roughly 0.2 km at each new section. The scan itself contains two implausible headers. Restore only missing tens of minutes where the resulting station agrees with both the named place and the mapped feature.

| Log | N and E used before conversion | GSI zoom 15 upper-left global pixels | Registration check |
|---|---|---|---|
| TH-1 | 40°56′51″, 140°21′19″ | 7464422, 3146331 | Printed 40°6′51″, 140°1′19″. The 車力 inset shows the draw southwest of the school and southeast of spot 55.2. The modern school is near pixel (355,280) and spot 54 near (292,304). |
| HK-33 | 41°54′06″, 140°08′30″ | 7459444, 3116681 | Printed 41°4′6″ gives a location about 92 km too far south. The 江差 inset places the pit near the coastal road bend southwest of spot 71, north of the river. Spot and bridge check near (475,211) and (340,485). |
| WS-1-2 | 42°39′08″, 141°42′03″ | 7495770, 3093044 | Quay edge at 141.69708 E, 42.65471 N. Retain the earlier fix. |
| HK-24 | 42°52′26″, 141°37′12″ | 7493887, 3086009 | Left bank at the crossing. The unconverted fix falls in adjacent fields. |
| HK-10 | 43°32′08″, 144°25′09″ | 7559105, 3064855 | Roadside peat near the ditch crossing. |

For the independent check, tile the [GSI standard map](https://maps.gsi.go.jp/) from `https://cyberjapandata.gsi.go.jp/xyz/std/15/{x}/{y}.png` at 256 pixels per tile and crop 630 × 630 pixels at the tabulated origins. The converted fixes fall at (315,315). Treating the old numbers as WGS84 moves the first two sites roughly 80 pixels both east and south. GSI address search for 青森県つがる市車力町 and 北海道檜山郡江差町字田沢町 gives 140.343811 E, 40.953880 N and 140.142929 E, 41.902592 N. Only the restored minute combinations fall within a kilometre of the named places. The place centres serve as checks only.

## Leads retained without a new thickness

* At HK-15, p. 115, a layer at most 1 cm thick below Ta-a near Takanegahara may be B-Tm. A similar second bed sometimes occurs. [Sasaki and colleagues (2012)](https://doi.org/10.14866/ajg.2012s.0_100251) identify Ko-c2 and sometimes B-Tm in the nearby Hakuun area. The candidate layer lacks a unique tie. Keep it outside the numerical survey.
* WS-1-3 confirms the Tashirotai sequence over To-a. Retain the existing 4 cm reading and avoid counting the same mire again. WS-1-1 includes proximal current deposits. WS-7-1 reports patches at Bibi. Neither provides a new separable numerical fall for this transect.
* WS-13-2, HK-5, HK-22, HK-29 and HK-30 give marker context without usable additional bounds. WS-13-4 concerns B-Oga. HK-31 describes an expected regional sequence, TH-3 a keyword match. The [regional 2–3 cm report](https://doi.org/10.14866/ajg.2006s.0.120.0) needs a section tie before transfer. This accounts for all 17 inventory entries flagged in the search.

## Dependence on the four sections

The [primary SPS fit](../../../../eruptions/b-tm/results/steered-phase-shapes/README.md) gives **33.94 km³**, up from 30.88. Geographic log loss changes from 1.365 to 1.364. Outer-band loss falls from 1.149 to 1.129 on 21 rather than 23 measured holdouts.

Exploratory refits using the same 385 radii and 1,440 angles for each comparison give 33.935 km³ with all sites and 30.882 with the former inputs. Keep the new port range and omit Shariki, Tazawa, Eniwa or Biruwa individually to obtain 28.486, 28.499, 28.372 or 28.575 km³. Dropping both dune exposures gives 30.872. Dropping both the graphical and qualitative ranges gives 34.093. Restoring 2 cm at the port alone gives 33.948. The response is non-additive. The volume increase depends on the group and is sensitive to station selection even at a fixed 0.5 cm anchor. Revisit the date at Eniwa and seek the original field books for the two dune sites.
