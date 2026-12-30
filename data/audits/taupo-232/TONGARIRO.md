# Six Unit Y profiles around Lake Taupō

The [bed register](tongariro.csv) adds **13 readings at six partial sections**. Five widths describe the local bed as logged and eight are minima. The [section survey](../../inputs/taupo-232-expanded-reported.csv) uses one minimum per section. None of these sources follows the entire airborne sequence from Y1 through the late ash cloud.

## From the field descriptions to the register

[Topping & Kohn (1973)](https://doi.org/10.1080/00288306.1973.10431367), p. 381, distinguishes two Unit Y ashes at Kepa Road. Read the journal page in [Topping’s thesis](https://doi.org/10.26686/wgtn.19252133), PDF leaf 48. [Kohn’s thesis](https://doi.org/10.26686/wgtn.16945579), p. 244, repeats this observation. The same reference on the Whakaipo paragraph identifies an older 90 mm bed at the same site. Count neither the repetition nor that older tephra.

[Tadiwos Chernet (1987), *Lithic Inclusions in the Taupo Pumice Formation*](https://doi.org/10.26686/wgtn.16999459), Table 4.1, p. 39, correlates Healy’s Putty Ash member 5 with the Hatepe phreatoplinian ash (Y3), and Rotongaio member 4 with Y4. Use these two entire packages, HaA–D and RnA–G3. Their internal subunits remain unresolved. The separate sorted Hatepe lapilli below Y3 in Chernet’s columns match the Hatepe Plinian Pumice (Y2) on pp. 43–45 and Fig. 4.2. Healy’s broader group 6–8 also spans the initial ash. Use only the named pumice bed, with no inferred Y1 width. These phase assignments concern the stratigraphy. Wet deposition and erosion can modify the thickness.

Read the photographs and type directly. Chernet Appendix 1.1, pp. 139–142 (PDF leaves 151–154), contains five logs, two at station 1. The heading on p. 142 starts **4a** below the last line of **16a**. Join by station to Appendix 1.2, pp. 143–144 (leaves 155–156). Use metre values ×100 and millimetre values ÷10. An open base or a cut top gives a minimum even when the author prints a single number. An approximate thickness with two limits keeps the reported nominal value.

| Section and field source | Y2 cm | Y3 cm | Y4 cm | Total cm | Contacts and material omitted |
|---|---:|---:|---:|---:|---|
| TK73-KR · Kepa Road, p. 381 | | 2 | ~2 | ≥4 | Cream Putty Ash directly under steel-grey Rotongaio. Both named beds have widths with no reported truncation. Other falls lack widths. |
| C87-01 · Waitahanui Road Deviation, §1.1.1 | | | ≥300 | ≥300 | At 300 m from the old junction the lowest exposed bed is 3 m of dark Rotongaio Ash. Its top is sharp and undulating. Exclude the overlying 10 m of ignimbrite including possible Taupō lapilli bands of unknown width, 0.5 m of ground layer and 8 m of ignimbrite. |
| C87-02 · Te Hue Hue Road, §1.1.3 | ≥70 | ≥50 | 60 | ≥180 | Base of sorted lapilli unlogged. Gullies cut the Hatepe Ash. Bedded Rotongaio mantles that relief up to a sharp undulating boundary with ignimbrite, with no erosion specified there. |
| C87-04a · §1.1.5 | 70 | ≥10 | ≥20 | ≥100 | Sorted lapilli over older tephra and below patchy Hatepe Ash. An erosive 0.3 m ground layer overlies the finely bedded Rotongaio. |
| C87-16 · Fig. 4.2, p. 44 | ~200 | | | ≥200 | Use the caption’s approximate 2 m for the pumice between Y1 and Y3. Y1 merges into the buried soil. The photo lacks independent calibration for the remaining units. |
| C87-16a · §1.1.4 | ≥70 | ≥10 | ≥70 | ≥150 | Lapilli base unlogged. Erosional contacts above both ashes. Exclude 0.5 m of ground layer and 3 m of ignimbrite. |

C87-01 has rare rounded ash aggregates and weak, fine, wavy parallel bedding. Its identification as fallout rests on Chernet’s Rotongaio assignment and the separate ignimbrite contact. At 4.64 km from the model origin, a wet surge contribution or local accumulation could invalidate the minimum. Omission of this entire section tests that assumption. The second station 1 cut, 500 m from the junction (§1.1.2), has only ground layer and ignimbrite widths. Neither cut resolves the possible Y5 bands.

## Positions and possible overlaps

Use NZMS 1 six-figure references EEE NNN in North Island Grid yards. For these sheets use 300000 + 100 × EEE and 400000 + 100 × NNN. Apply the inverse EPSG 27291 projection and NZGD49 to WGS84 (2), as in [initial_ash](../../../benchmarks/phase_sources.py). The nominal grid increment is about 91 m. Extra decimal places allow replay. Kepa lies east of Tūrangi as described. Chernet’s Fig. 4.1 (p. 42) checks the lake sectors. No thickness comes from the maps.

Nearest geodesic distances in km use all 198 [Smith sites](localities.csv), 63 [Wilson & Walker marks](wilson-1985.csv) and 31 [Tapscott Appendix J positions](tapscott.csv), the latter converted from UTM 60S. A nearby mark may be unquantified.

| Section | NZMS 1 | From vent | Smith | Wilson & Walker | Tapscott |
|---|---|---:|---|---|---|
| TK73-KR | N102/382012 | 24.74 | 175 · 6.07 | 48 · 9.32 | J3 · 8.67 |
| C87-01 | N94/553230 | 4.64 | 007 · 0.75 | 16 · 0.51 | J27 (A) · 0.71 |
| C87-02 | N94/495160 | 8.47 | 004 · 0.34 | 30 · 0.44 | J1 · 0.71 |
| C87-04a | N94/535425 | 16.04 | 049 · 0.96 | 02 · 7.57 | J18 · 5.02 |
| C87-16 | N103/549156 | 9.56 | 001 · 0.29 | 29 · 0.14 | J1 · 5.52 |
| C87-16a | N103/551154 | 9.80 | 001 · 0.35 | 29 · 0.38 | J1 · 5.70 |

**Station 16 has a conflicting grid.** The Fig. 4.2 caption names 16 and gives N103/551154, the register fix for 16a. Use p. 144 for both fixes. Chernet sampled all members at 16 and only the ground layer at 16a. The thick pumice and substantial overlying ash in Fig. 4.2 differ from the 0.7 m and 0.1 m pair at 16a. The register places them 0.26 km apart. One exposure with lateral variation remains possible. Never add these two profiles together. Test removal of 16. WW-29 is close enough to 16 to merit caution about a common exposure, but describes Y1 only. The similar road names at C87-02 and RNC-004 likewise lack a common pit identifier. Keep separate visits without transferring bed contacts.

## Evidence held out

* Chernet’s 30 sampling entries give 29 grid references. Stations 5 and 15 sampled Y5, 6, 8 and 12 sampled Y2 and Y5, 7 sampled Y2, and 17 sampled all members. No associated fall thickness follows from the samples. Fig. 4.3 shows an unscaled mantle and remnant lapilli at N103/579103, differing from 17 at N103/579123. Station 9 repeats 8’s grid and was unsuitable. Stations 3 and 19 concern shore erosion. Stations 4b, 10, 11, 13, 14, 18 and 20–28 concern ground layer, lithics or ignimbrite. The 3 m and 20 cm examples in Figs. 4.4–4.5 refer to ground layer.
* Topping & Kohn pp. 380–381, 392–394 and [Topping (1973)](https://doi.org/10.1080/00288306.1973.10431368) pp. 419–423 describe widespread Taupo Pumice. Mangatawai’s pockets (20 cm), Access 10 (60), Poutu (40), Te Ponanga Saddle (95), Wairoa (50, variable) and Okupata (60) lack isolated airfall widths. Topping’s additional thesis logs include 900 mm at Ōtamangakau Canal, 580 mm with blocks and charred wood at Pukeonake (p. 292), 90 mm on upper Bruce Road and 280 mm at an eroded surface in Oturere Valley (p. 297). The gross widths could contain flow or redistributed pumice. Neither the surviving primary fraction nor retention of the entire fall is established. A mixed host at a truncated or poorly resolved exposure gives no event ceiling. For the older beds at these sites see the [Ōruanui audit](../taupo-oruanui/TONGARIRO.md).
* The 5–20 mm near Kuratau on p. 381 describes multiple sections without matched localities. The southern non-detection of Putty Ash provides no search threshold. The [offshore checks](PHASES.md#offshore-tp-across-the-date-line) still lack original paired logs resolving H209 and H210. Leave these and the unmeasured late cloud unconstrained here.

The 30 December 2026 search paired Kepa Road, Kuratau, Taupo Pumice and Tongariro terminology with New Zealand thesis records, Crossref, OpenAlex and DataCite. [Source hashes](hikurangi-provenance.json) identify the [Topping](https://ndownloader.figshare.com/files/34208948), [Kohn](https://ndownloader.figshare.com/files/31352716) and [Chernet](https://ndownloader.figshare.com/files/31449034) scans. The [phase replay](../../../benchmarks/phase_sources.py) reads the thirteen rows once and adds disjoint positive widths within each section. The earlier edition’s table digests are under **before_tongariro** in the receipt.

## How much do the six minima constrain the field?

[Single](../../../eruptions/taupo-232/README.md) changes from 78.03 to 78.55 km³ and Joint from 67.97 to 64.39 km³. The long eastern extension in Single remains poorly constrained. At 4a it predicts only 11.73 cm against at least 100 cm. Withhold Waitahanui alone and Single rises to 93.95 km³ while Joint stays near 64.35. Omitting 16 and 16a together gives 77.39 and 65.46 km³, respectively. Omitting just the photographic estimate at 16 gives 77.84 and 62.11. Keep the three field decisions independent of the residuals.

All eleven measured section totals occur in both holdouts. Applying the revised folds to both editions gives mean absolute log errors of 3.706 → 3.689 for Single and 4.158 → 3.670 for Joint across blocks. The outer scores move from 4.791 to 4.651 and from 3.412 to 3.523, respectively. Changes in the block boundaries account for the apparent deterioration in Joint on the original split. The very small number of measured totals limits the comparison.
