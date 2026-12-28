# Forest soils at Cardenal Samoré

[Current edition](ANGOSTURA.md) · [Reported observations](../../inputs/cordon-caulle-2011-angostura-reported.csv) · [Fitting input](../../inputs/cordon-caulle-2011-angostura-fitting.csv) · [Phase register](../../inputs/cordon-caulle-2011-phases.csv) · [Earlier checksums](samore-provenance.json)

On 27 December 2026 UTC we checked [Moguilevsky et al. (2018)](https://doi.org/10.4067/S0718-95162018005001502),
pp. 487, 489–490, §2.1, Table 1 and Fig. 1. The authors attribute
the deposits in native *Nothofagus pumilio* forest to the June 2011
Puyehue–Cordón Caulle eruption. They give approximate depths for
individual sites visited in **April 2014**. Each site contributes at
most one observation, irrespective of the five seedlings collected.

| Site | Published S, W | Elevation m | Tephra layer depth cm | Treatment |
|---|---|---:|---:|---|
| PC-M18-CS1 | 40°43.556′, 71°55.504′ | 1156 | ~50 | 50 cm, most adult trees survived |
| PC-M18-CS2 | 40°41.571′, 71°58.118′ | 1102 | ~50 | 50 cm, over 70% of trees died |
| CO, Cerro Otto | 41°8.673′, 71°20.413′ | 1144 | ~1 | Withheld, conflicting accounts at the control |

The two approximate depths appear separately in the column headed
*Tephra layer depth (cm)*. The authors describe ash over forest soil,
with the first generation of seedlings rooted in it. This survey
postdates the end of activity in April 2012 and predates Calbuco in
April 2015. Interpret each depth as a **complete local bed** and
section, with unknown pulse membership. Neither section resolves
A–F, G, H, K or L. The photos in Fig. 1c and g show the two substrates.
Neither photo documents both contacts of a 50 cm section. The depth
comes from the table. There is no stated precision beyond the
approximation, so no error or interval was added.

The site descriptions do not identify drifting, wash or emplacement
by currents. Forest cover, differing canopy damage, snow, slope
movement and two years of compaction or erosion could still affect
the depth. The study does not report slope angle or repeated depth
measurements. A minimum-only interpretation under net loss would
preserve the point used in fitting and change the validation event.
With Steered Phase Shapes, both sites together give 2.48821 km³.
Omitting CS1 gives 2.49244 km³ and omitting CS2 gives 2.48267 km³.
Omitting both gives 2.48706 km³ on the [earlier 106-site
survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/815f20d49435d62e877b513f346eacced81519de/data/inputs/cordon-caulle-2011-expanded-reported.csv). The joint change of +0.00115 km³ is smaller than either
individual effect. This comparison tests inclusion, leaving local
retention and redistribution unresolved.

Cerro Otto (−41.144550°, −71.340217°) presents a specific conflict.
Page 490 states that there was no layer over the soil where the
seedlings grew. [Fernández et al. (2018)](https://doi.org/10.4067/S0718-95162018005001503),
p. 501, §2.1, describe the same three sites and month, likewise
distinguishing the two thick layers from bare soil at CO. Their
general 0–2 cm description gives no field detection threshold. Keep
the Table 1 approximation for reconsideration if a measured exposure
can be tied to CO. There is no numerical zero or ceiling in this edition.

## Position and identity checks

Convert southern and western angles as −(degrees + decimal minutes/60),
assuming WGS84. Three decimals of minutes are printed. The coordinates
locate forest sites, with unknown offsets to individual exposures.
Checked the PDF images against the text extraction. Distances use WGS84
geodesics. CS1 and CS2 are 5.201 km apart.

| Site | Latitude, longitude | Catalogue vent km, azimuth | Nearest prior position | Offset |
|---|---|---|---|---:|
| CS1 | −40.725933333, −71.925066667 | 27.71, 140.6° | PC-GPS13, 35.6 cm minimum | 176 m |
| CS2 | −40.692850000, −71.968633333 | 22.54, 141.9° | PC-007, 44 cm minimum | 153 m |

We compared the prior survey and all 96 [Pistolesi stations](localities.csv).
GPS13 and 007 are the closest even including the omissions. These are
separate stratigraphic measurements of opening and later beds. No
copied reading, common ID or explicit shared exposure links either
to a forest site. Proximity warrants caution about spatial dependence.
Do not add forest depth to a nearby road section. PC-001 at the pass
is 2.20 and 3.00 km away, respectively. [PC-C14-PU](FOREST.md) is 2.35
and 6.37 km away. The January 2012 stand readings cover an earlier
period. No nearest-neighbour shift was applied.

The article gives 21.6, 16.5 and 90.5 km to PCCVC in table order,
with 94.6 km for CO in the text. Its broad complex reference at
40.5° S, 72.2° W would give 34.22, 29.02 and 101.90 km. The
[range check](../../../benchmarks/vent_ranges.py) used each stated
distance ±0.05 km for rounding, plus 0.002 km radial allowance for
coordinate rounding alone. CS1 and CS2 pass the pair tests. Both
CO differences exceed the corresponding site separations by 1.07
and 0.97 km even after rounding allowances, rising to 5.17 and 5.07
km for the text alternative. The distances cannot all identify one
exact origin. Retain the tabulated coordinates and catalogue vent.
CO's uncertain thickness is independent of this issue.

## Source verification and wider search

The [first paper](https://hdl.handle.net/11336/89312) and [companion](https://hdl.handle.net/11336/91535)
come from CONICET Digital. Only field facts and interpretations are
retained. The PDF SHA-256 digests, in that order, are
`906b5da76093a6b621c95a3d2195abb6a9d270b8f5c0b41b833f02e8bcba3bcf`
and `2d6c73f650d29c646efbb7abdbaa860771ccaa9a6d699068445d2cc0b6b13d10`.
The later [forest study](https://hdl.handle.net/11336/183737) did
not return a readable full text. Check for repeat depths or another
control exposure there.

* CONICET searches included `Puyehue Nothofagus tephra`, `Puyehue ash tephra deposition`,
  `Challhuaco Bayo Mona` and `Rapid recovery of the beetle`.
  [Ferreiro et al.](https://hdl.handle.net/11336/64357), pp. 3–4,
  measured 11 ± 2 cm on roadsides and 13 ± 3 cm in forest clearings
  along De los Siete Lagos in November 2014. The results pool three
  exclosures at least 2 km apart and their companion sites. Seek pit
  positions and separate depths in [the data deposit](https://doi.org/10.5281/zenodo.19118203),
  unavailable here. [San Ramón](https://hdl.handle.net/11336/54788)
  reports a 0–3 cm sampling interval and an approximate 3 cm average
  attributed to Gaitán and to Ghermandi and González (2012). The 2015
  paper's 41°04′ S 70°51′ W on p. 155 lies 15.23 km from PC-SR2011.
  The common ranch, sampling month, plot size and earlier citation
  warrant checking against a field register. Keep the original paper's
  position for its direct 3.4 cm mean. The later account supplies no
  independent thickness.
  The [Lago Toncek paper](https://hdl.handle.net/11336/302800)
  remains a core lead pending full text.
* In [Swanson et al. (2016)](https://doi.org/10.4067/S0717-92002016000100009),
  pp. 86–88, TdN10, TdN25, TdN35 and TdN50 have January 2012 pit
  means of 10.5, 25.4, 37 and 47.3 cm. [Nelson and Wheeler](https://doi.org/10.4067/S0717-92002016000100010),
  p. 98, describe sampling at the same transects. They supply no
  coordinates for the individual plots. Neither the ten additional
  transect points nor the forest plots can be matched to CS1 or CS2
  by longitude alone. The high-pass profile in Fig. 5 includes snow
  between ash beds. Keep these separate pending a survey register
  or independently controlled registration.
* [Lallement et al.](https://doi.org/10.25260/ea.14.24.1.0.38),
  p. 66 and Fig. 1, assign Acantuco, La Estacada and Castilla to
  Gaitán ashfall classes. [The later stream account](https://doi.org/10.4000/books.eunrn.20233)
  also describes in-channel accumulation. Neither gives independent
  bank readings for the [riparian profiles](RIPARIAN.md). [Pirk](https://doi.org/10.25260/ea.14.24.1.0.34),
  pp. 25–26, gives 3.7 ± 0.6 cm across eight Route 40 sites. No
  site-specific depths follow. [Craig et al.](https://hdl.handle.net/11336/64844),
  Tables 1 and 9, give town and road impacts, including >300 mm on
  the Samoré crossing. No additional exposure was identified.
* Searching CONICET for `ceniza puyehue suelos Bariloche` located
  [Piazza et al.](https://hdl.handle.net/11336/88752), pp. 31–32.
  The November 2011 ground ranges at Quetrihué (7–20 cm) and Traful
  (1–4 cm) each cover two plots. Neither endpoint is assigned to
  an individual plot. The ungrazed and grazed pairs are respectively
  40°47′10″ S 71°39′42″ W and 40°50′16″ S 71°36′43″ W at Quetrihué,
  and 40°35′36″ S 71°29′56″ W and 40°35′43″ S 71°29′53″ W at Traful.
  The 5 cm substrate samples in the later experiment are sampling depths.
* The most useful missing records are INTA's georeferenced road
  measurements for Río Negro and Neuquén. [Bran et al.](https://hdl.handle.net/11336/247834),
  ch. 5, pp. 114–115, Fig. 5.2, report 276 measurements starting
  three days after onset (221 used to interpolate and 55 to validate)
  and 203 later visits from 25 November to 15 December 2011. Seek
  both original station lists with measurement dates, including
  validation sites. The later survey records redistribution east of
  Pilcaniyeu. The kriged classes are unsuitable as point observations.
  The [farm comparison](https://hdl.handle.net/11336/66182), §3,
  explicitly draws on both isopachs and farmer estimates.

## Unlocated mountain plots, January 2012

[Ruggiero and Werenkraut (2014)](https://doi.org/10.25260/ea.14.24.1.0.35),
*Ecología Austral* 24, pp. 32–35, measured one soil core at each
of 32 reoccupied plots. Their direct observations in [Fig. 2, p. 35](https://ojs.ecologiaaustral.com.ar/index.php/Ecologia_Austral/article/download/35/38#page=5)
differ from the regional Gaitán classes in the site description.
Each candidate below is identified by mountain and nominal elevation.
Keep all 32 outside the fitted survey and phase register. No individual
horizontal coordinates were recovered, and a single mountain position
would conflate independent plots over as much as 1100 m of relief.
Exposure and snow redistribution may vary markedly over this profile.

Figure 1 and [the original survey](https://hdl.handle.net/11336/12051),
Fig. 1, give the following reference positions in degrees and minutes.
[The related site account](https://hdl.handle.net/11336/6692) also
uses minutes. The decimal-looking forms on p. 33 of the 2014 paper
repeat the digits of the minutes. Use the explicit minute notation
for locating the mountains. The figures do not tie a published
coordinate to a particular summit core.

* Bayo, 40°45′ S 71°36′ W, nine circles.
* La Mona, 40°34′ S 71°42′ W, eleven downward triangles.
* Challhuaco, 41°13′ S 71°19′ W, twelve squares. No common plot
  with PC-C14-CHA is established.

Each filled cell records the vector ordinate and approximate depth
in cm, rounded to a tenth for review. A dash means no plotted station.
The highest three Challhuaco points lie on or very close to the zero
tick, with no documented detection threshold. The paper's summary
of ≤2 cm at Challhuaco understates several marks, especially 1400 m.
No bound has been transferred from that summary.

| Elevation m | Vector x | Bayo y / cm | La Mona y / cm | Challhuaco y / cm |
|---:|---:|---:|---:|---:|
| 800 | 932 | — | 4821 / 8.3 | — |
| 900 | 1008 | 4963 / 11.3 | 4797 / 7.8 | 4526 / 2.2 |
| 1000 | 1085 | 4993 / 11.9 | 4755 / 6.9 | 4507 / 1.8 |
| 1100 | 1161 | 5132 / 14.8 | 4731 / 6.4 | 4477 / 1.1 |
| 1200 | 1238 | 5059 / 13.3 | 4809 / 8.1 | 4489 / 1.4 |
| 1300 | 1314 | 5035 / 12.8 | 4803 / 7.9 | 4507 / 1.8 |
| 1400 | 1391 | 5059 / 13.3 | 4831 / 8.5 | 4551 / 2.7 |
| 1500 | 1467 | 5059 / 13.3 | 4807 / 8.0 | 4519 / 2.0 |
| 1600 | 1544 | 5059 / 13.3 | 4855 / 9.0 | 4543 / 2.5 |
| 1700 | 1620 | 4645 / 4.6 | 4675 / 5.3 | 4446 / 0.5 |
| 1800 | 1697 | — | 4651 / 4.8 | 4425 / unresolved |
| 1900 | 1773 | — | — | 4425 / unresolved |
| 2000 | 1850 | — | — | 4422 / unresolved |

Source PDF SHA-256 `653a99eab07819833c052abebd2652110717ed3326b77cd926b6ad4d607fbd61`.
Use `pdftocairo -f 5 -l 5 -svg input.pdf figure.svg` on the published
[article](https://ojs.ecologiaaustral.com.ar/index.php/Ecologia_Austral/article/view/35)
([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). The
ordinates above are the rounded endpoints of the three sequences of
straight connecting segments, before their SVG transform. The graph's
coordinates increase right and up. The matrix maps to page coordinates
`(0.131786x − 1.851584, 785.898872 − 0.131786y)`. The 0 and 16 cm
ticks are at y = 4422 and 5191. The 8 cm tick at 4807 checks the linear
scale to within one unit. Use `16(y − 4422)/769` cm. The 600 and
2200 m ticks span x = 779–2003. For example, Bayo at x = 1161 and
y = 5132 corresponds to the 1100 m circle at about 14.8 cm. A second
visual check used the 500 dpi rendering, upper-left origin, crop x =
560, y = 640, width 1340 and height 980, where that circle lies near
(491,119). The last Bayo circle falls below the adjacent triangle.
These are approximate graph readings for tracing the missing sites.

The [UBA thesis](https://bibliotecadigital.exactas.uba.ar/collection/tesis/document/tesis_n4785_Werenkraut)
and [follow-up](https://hdl.handle.net/11336/123234) were unavailable.
The [GBIF register](https://doi.org/10.15468/v4s3wz) describes 50 sites
in longitudinal transects and cannot establish a match to the 32
elevational sites. Reopen with the 2005–06 GPS register, the 2012
reoccupation table or an author crosswalk to the later measurements.
