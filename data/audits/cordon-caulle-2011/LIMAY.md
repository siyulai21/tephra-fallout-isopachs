# Río Limay grassland measurements

[Lacey, Takenaka, LaBarbera & Tammone (2019)](https://doi.org/10.1371/journal.pone.0213311),
*PLOS ONE* 14, e0213311, pp. 3–4, 9, 15–16 and [S1 Table](https://doi.org/10.1371/journal.pone.0213311.s001),
p. 1, provide two independent site samples from the 2011 field season.
Each column has ten random locations without individual coordinates.
Use one published mean per study area. The field campaign was in
November–December 2011 (p. 15). No day is given for either column.

| Section | Position S, W on p. 4 | Area | S1 range cm | S1 mean and sample SD cm | Published cm |
|---|---|---|---|---|---|
| PC-L19-RG, Estancia Rincón Grande | 40°58′30″, 71°04′26″ | ~6 ha, mesic grassland | 2.7–5.0 | 4.17 ± 0.663 | 4.2 ± 0.7 |
| PC-L19-SR, Estancia San Ramón | 40°58′57″, 71°04′12″ | ~4 ha, mixed grassland | 2.4–4.0 | 3.35 ± 0.591 | 3.4 ± 0.6 |

Checked the page image of S1, samples 1–10. Column sums are 41.7 and
33.5 cm, sums of squares 177.85 and 115.37 cm². The published scatter
agrees with sample standard deviations. Neither this scatter nor the
range bounds the original fall. The manipulated depths of 0, 5, 10 and
15 cm in the grass experiment (pp. 7, 12, 17 and S8) are excluded.

Page 9 attributes the blanket at both sites to Puyehue–Cordón Caulle.
Fig. 1C–E documents the change at Rincón Grande. The natural deposits
were sampled across grassland, with no indication that drifts, channel
fill or cleared areas were targeted. Treat the means as preserved local
fallout. Activity continued into April 2012. Use **4.2 and 3.4 cm as
interim minima**, partial sections of unknown pulse composition.
The authors do not state inequalities. Neither the final surface nor
unit contacts are logged. Wind loss and compaction can depress the
means. Trapping or lateral addition could invalidate a minimum.
Both sites lie close together and may share preservation effects.

## Locations and repeats

Apply −(degrees + minutes/60 + seconds/3600) and assume WGS84. Positions
represent study areas. The sites are 895 m apart across the Limay,
consistent with the authors' <1 km. Distances from the catalogue vent
are 102.03 and 102.71 km. Checked all 112 preceding sections and all 96
[Pistolesi stations](localities.csv). The closest prior section to both
is PC-GPS10 at 1.905 and 2.481 km, a separate 3.9 cm minimum.

The matching 3.4 cm at [PC-SR2011](README.md#six-additional-sections-beyond-the-pistolesi-survey)
was measured in October on 20 grassland gaps over one hectare 8.737 km
from PC-L19-SR. Its reported scatter is 0.5 cm. Keep both samples.
The [Brazo Rincón core](RINCON.md) lies 64.88 km from PC-L19-RG.
[Hsu et al. (2017)](https://hdl.handle.net/11336/66251), manuscript
pp. 2–3 and 11, identify the same two focal populations. Their 3–5 cm
description and attribution of the greater Rincón Grande depth to
Lacey's observations supply no further measurement.

## Search and records withheld

On 29 December 2026 UTC, searches in CONICET Digital and OpenAlex
included “Puyehue cenizas”, “Laguna Piré”, “Pireco Piré”, “Lago Toncek”,
“Puyehue ash depth”, “Puyehue Ctenomys” and “tuco puyehue ash Ctenomys”.
The last led to the two published sets of measurements. No independent
waypoint resolved [Laguna Piré](ANGOSTURA.md#position-warning-at-laguna-piré).
The [Toncek article](https://hdl.handle.net/11336/302800) remained
restricted and the [Romero journal page](RUTA215.md#field-registers-and-distal-checks)
returned HTTP 503. Reopen with a core log or field register.

* [Cabezas-Cartes et al.](https://hdl.handle.net/11336/6707), proof
  pp. 2 and 4, Fig. 1, observed 2–5 cm on still-covered patches of
  basalt south of Ingeniero Jacobacci (41°26′ S, 69°45′ W) in early
  February 2012. Other patches were bare. The photo shows ash in
  hollows among exposed rocks. Their 40 control plots measure cover
  classes. Neither intact contacts nor a representative thickness was
  established. Wind concentration could explain the surviving depths.
  Retain as occurrence only. The 0.5 cm on p. 3 is an experimental
  track layer. [Ibargüengoytía et al.](https://hdl.handle.net/11336/36928),
  pp. 843–844, Fig. 1, describe wind loss and retention on sheltered
  rocks at separate Ojo de Agua and Abi-Saad sites. No depth was taken
  from the mapped distribution.
* [Pereira et al.](https://hdl.handle.net/11336/232790) supply 414
  species and visit records at 23 trap positions. The archive describes
  placement along ash isoclines. The analysis document labels the
  ash predictor in cm but gives no method for obtaining local depths.
  C2-8 and C2-9 share 27.7761898 and C3-1 carries 143.0804596.
  Require the origin and units of this variable before accepting it as
  measured thickness. [Morales et al.](https://hdl.handle.net/11336/12137),
  pp. 44–45, Fig. 1, plot 16 fields, ten bee transects and 32 broom
  populations with labelled isolines. These supply no matched point
  measurements.

The [receipt](angostura-provenance.json) identifies the two PLOS PDFs
by SHA-256. © 2019 Lacey et al., Creative Commons Attribution. Only
site facts, summary statistics and interpretations are retained.

## Influence of the grassland minima

Each check refits Steered Phase Shapes on the phase register with the publication settings. The weaker bounds substitute the smallest individual S1 readings for the two means. They test possible concentration without assigning the ten measurements invented positions.

| Included Limay evidence | Whole sections, km³ | Joint, km³ |
|---|---:|---:|
| Neither site | 2.929 | 2.402 |
| San Ramón alone | 2.989 | 2.410 |
| Rincón Grande alone | 3.002 | 2.413 |
| Both, 2.7 and 2.4 cm | 3.006 | 2.411 |
| Both, published means | 3.058 | 2.421 |

The whole-section field predicts 4.04 cm at Rincón Grande and 3.98 cm at San Ramón. It falls slightly below the first nominal minimum. Its outer 1 cm line encloses 109 of 114 sections. The extrapolated tail contributes 1.77 km³, so the fit remains sensitive to eastern coverage. On measured sections the mean absolute log error declines from 0.929 to 0.883 for spatial blocks and from 1.731 to 1.610 for the nine distal readings. These refits test the inclusion choice. They do not establish preservation.

The Río Limay edition extends the [111-site Angostura survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/70ea4c82f3e26379aaea0c04cdb239e5b7ad6fcb/data/inputs/cordon-caulle-2011-angostura-reported.csv). The [preceding register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/70ea4c82f3e26379aaea0c04cdb239e5b7ad6fcb/data/inputs/cordon-caulle-2011-phases.csv) gives the omission comparison above. The spatial block error on minima moves from 0.858 to 0.841 with the two additions.
