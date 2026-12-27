# Checking the Campanian source markers

[Italian field numbers](fig1.jpg) · [Cumulative Plinian panel](fig4.png) · [Numbered overlay](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/Campanian-Ignimbrite/second-review/figures/sections.png) · [52 paired marker centres, readings and IDs](profiles.csv) · [Registration checks in kilometres](registration.csv)

## Italian exposure map

[Scarpati & Perrotta, Figs. 1 and 4](https://doi.org/10.1130/B31331.1) and the [GSA supplement](https://doi.org/10.1130/2016059) supply logged beds and numeric distances and bearings. Searches of those materials, Rosi, Martí S2, the sample register and the type-section coordinates recovered no complete table of positions plus cumulative thickness for the 45 numbered sections. Figure 1 identifies the sections. Read only the values beside the diamonds in the top panel of Figure 4. Isopachs, their boxed labels and blank areas contribute no data. The source images are the embedded 4370 × 2318 px field map and the top 1170 rows of the 2901 px wide thickness plate. The origin is the upper left. Half-integer coordinates mark pixel centres. Each paired card shows position at left and thickness at right.

The S2 correspondences use thickness, neighbouring labels and map geometry. Fit a first-order affine transform from 28 markers to their rounded S2 locations. Retain tabular positions where available. Median and maximum residuals are 0.91 and 2.68 km. Leaving out one control at a time gives 0.99 and 4.10 km. Correlated compiler errors and extrapolation beyond the controls can be larger. Comparing the printed distance and azimuth from the transformed star (854, 1424) gives median 1.62 km and maximum 8.13 km disagreement. Those checks do not redefine the fixed model vent. Four decimals preserve the computation, without implying survey precision.

- Sections 7 and 10 both read 112. Their separate diamonds are clear. Which one inherited Italia29 is uncertain. Sections 4 and 8 use the named sample coordinates. Voscone uses the centre of a published field-coordinate range.
- At P1 there is an inclined, unboxed 1000 by the western diamond and a separate large boxed contour number. The pick retains a question mark for this unusually ambiguous position. Treat P1 and P2 as conditional minima of 800 and 600 cm after subtracting the entire 200 cm mixed upper package described for P1–P3. If that local subtraction or the numeral assignment fails, omit the corresponding point. At P3 prefer the separately logged basal Trefola stack.
- D1 and D2 in the caption conflict with the east–west well identities. Match the eastern 500 to Trecase by both position and thickness. Locate the western 220 by its marker, retaining uncertainty in its name. L1 supplies only one component of the measured lake total.

## Lakes Ohrid and Prespa

[Original inset](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/Campanian-Ignimbrite/second-review/figures/ohrid.png) · [Numbered inset](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/Campanian-Ignimbrite/second-review/figures/lakes.png) · [Five marker close-ups](lakes-1.jpg) · [Pixel coordinates and control stations](lake.csv)

[Sulpizio et al., Fig. 1](https://doi.org/10.5194/bg-7-3273-2010) locates Co1200 and Co1201 together. The original logs and PANGAEA records yielded four direct sites, but no separate numerical position for the shelf pair. Digitize only the position of the shared marker. The inset starts at (3890, 527) on PDF page 2 rendered at 600 dpi. The four controls are [Co1202](https://doi.org/10.1594/PANGAEA.770106), [Lz1120](https://doi.org/10.1594/PANGAEA.760956) and [Co1204/Co1216](https://doi.org/10.1594/PANGAEA.804717). JO2004 is an open reference marker without a measured CI site value here. Leave-one-out errors reach 11 km because two controls nearly coincide. Use the shelf range once and test omission. Its precise position remains uncertain.

Run `python -m benchmarks.european_sections` to replay registration and rebuild annotated sheets from the preserved pixel selections. The [locality decisions](../localities.csv) retain preferred values and aliases. The following links open the two original markers side by side.

| Profile | Location | Printed cm | Ledger ID |
|---|---|---|---|
| [1](sections-1.jpg) | Moiano | >35 | SP16-01 |
| [2](sections-1.jpg) | Tufara | >8 | S2-Italia39 |
| [3](sections-1.jpg) | Roccabasc. | 33 | S2-Italia38 |
| [4](sections-1.jpg) | Altavilla | 46 | S2-Italia32 |
| [5](sections-1.jpg) | Calore | 28 | S2-Italia35 |
| [6](sections-1.jpg) | S Angelo | 50 | S2-Italia31 |
| [7](sections-1.jpg) | Visciano | 112 | SP16-07 |
| [8](sections-1.jpg) | Acquafidia | 90 | S2-Italia30 |
| [9](sections-2.jpg) | Mugnano 1 | 104 | S2-Italia34 |
| [10](sections-2.jpg) | Mugnano 2 | 112 | S2-Italia29 |
| [11](sections-2.jpg) | Moschiano 1 | 125 | S2-Italia27 |
| [12](sections-2.jpg) | Moschiano 2 | 130 | S2-Italia28 |
| [13](sections-2.jpg) | Serino | >57 | S2-Italia24 |
| [14](sections-2.jpg) | Sala | 64 | S2-Italia23 |
| [15](sections-2.jpg) | Montoro | >85 | S2-Italia37 |
| [16](sections-2.jpg) | Voscone | 126 | S2-Italia36 |
| [17](sections-3.jpg) | S Anna | >38 | S2-Italia13 |
| [18](sections-3.jpg) | Castel S G | >116 | SP16-18 |
| [19](sections-3.jpg) | Nocera Inf. | >47 | S2-Italia12 |
| [20](sections-3.jpg) | Penta 1 | 76 | S2-Italia16 |
| [21](sections-3.jpg) | Penta 2 | 75 | S2-Italia15 |
| [22](sections-3.jpg) | Cava Longo | >57 | S2-Italia14 |
| [23](sections-3.jpg) | Cologna | 70 | S2-Italia25 |
| [24](sections-3.jpg) | Cava Arco | >49 | S2-Italia17 |
| [25](sections-4.jpg) | Campinola | >3 | SP16-25 |
| [26](sections-4.jpg) | Casole | >19 | SP16-26 |
| [27](sections-4.jpg) | Polvica | 55 | SP16-27 |
| [28](sections-4.jpg) | Cava LiCurti | >44 | S2-Italia26 |
| [29](sections-4.jpg) | Salerno 1 | >13 | S2-Italia21 |
| [30](sections-4.jpg) | Sordina | 44 | S2-Italia19 |
| [31](sections-4.jpg) | S Mango | >40 | S2-Italia22 |
| [32](sections-4.jpg) | Prepezzano | 39 | S2-Italia18 |
| [33](sections-5.jpg) | Pucara | >29 | S2-Italia08 |
| [34](sections-5.jpg) | V Equense 1 | 30 | SP16-34 |
| [35](sections-5.jpg) | V Equense 2 | >24 | SP16-35 |
| [36](sections-5.jpg) | Cesarano | 15 | SP16-36 |
| [37](sections-5.jpg) | Monticchio | >8 | SP16-37 |
| [38](sections-5.jpg) | Salerno 2 | 63 | S2-Italia20 |
| [39](sections-5.jpg) | Battipaglia | 23 | SP16-39 |
| [40](sections-5.jpg) | Principi | >10 | SP16-40 |
| [41](sections-6.jpg) | Poeti | >15 | SP16-41 |
| [42](sections-6.jpg) | S Agata | >12 | SP16-42 |
| [43](sections-6.jpg) | S Mango Cal | 54 | SP16-43 |
| [44](sections-6.jpg) | Tocco Caud. | >18 | SP16-44 |
| [45](sections-6.jpg) | Grottaminarda | >7 | SP16-45 |
| [P1](sections-6.jpg) | S Severino | 1000? | SP16-P1 |
| [P2](sections-6.jpg) | P Marmolite | 800 | SP16-P2 |
| [P3](sections-6.jpg) | Quarto | 1100 | SP16-P3 |
| [P4](sections-7.jpg) | Napoli | >110 | SP16-P4 |
| [D1](sections-7.jpg) | Western well (caption D1) | 220 | SP16-D1 |
| [D2](sections-7.jpg) | Eastern well (caption D2) | 500 | SP16-D2 |
| [L1](sections-7.jpg) | Lago Grande di Monticchio | 17 | SP16-L1 |
