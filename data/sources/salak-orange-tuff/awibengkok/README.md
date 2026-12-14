# The earlier Awibengkok studies

[PDF catalogue and hashes](papers.csv) · [Figure controls](rasters.csv) · [Geological interpretation](../../../audits/salak-orange-tuff/awibengkok/README.md) · [Review code](../../../../benchmarks/pacific_salak_awibengkok.py)

These five papers discuss outcrops of the Orange Tuff in the Awibengkok geothermal field in West Java. The 2000 and 2010 field maps and the 2013 slope investigation provide an independent way to locate the earlier vent proposal and check what the engineering thicknesses measure. The later 2019 article cites some of this evidence, so the publications have overlapping histories.

## Recover the editions

The International Geothermal Association proceedings files were consulted on 14 December 2026 UTC. Their public links and exact identities are in [papers.csv](papers.csv). Save the originals in a separate directory using the filenames in that table. The repository contains measurements, source locators, interpretations and numerical checks. It does not redistribute the articles or their figures. The conference authors have not reviewed these identifications.

| Paper | Evidence used |
|---|---|
| [Stimac and Sugiaman 2000](https://worldgeothermal.org/pdf/IGAstandard/WGC/2000/R1008.PDF) | §2 on p. 2222 and Figure 2 on p. 2225. A regional correlation of maximum pumice size with a proposed source area. |
| [Hulen, Stimac and Sugiaman 2000](https://worldgeothermal.org/pdf/IGAstandard/WGC/2000/R0746.PDF) | p. 1273. Weathering of the surface fall deposit as an analogy for buried layers. |
| [Stimac, Baroek, Suminar and Sagala 2010](https://worldgeothermal.org/pdf/IGAstandard/WGC/2010/1281.pdf) | pp. 2–4, Figure 2 upper panel, §2.1.2 and Figures 4–7. Structural map and disturbed roadside exposures. |
| [Kristianto, Gunderson and Gunawan 2013](https://worldgeothermal.org/pdf/IGAstandard/INAGA/2013/ES.05_BudiK_CVX.pdf) | pp. 2–5, Figures 2, 3, 5 and 7 and Table 1. Two items are labelled Figure 2. Use the contour map in the right column of p. 2. |
| [Aprilina and colleagues 2015](https://worldgeothermal.org/pdf/IGAstandard/WGC/2015/12029.pdf) | p. 2 and Figure 2A on p. 3. The map modifies Stimac et al. (2008). |

The check uses Poppler `pdfimages -png` from page 1, so numbering starts at 0 for each paper. The archive records the SHA-256 of the **raw RGB channels in row order** after extraction, including the orientation in the native stream. Check the rendered page to interpret vertical flips in some panels. The two 2013 maps and the upper borehole panel are upright in the extracted images. The grade profile, legend and Figure 7 can appear upside down on extraction.

```sh
pdfimages -l 2 -png paper-6150.pdf terrain
pdfimages -l 5 -png paper-19965.pdf section
```

## Readings

* [links.csv](links.csv) gives the centres of geological landmarks in the two Figure 2 maps. The 2000 map is vector artwork on the fifth PDF page, 612 by 792 points. x and y run right and down from the upper left page corner. Use the centre of a circle path 6.17 points across, with a 1 point stroke. The five filled symbols near the name Cibeureum have diameters of 4.04 points. Their appended indices are local. The 2010 points use the apparent centres of small diamonds and converging linework. Some labels are partly hidden. The classification distinguishes a more legible group from conditional identifications. The 2000 location marked 1 is a target and has no 2010 correspondence used here.
* [terrain.csv](terrain.csv) records a regular grid of terrain matches for the 2010 image. [Independent surface, licence and credit](../README.md#independent-geographic-control). No field thickness, location of a 2019 reading or vent information enters the local offset estimation.
* [grid.csv](grid.csv) records map-axis controls and rectangular windows around the section on the 2013 maps. Columns `e300` through `e700` mean x at E 684300 through 684700. Columns `n800` through `n600` mean y at N 9252800 through 9252600. The last x and y controls use the frame at the limit of the labelled grid, where the numbers are displaced inward. The windows deliberately include space to either side of the section. Neither a precise borehole coordinate nor authentication of the projection follows from the grids.
* [fig5.csv](fig5.csv) records the coloured bands within the three upper drill logs. x limits include both endpoints. y values pick changes in fill and the edge of boundary strokes. Each raster coordinate is in pixels with the centre of the upper left pixel at (0, 0). An independent reading of the raw panel confirmed all three contrasts, the ambiguous third log and the 13 m engineering maximum in Table 1. The two readings concern the same published profiles.

See the [audit](../../../audits/salak-orange-tuff/awibengkok/README.md#reproduce) to rerun the registration and cross-checks.
