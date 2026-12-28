# MB2 at Lake Tamar and Oreste bog

**TML1 adds one interpreted 0.6–1.9 cm interval** west of the Skyring
transect. The evidence is the photographed ash bed in a piston core.
Oreste extends the evidence for dispersal to Isla Navarino but provides
no comparable bed thickness.

## Lake Tamar

[Jean P. Francois S. (2014), Cologne dissertation](https://d-nb.info/107037136X/34)
(F14), pp. 25–28 and 46–49, describes the 2006 UWITEC campaign. The
composite includes an upper piston core (LT-I, 0–493 cm), a deeper
piston core (LT1-II, 400–764 cm) and a gravity core (LaTM, 0–111 cm).
The upper piston core alone covers the younger Burney bed. Table 4
calls it TA1-I. Figs. 21 and 22 label the sequence TML and TML1.

| Pick | [Fig. 21, p. 48](https://d-nb.info/107037136X/34#page=68) and Table 4 | Decision |
|---|---|---|
| 1 · TML1 | Burney-T1, 148.5 cm composite, 136.9 cm corrected, 3,860 ± 50 radiocarbon yr BP | MB2. One visible band through the core, undifferentiated. |
| 2 · deeper bed | Burney-T2, 311.5 cm composite, 287.4 cm corrected, 7,890 ± 45 radiocarbon yr BP | Older eruption. Exclude. |

These are the only two cyan tephra entries in the lithology column.
The duplicate symbols in the section column and the grey markers in
Fig. 22 refer to the same beds. The investigator attributes both to
Burney on geochemical evidence from Kilian (p. 47). The event ages are
assigned. Independent plant macrorests above and below pick 1 gave
3,524 ± 41 at 125 cm and 4,037 ± 130 at 161 cm, both radiocarbon yr BP
(KIA31947 and KIA31948). The gyttja continues on both sides without a
reported break. Infer a complete local record. No fall pulses can be
distinguished. Lake focusing or some loss is possible.

### Checking the core position

Use the circled piston station in [Fig. 11c, p. 26](https://d-nb.info/107037136X/34#page=46).
The seismic transect confirms the deep basin, at 22 m water depth.
The named lake at 52°54′22″ S, 73°48′11″ W (p. 25) falls near its
centre. [Lamy et al. (2010), PANGAEA.760028](https://doi.org/10.1594/PANGAEA.760028)
give 52.9035° S, 73.8019° W for TML1. That position projects to
580582, 4137792, north of the bathymetry panel. The two published
positions are respectively 109 and 209 m from the adopted point.
The matching site code, water depth, corer, sequence of plant dates
and Burney ages identify the archive. Use the bathymetry station.
Do not duplicate the 1.229 m age tie in the earlier chronology or
confuse it with the **marine** TM1 in 31 m of water or Baeza's short
TA-1 at Cabo Tamar.

The island's longitude and Fig. 11a support UTM zone 18S.
Assume WGS84. In the 520 dpi Fig. 11c crop below, x increases rightward,
y downward, first pixel centre (0.5, 0.5). Using the outer labelled ticks,

- Easting in metres is `580400 + (x − 370.5) × 200/536`.
- Northing in metres is `4137750 − (y − 57.5) × 300/805`.

The circle centre (588, 424.5) gives (580481, 4137613). The withheld
ticks at x = 638.5 (580500) and y = 326.5 and 594.5 (4137650 and
4137550) agree to within 0.3 m. This checks the graphic scale only.
The symbol spans about 21 m at 0.373 m per pixel. A second reading
at 130 dpi places its centre near (386.5, 1081) on the full page,
within 1 m on the same grid. Round to 10 m before converting from
EPSG:32718 to longitude and latitude. **580480, 4137610** gives
**−73.803378476°, −52.905152529°**, 69.59 km at 202.96° from the
catalogue vent. The digits preserve the conversion. Both axes are
approximate at the symbol scale, with the absolute survey accuracy
and datum unverified. The full-resolution GSHHG mask counts the
point as land. Fig. 11c resolves the small lake directly.

### Reading the contacts

Use the core scan, the adjacent centimetre ruler and the lithology
key in Fig. 21. Appendix Table 1, pp. 138–139, distinguishes light
sediment deposits of type IV at 145.4, 152.8, 157.1, 158.9 and 161 cm.
None is included. The correction to composite depth changes by
`(161 − 148.8) − (125 − 114.4) = 1.6 cm` between the dated macrorests.
The thicknesses of just the first four intervening type IV deposits
total 3.0 cm. The corrections cannot be unpacked as an inventory of
all five beds and the ash. The two dated samples bracket the ash in
time, but their spacing and the corrected depths do not give its width.

The 900 dpi crop puts the 140, 150 and 160 cm tick centres at y =
311.5, 410.5 and 509.5. This gives 9.90 working pixels per cm.
Between x = 700 and 900 the bright continuous band occupies rows
390–401 inclusive. Its upper and lower edges at 390 and 402 are at
about 147.93 and 149.14 cm. The native 50 × 1152 core image (PDF
object 303) has two bright rows here, six working pixels per row.
Allow a half native row at each contact, assuming the two bright
rows are the bed and the neighbouring darker rows are host.

| Contact or check | Reading in crop coordinates | Implied span |
|---|---|---|
| Thinnest compatible reading | Upper edge 393, lower edge 399 | 6/9.90 = 0.606 cm |
| Thickest compatible reading | Upper edge 387, lower edge 405 | 18/9.90 = 1.818 cm |
| Self-check, separate 450 dpi render | Edges near 198–205, 4.95 pixels/cm | About 1.4 cm |

Round outwards to **0.6–1.9 cm**. The cyan fills in the two columns
span 0.977 and 0.848 PDF points, about 1.23 and 1.07 cm on the
same ruler. They corroborate the order of magnitude. Symbol widths
alone would be weak evidence. Image compression, registration and
diffuse contacts could affect the reading. The range covers contact
selection under the stated interpretation, without a preservation
correction. Omission tests a failure of that interpretation.

### Visual replay

![TML1 position, contact ranges and rejected older bed](tamar-check.svg)

The full linked pages give the unaltered captions, neighbouring beds
and station mark. Use these commands with the DNB copy saved locally
as `F14.pdf` to inspect the picks. No third-party plate is redistributed.
Pages use the full A4 crop box (595.28 × 841.89 pt), rotation 0.
All offsets refer to the upper left. Poppler 26.05.0 produced these
readings.

```sh
pdftoppm -f 46 -l 46 -r 520 -x 960 -y 3900 -W 1220 -H 1220 -singlefile -png F14.pdf station
pdftoppm -f 68 -l 68 -r 900 -x 1325 -y 2760 -W 2100 -H 690 -singlefile -png F14.pdf bed
pdftoppm -f 68 -l 68 -r 450 -x 640 -y 1375 -W 1110 -H 390 -singlefile -png F14.pdf check
pdfimages -f 68 -l 68 -j F14.pdf native
```

## Oreste bog, Isla Navarino

[Sapkota (2006), Heidelberg dissertation](https://doi.org/10.11588/heidok.00007016),
[DNB copy](https://d-nb.info/982377444/34), pp. 53–54, 57–59, 62–64,
74, 79 and 86–87, places the 1995 peat core at 55°13′13″ S,
67°37′28″ W (−55.220278°, −67.624444°), about 498 km southeast
of the volcano. The 542 cm core was sampled in 2 cm increments.
The [journal abstract](https://doi.org/10.1177/0959683607078981)
reports the same core and favours Burney at about 4.2 cal ka BP.
The 60, 158 and roughly 490 cm anomalies have other assignments.

The Chapter 2 ash peak at 293–300 cm lies between two dated stems.
ETH-30890 at 279.5 cm gave 3,700 ± 55 radiocarbon yr BP, and
ETH-30891 at 305.5 cm gave 3,985 ± 60. Chapter 3 places abundant
pumice over 293–305 cm. Neither span measures a discrete deposit.
The 4% peak in Fig. 4 is the residue after combustion of dry peat.
The approximately 2% acid-insoluble fraction is part of that residue.
Microscopy confirms glass but does not make all the residue volcanic.

As a scale check, assigning 4% to **every** centimetre of the wider
12 cm zone and using 0.10 g/cm³ (upper end of the typical dry peat
density on p. 63) would yield 0.048 g/cm² of residual solids.
For 0.5 cm of original fallout to give that much recovered mass,
the product of retained fraction and original bulk density would be
0.096 g/cm³. The typical density is no hard ceiling and neither
retention nor ash recovery is calibrated. The profile establishes a
probable occurrence only. Reopen with a mass balance for the event
and an independent bound on preservation.

## Search and fingerprints

On 28 December 2026 OpenAIRE searches for `Tamar Lake Patagonia`,
`Tamar Lake Francois`, `Oreste bog` and `Burney volcano` led to
the two doctoral accounts. DNB supplied the originals. The DataCite
and OpenAIRE follow-ups on `TML1`, `Lake Tamar tephra`, `Lago Tamar tefra`,
`Turbera Navarino ceniza` and `Sapkota peat bog Burney` returned no
additional contact table. [Breuer et al. (2013)](https://doi.org/10.1016/j.geomorph.2013.01.009)
remains a lead for the full survey. The [AWI record](https://epic.awi.de/id/eprint/24217/)
did not supply the article. An original description of both contacts
in the 2006 field log would supersede the reading above.

| Source | SHA-256 |
|---|---|
| F14, DNB 107037136X | `9c955864bf5e52ededc91b2a532693e06ebac2b6a5b470b48cac41182dfc6c93` |
| Fig. 21 native-000.jpg | `21f9cc12b65a16eaeb3e24d5bffedda1bf5aa987e84b5b4ab20bdb051b276262` |
| Fig. 11c station.png | `18d764cdd6e39c8ce7ffedcba1ac1ac031bfc55600a3cec227e5d5cda688baa8` |
| Fig. 21 bed.png | `944710239a5ed5d95bf26a00e2f2f011538d3f0f8c66689a5f459b89f1787bfc` |
| Fig. 21 check.png | `28fed22b309f2c2e4c8ce14f5f505699ffe06f75af0ca29b68749482ae0fed0b` |
| PANGAEA.760028 text | `2ca7a9b323d36c21911a5bcd74a88818d8cc7b32b269f72637efef7494caafad` |
| Sapkota, DNB 982377444 | `986300e73416afff6d3351308c8a1062999b978c1a15efaa42e8a2a23c7cc353` |

## Sensitivity of this revision

The primary estimate falls from 17.71 to 14.01 km³ (−21%). Geographic holdout loss rises from 1.014 to 1.051. This lake strongly constrains the southwestern flank. The diagnostic estimate changes from 14.01 to 14.04 km³ using the PANGAEA position (52.9035° S, 73.8019° W) and returns to 17.71 km³ without the bed. Whether the layer represents local primary fallout matters much more than the conflicting positions. Seek a direct measurement and a check for lake focusing before interpreting the reduction.

[Published map and holdouts](../../../eruptions/monte-burney-mb2/README.md). Diagnostic refits use accelerated Steered Phase Shapes, 1,440 directions, 385 radii and the anchored segmented volume estimate. Compare these refits on their own grid. Lower holdout loss is better and the survey changes can alter the folds.
