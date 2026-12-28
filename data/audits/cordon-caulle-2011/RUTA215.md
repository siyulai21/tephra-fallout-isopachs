# Route 215, profile a

[Reported observations](../../inputs/cordon-caulle-2011-angostura-reported.csv) ·
[Fitting input](../../inputs/cordon-caulle-2011-angostura-fitting.csv) ·
[Phase register](../../inputs/cordon-caulle-2011-phases.csv) ·
[Route 215 edition](ruta215-provenance.json) · [Current inputs](ANGOSTURA.md) ·
[Rechecked Pistolesi sections](README.md#same-section-subtotals-and-the-late-cap)

**PC-R24-215 contributes one approximate 49 cm minimum**, including an
observed layer L. [Romero et al. (2024)](https://doi.org/10.3989/egeol.45173.1075),
*Estudios Geológicos* 80(1), 1075, pp. 4–6, link the thickest described
downwind exposure explicitly to Fig. 1a. We checked the
[CONICET copy](https://hdl.handle.net/11336/295891)
([PDF](https://ri.conicet.gov.ar/server/api/core/bitstreams/9bfadcdd-4696-47e0-a759-c20a245fbc4d/content), © 2024 CSIC,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) on
27 December 2026 UTC. The register transcribes the prose measurements,
takes the K interval and position from the figure, converts coordinates
and assigns coverage as explained below.

## Contact and total checks

Read from pre-eruption ground upward. The uppermost layer is finely
laminated gray ash. The authors report protected sites without observed
remobilization or transformation. The bed sequence matches their
primary fall interpretation. The separate mixed current and fall
exposures near the vent on p. 4 have no part in this column.

| Unit | Labels in Fig. 1a | Printed thicknesses in cm | Sum in cm |
|---|---|---|---:|
| I | A, B, C, D, E, F | ~7, ~14, 8, 5, 4, 3 | 41 |
| II | H | ~2 | 2 |
| III | K2–K5 | ~4 together | 4 |
| IV | L | ~2 | 2 |

The inclusive K label follows the drawing. No separate K bed depths
can be inferred. No G or K1 is measured in this profile. Keep each
printed thickness once. Individual thickness completeness describes
the bed or package as exposed. The entire sequence remains **partial**.

The p. 4 description gives 57 cm. The nine thicknesses sum to about
49 cm. As a cross-check, render p. 5 with
`pdftoppm -f 5 -l 5 -singlefile -r 320 -png paper.pdf profile`.
On the 2646 × 3742 pixel page, the top and 50 cm ticks of the scale
are near y = 2552 and 3283 from the top. The pre-eruption contact
is around y = 3260, or about 48–49 cm. This supports the component
sum at whole-centimetre precision. Some internal contacts differ
from the stated depths. The sketch supplies no independent field
measurement. The 8 cm mismatch with the stated whole thickness
cannot be assigned to an unseen bed or averaged across the column.

Methods on pp. 5–6 date the original non-distal work to 16–20 June
2011 or 5–9 and 25 January 2012, before activity ended in April 2012.
The article gives no visit date for profile a. Ten January 2018 checks found
changes under 4% at those revisited sites. The paper does not identify
profile a as one of them. Even with L present, a final surface is uncertain.
Use the observed stack as a minimum in the same sense as the other
interim logs. The 57 cm statement supplies no defensible ceiling on a
final sequence. Rounding, compaction and preservation still affect
the estimate. No uncertainty width is assumed.

## Position and possible repeats

Figure 1a prints 40°42′24.00″ S, 71°57′39.80″ W. Taking the negative
of degrees + minutes/60 + seconds/3600 gives −40.706666667°,
−71.961055556°. The datum is assumed WGS84. Stored digits preserve
the conversion, with field accuracy unspecified. From the catalogue
vent at 40°32′ S, 72°08′ W the WGS84 inverse gives 24.15 km at
143°, compared with 26 km SE on the drawing. The origin is rounded
and the paper gives no explicit common origin for the profile labels.
Retain the printed coordinates. No displacement along the axis was
applied.

Checked the preceding 109 sections and all 96 [original locations](localities.csv).
The nearest sections are GPS12 (1.507 km), 001 (1.556 km), 007
(1.563 km) and [CS2](SAMORE.md) (1.663 km). None shares the position
or section record. The forest site has a later approximate 50 cm bed.
[Swanson's transects](SAMORE.md) may overlap this field campaign,
including the 47.3 cm TdN50 pit mean. None of those means is a
separate point in this survey. Use the located log alone. Recheck
its identity if the field control point register becomes available.

## Other illustrated sections

Read the four printed positions at 320 dpi alongside the contacts.
The approximate depths below use the shared vertical scale only.

| Profile | Printed coordinates S, W | Decision |
|---|---|---|
| b | 40°42′44.97″, 71°56′40.29″ | Basal contact around 32 cm and K2 at top. Only 22 m from 001 and 34 m from GPS12. The diffuse contact between B and C and adjacent sections with different totals warrant checking the source register before interpreting this as another observation. |
| c | 40°40′52.66″, 72°56′54.70″ | About 16 cm to the substrate. Printed position is 70.9 km WSW of the registered vent, inconsistent with 24 km ESE. No conjectural longitude correction. |
| d | 40°29′40.45″, 72°09′42.77″ | About 10 cm total. Printed position gives 4.94 km NNW against 3.3 km NNE. The text describes ~1.5 cm A–F, ~3 cm G and >5 cm Unit III in this sector. The drawn K package spans only about 2.5 cm. Resolve site identity, position and bed assignment before using these values. |

Panels e–f have no station coordinates. The regional few millimetres
to a few centimetres cannot constrain them individually. See the
[field register search](#field-registers-and-distal-checks) for the
remaining control points.

## Field registers and distal checks

On 27 December 2026 UTC we searched CONICET Digital in English and
Spanish for `Cordón Caulle tephra thickness sampling`, `Puyehue ash layer`,
`Puyehue ceniza espesor`, `deposición ceniza Cordón Caulle vegetación`,
`Nahuel Huapi tephra`, `Lago Toncek caída ceniza`,
`Cerro Pantojo Tronador ceniza` and `CC2011-AC`. We also checked
DataCite for Puyehue–Cordón Caulle and the Romero article DOI.

* **First priority is Romero Supplementary Table S1.** Methods and
  Data availability point to 270 field control points. Gaitán recorded
  221 sheltered distal deposits from 7 June to 31 July 2011. This
  matches the size of the INTA interpolation subset described in the
  [previous review](SAMORE.md). Check station IDs and dates before
  treating either set as additional data. Romero and Swanson worked
  at the other 49 positions. Check all against Fig. 1 and the January
  transects. The ten 2018 checks are repeats. The
  [publisher](https://estudiosgeol.revistas.csic.es/index.php/estudiosgeol/article/view/1075)
  returned HTTP 503 during retrieval. The repository article lacks
  S1. DOAJ and DataCite did not yield a separate table. Fig. 3
  labels contours among control points. No station depths were
  inferred from the contours.
* [Beigt et al.](https://hdl.handle.net/11336/303758), pp. 23–24,
  describe over 400 direct measurements. Fig. 1A maps isopachs.
  Seek the point register and its overlap with INTA.
* [Daga et al.](https://hdl.handle.net/11336/29481), Table 1, p. 4,
  give five June 2011 fallout samples. CC2011-Ba4 and Ba6 share a
  Bariloche position on 4 and 6 June. CT at Confluencia Traful
  and SMA at San Martín de los Andes are from 6 June. AC at Trelew
  (43°15′ S, 65°18′ W) is from 5 June. The numerical limits describe
  grain sizes. None establishes a thickness or detection ceiling.
* [Vigliano et al.](https://hdl.handle.net/11336/250002), ch. 7,
  p. 157, discuss 30–50 cm over the area of Totoral and Piré.
  Bottom burial is inferred. Floating material concentrated at the
  shore cannot measure local airfall. [Montes de Oca et al.](https://doi.org/10.1007/s10933-017-9957-z),
  Figs. 2–3, collected cores at Verde and Toncek in Argentina in
  January 2012. The youngest identified tephra is from 1960–61.
  The [Toncek follow-up](https://hdl.handle.net/11336/302800)
  remained inaccessible. No threshold follows.
* [Magnin et al.](https://hdl.handle.net/11336/64594), abstract
  and study sites, give >40 and 40 cm at Pantojo, at the minute
  position of PC-C14-PU. The identity of the exposure is unclear.
  The <0.2 cm at Tronador cites Gaitán. Verify against the survey
  before interpreting it as a measured limit.

## Sensitivity to the inconsistent total

The [109-site SPS map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8c9edf5aa7ce589e8d106fa9f659616cd2ef5842/eruptions/cordon-caulle-2011/README.md) predicts 26.2 cm at the profile. The published estimate moves from 2.4882 to 2.4893 km³. Measured log loss rises from 1.468 to 1.538 in geographic blocks and from 1.167 to 1.267 in the outer band. The held-out sets can change when a station is added.

To compare readings, fit the standard SPS median to the [109-site fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8c9edf5aa7ce589e8d106fa9f659616cd2ef5842/data/inputs/cordon-caulle-2011-ruta215-fitting.csv) and calculate segmented volume at 1,440 azimuths by 385 radii. Using 49 cm gives 2.4893 km³. Substituting 57 cm in that single row gives 2.4890. Omitting the row gives 2.4882. Retain the observed parts on stratigraphic grounds.
