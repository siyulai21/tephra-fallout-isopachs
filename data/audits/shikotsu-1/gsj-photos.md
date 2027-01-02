# Shikotsu pumice at Shimamatsu, Hayakita and Hiroo

[Takarada et al. (2022), GSJ LVI 02](https://www.gsj.jp/data/LVI/02/GSJ_MAP_LVI_02_2022_D-L.zip) · [Earlier interpretation](PHASES.md#other-logs-and-offshore-checks) · [Section register](../../inputs/shikotsu-1-phases.csv)

## Two enclosed beds and an open exposure

The earlier account places A11 and A13 below current deposits. The original photographs and Japanese captions instead show the following succession. Read the numbers once per face. Positions in the register reproduce the printed coordinates.

* **A11, Hayakita–Tomioka, p. 30, panels A and B**. The white, well sorted, coarsely stratified pumice lapilli measure **4 m (400 cm)** above Kt-1. Brown windblown sediment separates Spfa-1 from younger En-a. The 180 cm below Kt-1 and the 2 m scale add nothing. [K59-10](katsui.md) is 0.48 km away at its approximate position and has a different cover and width. GUIDE-3 is 1.18 km away.
* **A13, Etsukisai coast, Hiroo, p. 32**. The authors mark both edges of **about 50 cm** of fine pumice fall in the windblown cover of terrace gravel. Use the stated value despite local irregularity. S032 lies 1.40 km away. S033 has the same width 1.83 km away. Neither identifies this 2021 face.
* **A12, Hayakita–Hokushin, p. 31**. In contrast the 50 cm immediately above the pumice here is explicitly Spfl. Keep the exposed **≥200 cm** Spfa-1 as a minimum in a partial section. Exclude En-a and Ta-d. The 2017 exposure is 0.96 km from the probable Nitapporo cut S091.

Section 2.2 on p. 3 distinguishes the initial A–B pumice package, currents C–E and a later F fall and surge. Section 3.6 on p. 11 includes both pumice and distal fine ash in the survey. The three captions identify the **pumice** package specifically. At A11 and A13 infer complete local sections from the enclosing older and younger material, the reported whole beds and the absence of another identified Shikotsu fall within that sequence. This judgment concerns local coverage. It does not require F to have reached either face or establish perfect preservation. Wind erosion or an unrecognized thin ash could leave these amounts incomplete. Test both as partial. No individual A, B or F thickness follows.

## A9, Shimamatsu, Kitahiroshima

On p. 28 the 2017 photograph locates a separate face at 42°56′8.8″ N, 141°30′28.1″ E (42.935778, 141.507806, assumed modern geographic datum). S117 and S078 lie 1.32 and 1.92 km away. The basal band labelled Spfa-1 (A and B) underlies nonwelded Spfl (C–E). The source describes interbedded surge, flow and fall within proximal A and B on p. 3. Neither the photograph nor its caption separates their fractions. The broadest plausible envelope gives a conditional **≤244 cm** for retained airborne material in that package only. Treat the section as partial. No whole-deposit ceiling follows. This depends on local retention, limited perspective distortion and a scale in the same plane. Omission tests those assumptions.

Use the original 1451 × 1088 photograph, upper-left origin, y increasing downwards. At x 402 the white 1 m bar spans y 801–848 inclusive (48 px). The dark basal break is near 850. At the top the band grades into paler massive material around 758. Allow 5 px for the base, 15 px for the less distinct upper transition and 1 px at each bar end. The maximum width is 100 × (855 − 743) / 46 = 243.48 cm, rounded up. The nominal band thickness cannot set a lower bound on the fall fraction. Reproduce the full frame and detail in memory with PyMuPDF and Pillow using the linked zip as `z` (a Python ZipFile).

```python
import fitz, io
from PIL import Image
from hashlib import sha256

b = z.read(next(k for k in z.namelist() if k.endswith("D-L.pdf")))
assert sha256(b).hexdigest() == "b3733dc222b8d0b5ddf53fc6c8988615e85df6f85b7a29ca040396ca39ab03d1"
d = fitz.open(stream=b, filetype="pdf")
full = Image.open(io.BytesIO(d.extract_image(d[30].get_images()[0][0])["image"]))
detail = full.crop((280,690,560,890)).resize((1120,800),Image.Resampling.NEAREST)
```

## Remaining records and source search, 2 January 2027 UTC

* A1 (p. 20) is a Misawa face about 105 m from 150513-1. Its scale within the pumice leaves the base uncertain. A2 (p. 21) lies 28 m from the [Opoppu proxy](PHASES.md#覚生川--what-can-be-added-at-opoppu) and shows erosion, surge and interbedding. Neither supplies an independent increment. A3–8 show currents and A10 reworked ignimbrite. A14 repeats [S213](PHASES.md#distal-ash-at-konan-and-in-the-sea-of-okhotsk).
* CiNii searches included 島松 支笏, 島松 軽石, 北広島 支笏降下軽石, Shimamatsu Shikotsu, 富良野 テフラ and 石狩平野 支笏 コア. No table or field log with an isolated Shimamatsu fall width emerged. The [Eniwa report, p. 14](https://www.hro.or.jp/upload/29771/sapporo31.pdf#page=20) describes a broader pumice member. The [2018 guide](https://doi.org/10.5575/geosoc.2018.0038), [Opoppu paper](https://doi.org/10.5026/jgeography.127.247) and [later chronology](https://doi.org/10.1186/s40623-025-02255-0) yielded no textual Shimamatsu match. A log at this photographed face could resolve the fall fraction.
* [Yūfutsu Plain road boring, June 2003, §3](https://doi.org/10.14866/ajg.2004s.0.43.0) did not recover a primary Shikotsu bed to about 60 m. Rounded pumice in younger sediments at 11.5–46 m may be redeposited. The 20 cm near 52 m belongs to En-a. The hole gives no calibrated absence. The [Moere cores](https://doi.org/10.15080/agcjchikyukagaku.71.2_43) MB-4, MB-5 and MB-11 and [Nakanuma study](https://doi.org/10.15080/agcjchikyukagaku.75.1_3) H29B-1 and H29B-2 report Spfl in the survey summaries. No isolated airfall width follows from those current identifications.
