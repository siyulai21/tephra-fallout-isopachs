# Mazama principal observations and thickness intervals

The current 304-locality release resolves Young’s overprinted sections and retains the Bolan Lake measurement. [Current field audit and tables](../young-marker-review/README.md)

## Bolan Lake addition

The Bolan Lake edition contains **301 localities**, including the **5 mm (0.5 cm)** bed at Bolan Lake in the Siskiyou Mountains of Oregon. Briles et al. describe the site at 42°01′30″ N, 123°27′30″ W (42.025000° N, 123.458333° W). They report the ash at 4.86 m depth in an 8.97 m sediment core collected from the lake centre. Their chronology assigns the bed 7627 cal yr BP using the published eruption age. Above the ash, a wood sample at 4.63 m dates to 7152–7313 cal yr BP. Below it, wood at 5.70 m dates to 8763–9092 cal yr BP. The paper supplies no site-specific glass analysis or correction for focusing, compaction or redistribution. The discrete bed supplies one measured thickness, with those qualifications. The 2008 reanalysis uses the same 4.86 m horizon and its revised age model, so it provides a cross-check of the core record. [Briles et al. (2005), pp. 45, 47–48](https://doi.org/10.1016/j.yqres.2005.03.001) · [Briles et al. (2008), Table 2](https://doi.org/10.1016/j.palaeo.2008.05.007)

The source table has 47 measurements, 29 intervals, 129 lower limits and 96 upper limits. The archived observation maps show this intermediate edition. The [current wrapped fit](../../../../eruptions/mazama/README.md) includes the later Young corrections. [Reported table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Mazama_bolan_lake.csv) · [Fitting table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Mazama_bolan_lake_minimum_fit.csv) · [Source and input identities](bolan-lake-provenance.json) · [301-site observation maps](https://github.com/siyulai21/tephra-fallout-isopachs/tree/580afd31154844b33a211f2a9ccb22b4c74d7c2f/eruptions/mazama/observations)

## Preceding 300-locality edition

The preceding input contains **300 localities**. It adds 29 localities to the preceding 271-location audit. Each row contributed one observation. Coordinates are WGS84 longitude and latitude and thicknesses are centimetres. [Principal CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Mazama_primary_ranges.csv) · [All 872 locality and evidence decisions](locality-decisions.csv) · [Source readings and figures](source-notes.md) · [Input and source hashes](provenance.json)

| Principal observation | Localities | Model input |
|---|---:|---|
| Point thickness | 46 | `Thickness` |
| Two-sided interval | 29 | `Lower_cm` and `Upper_cm` |
| Lower limit | 129 | `Limit_cm` with `Kind=lower_limit` |
| Upper limit | 96 | `Limit_cm` with `Kind=upper_limit` |

## Where Buckland’s classification changes inclusion

All **71 P-coded S1 localities** have an explicit decision. Twenty-six already had a quantitative row under the same ID. Twenty-three previously omitted rows now enter the principal input. Gold Lake and Creston/Wilbur have a quantitative row under a different ID. Of the 20 remaining omissions, 16 lack an interpretable thickness for the target at the specified position. Four have numerical values with a specific field conflict. [All 71 S1 primary decisions](buckland-primary.csv) · [Original S1 transcription](../buckland2020-293-localities.csv)

| Omitted numeric entry | Field evidence |
|---|---|
| Muir Creek, 850 cm | The roadcut exposes lapillistone and overlying stratified sandstone. The charcoal context has a flow interpretation. A fall-only thickness cannot be isolated. |
| Carbon River, 5 cm | The cited three-inch value is a park-wide maximum. The section lacks a defensible local thickness. |
| Williams Lake Fen, 46 cm | Two horizons are separated by 9 cm of lake sediment. Their combined report does not resolve the climactic bed. |
| Goldeye Lake Fen, 2 cm | The investigator describes a mixed 20 cm low-organic interval. The published profile conflicts with a discrete 2 cm bed. |

South Ice Cave (68 cm), Three Creek (37 cm), Breitenbush (17 cm), Tepee Lake (10 cm) and Squeah Lake (2 cm) enter on Buckland’s P classification. Their audit distinguishes the compiler-supplied thickness from direct verification of the original bed. At Moscow the observer reports enhancement of a 60 cm package and an estimated original thickness of about 30 cm. The fitted conditional ceiling is 60 cm. Distance alone did not remove or admit a site. [Field and source decisions](buckland-primary.csv)

The full crosswalk also includes all 21 S1 rows labelled B (both primary and remobilised). Separately identified airfall already contributes at Wildcat Lake (1 cm basal component) and the Skagit delta (2 cm basal bed under R2001-KSNEA). At Cooley Lake, the hole repeatedly filled and could not penetrate the ash. The 252 cm entry cannot be assigned to an intact primary thickness. At Stampede, the newly recovered field classifications do resolve primary beds. [All catalogue classes and source decisions](locality-decisions.csv)

## How the ranges enter

The fit uses the probability that the log-thickness observation lies between the two endpoints. For a Gaussian observation with log mean μ and standard deviation σ this is Φ((log U − μ)/σ) − Φ((log L − μ)/σ). Mixtures integrate this event within each component before combining probabilities. Geographic training and held-out scoring use the same event. Each interval has one row and one pair of coordinates. A quoted range supplies no independent estimate of log standard deviation.

Examples include 1.27–1.905 cm at Portage Inlet, 15–30 cm wet thickness at Newman Lake, 0.4–0.5 cm in Yellowstone core YL16-2C, and 2–5 cm in Mount Baker section RS–5. At Creston the identified auger is retained once. At the Cypress Hills H, Q and Stampede sites, intervals represent variation between named primary soundings. The transcription provides the individual thicknesses and survey coordinates. [Range review](range-review.csv) · [Cypress Hills sections](cypress-sections.csv)

The audit also records ranges from mixed packages, partial eruptive units, multiple cores with documented focusing and studies reporting only a group-level facies envelope. These retain a one-sided constraint or an omission where only one endpoint or neither endpoint transfers to **original local fallout**. The CSV columns `ReportedLower_cm` and `ReportedUpper_cm` retain the observed values independently of the model columns. A bed depth pair such as 177–200 cm at Dog Lake measures a single 23 cm layer. [Quantity and locality decisions](locality-decisions.csv) · [Interpretation protocol](../../../../docs/methods/sites-without-measured-thickness.md)

The 300-locality edition precedes the current re-audit. The case page links the current wrapped fit, field changes and preceding revision. [Maps and results](../../../../eruptions/mazama/README.md)
