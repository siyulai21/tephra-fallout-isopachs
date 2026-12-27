# How far does fallout extend beyond the survey?

[Angular Reach + gap and flank thinning](regional-flanks.md) is the Regional Reach comparison method. This guide records the methods that led to it. The earlier complete account has the matched plates, case-by-case comparisons, equations, and sensitivity tests. [Full development record at a71ab54b](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md)

## Distal transport trend

An earlier publication model, `angular-reach+transport-trend`, supplies the starting field for gap thinning. It transfers broad changes in thinning across well-sampled directions. Sharp crosswind structure requires replicated transects. The model retains the original Angular Reach prediction inside protected sectors. The wide-gap prior in the current model can also reduce that prediction when the shape still extends into a possible upwind sector. [Publication limits](../OUTPUTS.md) · [Wide-gap rule](gap-thinning.md#two-training-fits-and-a-one-sided-bound)

### Second choice, smooth narrow

Use `angular-reach+smooth-narrow` as the second candidate. Its crosswind test requires replicated transverse contrasts. Where that evidence is absent it retains original Angular Reach. The revision removed the severe bends of the early narrow method. Transport trend leads on mean distal and geographic loss in the 38-survey comparison. Smooth narrow has a small advantage on quadrant loss and lower distal loss in 14 surveys, including the Youngest Toba Tuff. [Paired smooth-narrow folds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/smooth-narrow.csv) · [Transport-trend folds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/transport-trend.csv)

### Prediction beyond the survey

These 38 surveys informed development. Each eligible fold has equal weight within its survey. Each eligible survey has equal weight. Loss is measured in natural-log cm as negative log predictive density for a measured bed. Lower values are better.

| Distal test | Original Angular Reach | Early narrow | Smooth revision | Transport trend |
|---|---:|---:|---:|---:|
| Measured loss | 1.752 | 1.547 | 1.707 | 1.583 |
| Mean absolute error of regional median | 1.213 | 0.991 | 1.166 | 1.072 |
| Coverage at nominal 95% | 83.0% | 88.9% | 83.9% | 88.1% |
| Mean width at 95% | 4.941 | 4.168 | 4.973 | 4.806 |

Against smooth narrow, transport trend reduces misses among 663 measured beds ≥1 cm from 141 to 123. False inclusions among 223 thinner beds rise from 44 to 53. Beyond four times the outer training radius, the 95% interval covers 31 of 49 measurements. Geographic loss improves from 1.346 to 1.337. Excluding Fuji and Pirehueico reverses that gain. [Full score and coverage comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#prediction-beyond-the-survey)

### How the correction works

1. Rebuild directional support from the training rows. Where replicated crosswind contrasts qualify, use the smooth-narrow predictor. Otherwise merge the original protected arcs and separate the remaining surveyed sectors.
2. Fit original Angular Reach and its narrow component. At distinct training bearings sample the difference of their latent log medians at 0.5, 1, 2, and 4 times the outer training radius. Weight the ring and bearing contrasts by distance, correcting for dense traverses.
3. Gate the correction to zero in protected arcs. Increase its influence smoothly toward the centre of each sampled sector and farther from the vent. The shift is capped at a factor of two at the outer training radius and four farther out.
4. Shift the distributions so they share the adjusted regional median, then pool them with the fitted trend weights. Evaluate coverage and event probabilities on the resulting distribution. [Exact weights and sensitivity tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#how-the-correction-works) · [Transport trend implementation](../../src/empirical_isopach/models/wrapped_angular/trend.py)

### Geometry and field support

The comparison used 233 eruption–level pairs at full, intermediate, and proximal scales. Smooth narrow and transport trend each had ten main loops turning inward at least 20° and six turning outward at least 90° at the 2% chord scale. Their main loops had no inward bend of 45° or more. At 0.1, 0.25, and 0.5 cm, four deep inward bends persisted, including two at Mount St. Helens. Calbuco retained a detached 0.5 cm loop. The northwest Hudson and southern Vesuvius flanks remained as broad as in original Angular Reach. [All historical shape and field comparisons](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#geometry-and-field-support) · [Map review protocol](../ADDING_METHOD.md#quantifying-contour-shape)

### Reproduce the trend comparison

The original development comparison refit 223 training sets. It reused earlier scores on 97 splits with identical withheld predictions, after checking zero shift and zero narrow weight at all those sites. Use the frozen dataset editions and score each evidence type separately. The current catalogue uses the gap-thinning protocol. Select each historical predictor explicitly. [Frozen transport-trend comparison and commands](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#reproduce-the-trend-comparison)

~~~sh
tephra-isopachs benchmark --model angular-reach --model angular-reach+transport-trend \
  --reference eruptions --output trend.csv
tephra-isopachs review mount-st-helens-1980 --model angular-reach+transport-trend \
  --baseline wrapped-angular-covariance --numerics accelerated --output trend-review
~~~

## Localized transport for the wrapped family

The optional `localized-transport` and `narrow-transport` settings extend the wrapped covariance with overlapping windows on log radius. The narrow variant adds shorter angular scales for crosswind variation. The likelihood and physical area calculation retain the same definitions. These variants supplied controls for the published Angular Reach work. [Basis, window scales, and archived packet definitions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#localized-transport-for-the-wrapped-family)

## Where narrow transport changes Angular Reach

The early method followed short fluctuations across the sweep of a deposit and gave Mount St. Helens a deep notch and a sharp tip. Smooth narrow restricts that resolution to training evidence from replicated crosswind sections. [Matched review and revision](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#where-narrow-transport-changes-angular-reach)

### Training evidence and weights

At least two distinct measured locations on each side of a centre must support its crosswind contrast. The design requires two aligned distal centres at least 96 km from the vent and a radius ratio of at least 1.5. Smooth weights depend on radial distance, bearing, and the uncertainty of the unsampled flanks. An eligible split pools predictive densities and bound probabilities before scoring. [Training thresholds and pooling equations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#training-evidence-and-weights) · [Implementation](../../src/empirical_isopach/models/wrapped_angular/reach.py)

### Results across 38 surveys

| Diagnostic | Original Angular Reach | Early narrow | Smooth narrow |
|---|---:|---:|---:|
| Largest-loop inward bends ≥20° | 10 | 112 | 10 |
| Inward bends ≥45° | 0 | 92 | 0 |
| Outward bends ≥90° | 5 | 85 | 6 |
| Missed measured beds or minima across levels | 1,608 | 1,216 | 1,577 |
| Mean measured distal loss | 1.752 | 1.547 | 1.707 |
| Distal coverage at nominal 95% | 83.0% | 88.9% | 83.9% |

The development review gave the improved shape and the loss of prediction skill equal standing. At St. Helens the revised 1 cm inward turn fell from 83.6° to 12.6°. At Calbuco the 1 cm fork and notch disappeared, with the same 15 of 70 qualifying beds outside. [Full comparison across 38 surveys](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#results-across-38-surveys)

## Mount St. Helens, 18 May 1980

In the early Angular Reach narrow experiment, the most distant 52 measurements were withheld. Measured log loss fell from 4.352 to 2.326 and the 95% intervals covered 40 beds instead of 18. Some distant sections remained underpredicted, even after adding narrow transport. In the current primary reconstruction the 1 cm distal lobe reaches about 440 km and leaves SW379 outside. The older experiment used different contour and prediction settings. [Historical holdout and volume results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#mount-st-helens-18-may-1980) · [Current case](../../eruptions/mount-st-helens-1980/README.md)

### Keeping distal changes out of empty sectors

Early narrow Angular Reach extended the southwest 1 cm line from 9.8 to 38.2 km. Pooling it with original Angular Reach kept the original prediction inside the empty half-circle and retained the 410.9 km northeast lobe. A training holdout can itself create that empty sector. Quadrant coverage at nominal 95% fell from 96.4% to 60.3% in this test. [Pool weights and matched radii](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#keeping-distal-changes-out-of-empty-sectors)

## Catalogue test of the broader resolution

Across 320 refits, localized transport improved measured loss on geographic, quadrant, and distal splits. The average distal loss fell from 1.783 to 1.594. Geological review found lost support at Vesuvius and examples where hidden offshore observations would be underpredicted. The original experiment declined publication. [Full predictive and geological review](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#catalogue-test-of-the-broader-resolution)

## Narrow transport across surveys

Changing the wrapped parent to narrow transport lowered mean measured distal loss from 1.783 to 1.538. Twenty-six of 38 surveys improved. Askja 1875 and the Youngest Toba Tuff lost predictive skill. [Survey and evidence classes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#narrow-transport-across-surveys)

## Run the transport tests

Use fresh output paths and rebuild support from each training complement. Use one BLAS and OpenMP thread per process. [Historical commands and reference data](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#run-the-transport-tests)

~~~sh
tephra-isopachs benchmark --model angular-reach --transport localized-transport \
  --reference eruptions --output localized.csv
tephra-isopachs review mount-st-helens-1980 --model angular-reach \
  --transport narrow-transport --numerics accelerated --output narrow-review
~~~

## Original Angular Reach

The first Angular Reach experiment stretched distances in wide survey gaps to shorten the scale of projected fallout. At Vesuvius in 1631 it shortened the southern 4 cm radius by 14 km and lost the only station within the 16 cm line. It was retained as an experimental method. [Original revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/600da09a47cb6dc519d5946307625c9cbdf429e7) · [Paired scores](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/angular-reach.csv)

## What the model assumes

Original Angular Reach uses at least four distinct training bearings in the unstretched equal-area chart. It considers empty arcs and arcs containing one intermediate bearing. Overlapping angular kernels stretch the physical radius used in the regional mean and covariance by at most a factor of two. The transform preserves radial ordering and fades at the vent and antipode. Fit and predict with the same transform. The observations, local covariance, map coordinates, and integration area retain their physical definitions. [Transform and continuity checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#what-the-model-assumes)

## Development design

Refit both predictors on identical signed training complements. Give prediction and geological review equal weight. Inspect the displayed contour range at all three scales and check the full grid for implausible peaks. The studies below use familiar surveys and document decisions made on development data. [Predeclared comparisons and field omissions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#development-design)

## Vesuvius, December 1631

In the original comparison, southern reach at 4 cm fell from 54.1 to 39.9 km. Three qualifying readings still fell outside 8 cm. At 16 cm the one station inside the former outline was lost. The current case has a separate comparison against transport trend and retains the warning about the weakly constrained southern flank. [Historical plate, directional reaches, and volume checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#vesuvius-december-1631) · [Current Vesuvius case](../../eruptions/vesuvius-1631/README.md)

## Hiding known fallout

Remove wide angular sectors from known circular, single-lobe, and forked deposits. With a 210° deletion around the main axis of the single lobe, the original Angular Reach correction increased missed contour inclusions from 959 to 1,230. A geographically sparse sector can conceal real fallout. The response was also sensitive to whether two nearby bearings were measured on precisely the same ray. [Synthetic layouts and full results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#hiding-known-fallout)

## Reading the maps

The initial 38-case review compared 21 changed surveys at common levels and all three scales. Among the unchanged cases, Tajogaite had good angular coverage and limited radial coverage. The Fuji experiment reduced eastward reach and raised a highly uncertain vent peak. The review kept the wrapped parent as the publication model at the time. [Historical plates and case-by-case review](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#reading-the-maps)

## Prediction across the catalogue

Compared with the historical wrapped parent across 38 surveys, the first Angular Reach fit raised mean measured geographic loss from 1.3572 to 1.3625 and quadrant loss from 1.8269 to 1.8767. Distal loss fell from 1.7825 to 1.7521. A holdout can activate the original rule even when the full survey leaves it inactive. [Complete score table and activation analysis](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#prediction-across-the-catalogue)

## Reproduce the comparison

Use the original data editions at `600da09a` for the 38-survey replay. Select the original Angular Reach and wrapped predictors explicitly. [Original benchmark, contour, and volume commands](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/docs/methods/angular-reach.md#reproduce-the-comparison)

~~~sh
tephra-isopachs benchmark --model wrapped-angular-covariance --model angular-reach \
  --reference eruptions --output reach.csv
tephra-isopachs review vesuvius-1631 --model angular-reach --baseline wrapped-angular-covariance \
  --numerics accelerated --reference eruptions --output reach-review
~~~
