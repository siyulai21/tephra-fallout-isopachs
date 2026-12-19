# What was checked separately?

Four bounded readings for the [distal comparison](PLAN.md) started from `24e9d95317c3ce30685e9559d4566783a4ee9435`. Each reader received the [review guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md), a question and specified evidence in a fresh context, recorded a design and saved a first answer before comparison. The director knew the earlier results. All readers shared sources or model assumptions with the study. These checks establish arithmetic or interpretation, leaving independent field validation open.

## Membership and observation type

**Request.** Count training, test, excluded and pseudo rows for each survey. Check the WGS84 upper distance quartile, declared links, coordinate overlap and reported qualifiers against the archived split. Require exact agreement. Use the catalogue, registry, accepted and reported tables, validation rules, masks and only membership and type from the held-out tables. No forecast comparison. Nine minutes, one thread.

**Reading and comparison.** Of 4,450 registered rows, eight were pseudo rows. The 4,442 remaining rows divide into 3,294 training, 25 excluded from training and test, and 1,123 test records. The archive's 901 test points comprise 848 measurements and 53 minima. There are 115 intervals and 107 upper limits. No exact coordinates, row IDs, nonempty evidence IDs or declared link groups cross sides within a survey. The 13 linked B-Tm rows are all in training. Locations can recur across different eruption targets. Common sources and nearby stations remain possible dependencies.

The reader matched every test group by ellipsoidal distance and checked the exclusions against the archive. The director compared all 35 count vectors and reran the full projected buffer and partition rules, including order. For every one of the 1,123 distal and 18 matched geographic targets, all three [perturbations](REPLAY.md#recompute-from-the-observations) left its complete ordered training data and test membership unchanged. The paired tests condition on the published sampling and site selection.

## Area and thickness

**Request.** Given the proposed transformation, test exact mass preservation over a finite Earth and seek a failure. Use only the area and contour code, median grid interpolation and volume guide. No fits or field observations. Six minutes, one thread.

**Reading and comparison.** The reader established the no-plateau condition, showed why a tie at the thin level undercounts mass and gave a [counterexample to validation by visited sites](CHECKS.md#a-survey-can-favour-the-worse-volume). Independent rank and horizontal slice integrals agreed within $1.3\times10^{-12}$ cm km² on a disk. The director recovered the integral difference $1.48142247$ cm km² analytically and checked the plateau rule, including the periodic seam, in the manufactured tests.

## Two reconstructed surveys

**Request.** Without seeing the new scores, use the [design](PLAN.md), accepted inputs, archived masks and training grids for B-Tm and Novarupta. Check the screen, anchor, last rate, interpolation, area rank, counts, agreement with bounds and sign of loss differences. Allow shared training grids, contour and fitting routines. Require survey means within 0.001 natural log units. Ten minutes, one thread, 90 CPU seconds.

**Reading and comparison.** The reader saw the native medians in the supplied packet metadata. After independent projection and interpolation, summing signed squared crossing radii over bearing gave differences of +0.947300 at Novarupta and −0.000192 at B-Tm. Both agreed with the director within 0.000001. Native sites and higher angular order preserved win counts. Both methods missed the one Novarupta minimum. Each covered six of seven upper constraints and six of nine intervals at B-Tm. At B-Tm removing input row 57, Pashikurunuma, from scoring changes the sign to +0.000052. The director reproduced the deletion. Neither value approaches the practical threshold.

## Documentary quantities

**Request.** Use only the public [Tsukui paper](ANEI.md#reading-the-evidence) matching the recorded SHA-256. Read Appendix entries 5, 8, 11, 15 and 21 against the figure and Japanese text, resolve quantities, units and alternative readings, and flag any material mismatch. No repository table or score. Seven minutes, one thread.

**Reading and comparison.** The reader recovered the five mapped quantities. In particular the Akechi conversion allows 0.03274–0.03820 cm using conventional units. The director checked the original pages, the written unit at Murotsu against the text and the Akechi calculation. [Retain the field entries with qualifications](ANEI.md). No separate field source was discovered.

## Informed critique of the computation

A fifth reader reviewed code, plans and draft explanations without the results tables. A numerical counterexample separates the exact rank argument from its implementation. On a disk of radius 2 with four bearings, let natural log thickness be 1 at the centre and alternate 0, −1, 0, −1 at radii 1 and 2. No cell is flat. Angular orders 4 and 8 nevertheless miss a thin trough. Both assign the whole disk to the superlevels at −0.991 and −0.995. The director reproduced that result and resolved distinct ranks at order 16. The [replay](REPLAY.md) now checks the order of distinct outer site predictions and prints the design's numerical warnings. The study reports numerical approximations. Agreement between two quadrature orders cannot prove exact mass preservation. The critique also prompted an explicit description of the matched geographic perturbations.

## First answers

Local working notes and the retrieved article stay outside Git. The digests identify the readings if the workspace is retained. Use the study, source locators and replay instructions above to repeat the checks independently.

| Reading | First answer SHA-256 |
|---|---|
| Membership | `8aa626feccb9f8206de5b934bdb63c01302380a6e700a861e75677045f85e5ec` |
| Area | `1120dd9b2cd7cfd1359d9cab655384ef28654ec1b886f8744deabb647ed1728a` |
| Forecasts | `9ceab11a7882283e79bee3919a6a43ed5dbafd9eb2d86e81bdaf8b29a68983eb` |
| Documents | `e3fb8e6946ec47ec83fcfdf3895947ea73e44e1fb21fb89cf415c5faf47812c5` |
| Informed critique | `c86876500ab7661a076b08430ddaa66afead6a099dee76d007d96800908e472c` |
