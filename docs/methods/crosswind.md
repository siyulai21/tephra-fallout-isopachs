# Crosswind thinning and complete sections

**Earlier experiment.** The [Regional Reach model](regional-flanks.md) retains the transport transition and strengthens rear thinning. Its additional forward-support condition limits activation at survey boundaries. The separate near-vent experiment is off.
These are separate choices. One can thin the base, change what the section constrains,
or allow a pooled unit to have two lobes while leaving its parent field fixed.

## A flank needs a sampled axis

```sh
tephra-isopachs review mount-st-helens-1980 --model angular-reach+crosswind --reference eruptions --output results/flanks
tephra-isopachs benchmark --model angular-reach+gap-thinning --model angular-reach+crosswind --reference eruptions --output results/flanks.csv
```

[Learn bearings](../../src/empirical_isopach/models/wrapped_angular/crosswind.py) clockwise from north in the equal-area chart, on training sites only.
For each half octave starting at R = 3 km, use positions at R to 4R. Weight each by radius times square root of thickness, divided by square root of local angular density.
Use one median log thickness per position, ranges at their geometric centres and minima at threshold. Ceilings protect a bearing without defining an axis.
Require six positions, circular concentration above 0.55 and three positions within 30° of the axis at 2R to 4R. For a hypothetical lobe use sums of membership probabilities for these counts.

Only a gap wider than 90° among **all** bearings at or beyond R that contains a normal to this axis contributes.
Add a smooth log loss from R to 2R, strongest near the normal with a broad backward shoulder. It vanishes at the edges and at every training site.
The axis can turn between bands. A previous loss persists without further steepening when forward support ends. The extra loss saturates at ln 4 and vanishes at the antipode.
Its square adds to new-bed log variance. This is an extrapolation prior. It cannot identify wind, survey effort or a coastline.

Where repeated measured crosswind contrasts already enable narrow transport, align both latent log medians on a smooth weighted blend before pooling.
For thin profiles extend the distal transition from 96–192 to 96–384 km. Limit narrow-model excess off centre over 10–30° and retain disagreement in new-bed variance.
Apply the existing gap bound to this blend before flank loss. This separate change targets the thin shoulder at Mount St. Helens.

## What a complete section measures

```sh
tephra-isopachs joint vesuvius-pollena-472 --phases 472_PRIM 472_ASH --exclude DV472-146-E --from-sections --crosswind --output results/pollena-stack
```

First audit the target and disjointness under the [section rules](../NEW_ERUPTION.md#section-completeness).
[Reduce before assignment](../../src/empirical_isopach/core/sections.py). A complete 10 cm A and 5 cm B section measures 15 cm, even if C and D erupted elsewhere.
A partial exposure with the same intact beds provides a 15 cm minimum. Neither reading measures zero C or D.
Add bounds in cm within one SectionID only. A ceiling adds no positive lower endpoint and a minimum has no finite upper endpoint.
A partial or unresolved stack contributes at most a minimum. Retain verified totals and, by default, the [assumption for a lone undifferentiated bed](joint-phases.md) of unknown coverage.
Use `--no-undifferentiated-as-total` to remove that assumption. Explicitly partial coverage takes precedence. Excluding a component invalidates closure.
Never add an accompanying total again. The section report lists the source rows, assumptions and unbounded omissions.

Fit one sequence field. At an exactly measured complete section, condition composition on 10/15 and 5/15 even if the regional prediction is 20 cm.
Unnamed beds participate in the denominator. Other phase readings keep their cm likelihood conditional on the predicted field.
This two-stage estimate omits joint uncertainty. This prototype uses the [historical survey point convention](reported-minimum-fitting.md).
Among 26 registers on bdcad3a3, 712 of 3,722 sections are complete, 493 have exact totals and 150 of those have multiple beds.
At Pollena, four spatial folds holding the same training-only section field fixed gave 74/114 measured phase readings within a factor of two with local denominators versus 73/114 without. Both satisfied 33/63 minima. The latter failures matter.

## Two lobes without invented labels

```sh
tephra-isopachs joint mazama --phases BAB LPU DAB UPU CIA --fixed-total \
  --sequence-fit eruptions/mazama/results/angular-reach+regional-flanks --sequence-input mazama \
  --split-lobes LPU 67.5 ELPU NLPU --output results/mazama-pair
```

This example locks the current published sequence. To recover the previous gap-only parent, use the [earlier edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b792e3cea973597f99f1ccfe86d644686d669498/eruptions/mazama/results/angular-reach+gap-thinning) with its matching input. For a new section-based parent replace both sequence options and `--fixed-total` with `--from-sections`.
Use `--crosswind` only for newly fitted fields. The split itself always uses separate flank priors.
Specify the pooled unit, bisector in degrees, then the clockwise and counterclockwise names.
The [two-branch hypothesis](fixed-fractions.md) fits one bounded contrast on the pooled unit. Its smooth kernels give fractional membership at each pooled reading.
[Adjust branch logits](../../src/empirical_isopach/models/lobes.py) and normalize across all units. Score with `observed_logs`, which recombines the adjusted branches.
Review `recombined.png` and every phase. Neither branch inherits measured witnesses. Both remain withheld as individual empirical fields.

On the earlier **expanded** Mazama sequence (102.637 km³), holding the parent fixed shortened 0.1 cm reach from 351 to 300 km at 315° for the northern branch and 223 to 202 km at 225° for the eastern branch.
The corresponding 1 cm reaches fell from 96 to 84 and 78 to 68 km. Both retained single loops and no ≥45° inward bends at the 2% scale.
The recombined unit still has six such bends. Upper pumice grew from 137 to 177 km toward 225° at 0.1 cm. Redistribution is a real cost.
In four geographic folds the summed prediction stayed within a factor of two for 40/97 exact lower-pumice readings. There are no confirmed complete sections here.
Changing the expanded parent as well worsened mean absolute log error on 46 whole-bed points from 1.146 to 1.198. Prefer testing the split on a fixed parent.

## Development decision

Across 48 principal inputs and 516 levels, ≥45° inward bends at 2% fell from four to zero. At 5%, ≥90° outward turns increased from 63 to 65.
St. Helens retained a 440 km 1 cm reach and a separate high. Calbuco retained shallower turns. The Osumi and Tajogaite all-site fields were unchanged.
No 1 cm classification changed at 5,788 in-sample positions. That is a preservation check only.

The seven targeted controls were Mazama, Osumi, Tajogaite, St. Helens, Spurr, Vesuvius 1631 and Calbuco.
On 59 signed folds, averaging eligible folds within eruptions then eruptions equally, measured log loss worsened in all three designs.
Geographic loss rose 1.407 → 1.422, quadrant 1.877 → 1.924 and distal 1.648 → 1.672. Corresponding candidate 95% coverage was 94.9%, 87.1% and 91.8%.
At St. Helens the transport change raised distal loss from 2.326 to 2.473. These comparisons include development cases and cannot establish independent skill.
Keep both the prediction and [visual review](../ADDING_METHOD.md) requirements. Withhold a general replacement.

The catalogue replay used 409 nonempty splits (12,917 test placements with repeats). The 245 splits with an active change were refitted.
The rest reuse the identical predictive law. Equal-case measured log loss on the **principal inputs** was as follows (parent → candidate).

| Register available | Geographic | Quadrant | Distal |
| --- | --- | --- | --- |
| Yes, 26 eruptions | 1.3254 → 1.3312 | 1.8642 → 1.8736 | 1.3933 → 1.3955 |
| No, 22 eruptions | 1.4121 → 1.4339 | 1.9053 → 1.9376 | 1.7224 → 1.7289 |
| All eligible | 1.3669 → 1.3804 | 1.8843 → 1.9049 | 1.5507 → 1.5550 |

Only 46, 45 and 46 cases respectively have eligible measured scores. Other bounds retain separate scores.
The first group can still have a single unit as its principal target. Screen each new section-based parent and each component again.
For example, at Kikai–Akahoya (`--phases A0 A1 A2 A3 A4a A4b D --from-sections --crosswind`), the 4 and 8 cm total contours have sharp inward turns.
Ten of eleven phase flags coincide with a strong turn on the parent contour through the flagged point (≥45° within one 2% perimeter step).
Changing the allocation alone may preserve that feature. This diagnostic is exploratory.
