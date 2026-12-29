# Known beds without individual maps

This is the default for published joint SPS. It extends the [joint section likelihood](section-evidence.md#conditional-fit).

Run `tephra-isopachs sections okmok-ii --output results/okmok-known` in a new directory.
The [conditional reconstruction](../../src/empirical_isopach/joint_sps/known.py) starts from the section fit.
The single field stays unchanged. Read `update.joint.sparse` in the exported `fields.json`
or `update.sparse` in a published phase packet
for scope, labels, deferred correlations, local bounds, the fitted contribution and the remaining
shortfall. Only the listed spatial components have volumes. A local reservation is a diagnostic
at a logged section. Do not integrate it, add it to another estimate or score it as prediction.

## How to read the published sum

| Label | What contributes |
| --- | --- |
| Conditional pool of sparse phases | A single uncertain field for the listed beds, alongside independently mapped packages. There is no general excess field. |
| Unassigned excess with sparse beds | The excess can carry the named sparse contributions plus other unresolved ash. Never add those beds again. |
| Unassigned excess only | No distinct sparse bed was linked to this field. Its origin is unresolved. |
| Subtotal with missing phases | The named maps exclude known local beds with insufficient spatial evidence. |
| Mapped phases only | No other field is supported. The mapped sum can still omit fallout. |

The flags describe **what was fitted**. The data cannot establish a geologically pure
residual. The map lists alternative classifications separately. Its bed download
identifies the additional role of each sparse reading. No phase volume follows
from a local reserve or from the difference between joint and single-field volumes.

Each publication and each withheld fold starts again from its own register.
[Package selection](../../src/empirical_isopach/joint_sps/templates.py) tests individual
beds before grouped packages. An individual fit needs at least eight distinct positive
locations spanning two dimensions and more than one radius, a usable SPS shape and
an admissible terminal law. A newly supported field leaves the sparse inventory before
the remainder or pool is fitted. The remaining labels, location budgets and excess
support are recomputed from scratch. If all beds become individually mappable, the pool disappears.
The current register determines eligibility on each fit.

For example, withholding geographic block 2 at Okmok II leaves B1 and C2 in the pool
with A1 and A2. Restoring those ten positions returns B1 and C2 to their own maps.
At Ilopango TBJ the same test moves B out of the excess field. Removing block 1 at
El Chichón puts C in a conditional pool that disappears when C can be mapped again.
These checks use the full publication resolution and test reassignment only.

## Which readings count

Determine mapped owners from training data. A pooled owner
covers all its constituents. Require certain attribution and evidence of disjointness in
a common log or an explicit [stratigraphic link](../../src/empirical_isopach/joint_sps/surveys.py).
These links use the distinct numbered or lettered units in the registered source rows
(Nicholson at Aniakchak, Naranjo et al. at Hudson, the Laacher See subdivisions, Young
at Mazama, Wulf et al. at Middle Pumice, Rawson et al. at Neltume and Sigurdsson & Carey
at Tambora). Existing nomenclature exclusions take precedence. In particular, summing historical
T2 with modern Ilopango units could count the same material twice. Those readings still inform
their sections. Inspect `unresolved` before interpreting any sum as complete.

Add disjoint endpoints in cm within each log. An upper limit provides no positive floor.
Allow a finite ceiling for a pool observed in full. In a complete stack that logs only
some constituents, subtract the lower endpoints of the other mapped packages from the
upper total. Leave room for uncorrelated fallout. A partial stack missing constituents
has no such ceiling. Keep different visits separate.

## With a fitted remainder R

R can already contain an unmapped B. Reserve at least
its local lower endpoint b using max(R,b) in the complete-section budget. Score a direct
floor on R and retain survival scores for minima. If A+B and a distinct C are logged,
protect R ≥ C and A+R ≥ (A+B)+C together. The original cap on A still applies. Share
package and section weights at a location. Keep resolved maps fixed. Refit R only when
a floor is undershot. Require a decrease in squared positive log shortfalls, the usual
projected objective and geometry checks, and no increase in finite budget risk without
a common rescaling. The map can still miss a site. Report the shortfall explicitly.

## Without R

The known contribution consumes room even with no map. Include the
observed floor as a fixed contribution to the ceiling when updating the resolved
packages. A separate *conditional* pool needs at least three non-collinear positive
positions and finite upper information. With less evidence keep the mapped subtotal
and site budgets. There is no implied zero and no inferred area from a lone exposure.

The sparse family uses the linear SPS distance with an orthogonal flank term.
In equal-area coordinates x, let q = (√(1+|v|²) |x| − v·x) / L. The vent is a focus.
The core is exp(p − q) cm. Its area at q is π L² q² √(1+|v|²). The mean unit vector
m of n distinct positive nonvent bearings gives a regularization centre
v₀ = m / √(1+1/n−|m|²). Use independent unit Gaussian penalties on the drift displacement
scaled by √(1+|v₀|²), on log semimajor e-fold length (centre half the median nonzero
positive radius, SD 0.7), and on p (centre median detected log endpoint plus two, SD 2).
Optimize the robust measurement and censored event loss, complete-section overflow
above that already incurred and the usual soft total volume prior. These assumptions
substitute for missing geometry. They cannot identify separate axes or separate volumes.

At the largest fitted q of the positive positions, continue with the segmented exponential
in √area. The final map and volume use the same numerically integrated join and Earth
limit. Refuse a join that reaches the Earth rim. Add the pool once. This component has
no independent thin-side support claim. Keep it distinct from a general excess field.

## Development check

On the 49 primary joint cases at `32b67ad8`, rebuild all eligibility and fits within
each [position split](../../src/empirical_isopach/joint_sps/surveys.py). Use 289 × 480
nodes for full fits and 161 × 240 for training folds. Score [distance to the reported
interval](../../src/empirical_isopach/joint_sps/validation.py) on common predictions.
Each distal test overlaps the spatial experiment. These cases informed development.

| Paired targets | Count | Previous mean absolute log error | New primary fit |
| --- | ---: | ---: | ---: |
| Sections, spatial blocks | 5,999 | 0.6015 | 0.5910 |
| Sections, distal quarter | 1,581 | 1.1074 | 1.0910 |
| Resolved packages, spatial blocks | 5,431 | 0.7868 | 0.7868 |
| Resolved packages, distal quarter | 911 | 0.7065 | 0.7063 |

Both models lack a joint prediction for 326 of 6,325 spatial section targets. The gains
concentrate in Makushin Valley and Okmok II. Section upper-limit error increased by
less than 0.001 in each design. A trial moving all components harmed Kelud and Laacher
See. Circular pools scored better overall but overextended on the flanks. The primary
fit added no individual loop failures or extra aggregate turn flags at 1, 2 or
5 percent of perimeter. All 1,706 individual levels (including 0.1, 0.25 and 0.5 cm
probes) formed one vent-enclosing loop each.

Two cases support a new conditional pool. At Okmok II the A1+A2 term adds 0.610 km³ to
0.264 km³. At OK-A01 the joint predicts 60.18 cm against 114–116 cm. At OK-A09 the pool
predicts 2.69 cm against a 0.4 cm ceiling. Sunset Crater adds 0.00887 km³ for B23, B34
and B45. Holding other maps fixed and deleting one pool location at a time gives additions
of 0.406–0.642 and 0.00353–0.00995 km³ respectively. These are sensitivity ranges.
The northern reach at Okmok and the eastern flank at Sunset Crater have little direct
support. Whole-eruption volumes remain uncertain.

Halving and doubling the prior centre for length gives 0.502–0.740 km³ for Okmok
and 0.00807–0.01148 km³ for Sunset Crater. Centring the drift prior at zero
rotates the Sunset Crater axis from 102° to 343° and gives 0.0621 km³.
At Okmok 57.6% of the pool lies beyond the farthest positive A reading, though
only 4.4% is beyond the segmented join. A small extrapolated fraction in area
rank need not mean strong spatial support. Treat both pools as conditional.

Removing Okmok and Makushin Valley from the paired section comparison gives
0.59381 → 0.59385 on spatial blocks and 1.09744 → 1.09727 on the distal test.
The major gain at Makushin occurs in folds where the remainder could no
longer be resolved. The full fit there retains the shared remainder.
