# Known beds without individual maps

This development option extends the [joint section likelihood](section-evidence.md#conditional-fit).

Run `tephra-isopachs sections okmok-ii --known-beds --output results/okmok-known` in a new directory.
The [conditional reconstruction](../../src/empirical_isopach/joint_sps/known.py) starts with the published primary fit.
The switch leaves publication and the single field unchanged. Read `update.sparse` in `fields.json`
for scope, labels, deferred correlations, local bounds, the fitted contribution and the remaining
shortfall. Only the listed spatial components have volumes. A local reservation is a diagnostic
at a logged section. Do not integrate it, add it to another estimate or score it as prediction.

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

On the 49 primary joint cases at `85db8d62`, rebuild all eligibility and fits within
each [position split](../../src/empirical_isopach/joint_sps/surveys.py). Use 289 × 480
nodes for full fits and 161 × 240 for training folds. Score [distance to the reported
interval](../../src/empirical_isopach/joint_sps/validation.py) on common predictions.
Each distal test overlaps the spatial experiment. These cases informed development.

| Paired targets | Count | Published mean absolute log error | Conditional |
| --- | ---: | ---: | ---: |
| Sections, spatial blocks | 5,989 | 0.5982 | 0.5877 |
| Sections, distal quarter | 1,579 | 1.1061 | 1.0898 |
| Resolved packages, spatial blocks | 5,431 | 0.7865 | 0.7865 |
| Resolved packages, distal quarter | 911 | 0.7070 | 0.7068 |

Both models lack a joint prediction for 326 of 6,315 spatial section targets. The gains
concentrate in Makushin Valley and Okmok II. Section upper-limit error increased by
less than 0.001 in each design. A trial moving all components harmed Kelud and Laacher
See. Circular pools scored better overall but overextended on the flanks. The retained
candidate added no individual loop failures or extra aggregate turn flags at 1, 2 or
5 percent of perimeter across displayed levels plus 0.1, 0.25 and 0.5 cm probes.

Two cases support a new conditional pool. At Okmok II the A1+A2 term adds 0.610 km³ to
0.264 km³. At OK-A01 the joint predicts 60.18 cm against 114–116 cm. At OK-A09 the pool
predicts 2.69 cm against a 0.4 cm ceiling. Sunset Crater adds 0.00887 km³ for B23, B34
and B45. Holding other maps fixed and deleting one pool location at a time gives additions
of 0.406–0.642 and 0.00353–0.00995 km³ respectively. These are sensitivity ranges.
The northern reach at Okmok and the eastern flank at Sunset Crater have little direct
support. Whole-eruption volumes remain uncertain.
