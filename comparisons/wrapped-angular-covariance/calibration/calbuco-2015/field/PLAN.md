# Can existing station descriptions safely place the Calbuco KAL sections?

## Exposure and question

This is a retrospective source check. The [earlier audit](../../../../../data/audits/calbuco-2015/SEARCH_AND_GAPS.md) had already flagged the printed EN02 position and KAL-26 symbol. We have read the papers, seen the station values, checked some nominal WGS84 distances, inspected plotted positions and tried possible matches. We chose the safeguards below after seeing those disagreements, before computing the full sensitivity table. No fit, coordinate repair or new thickness is proposed. A contradiction under a specified reading could exclude that reading. Agreement cannot establish common sampling, bed identity, or independent origin.

Use the [McNamara et al. paper](https://doi.org/10.1007/s00445-019-1270-4), [Romero et al. paper](https://doi.org/10.1016/j.jvolgeores.2016.02.027) and the repository transcriptions from `479240bc6a9e87ee67720184470edac6363d5cc6`, with the SHA-256 digests below. Recover the disputed table position only as a test input. Leave the audit’s blank coordinates blank.

| File relative to `data` | SHA-256 |
|---|---|
| `audits/calbuco-2015/localities.csv` | `02588cf17f91df77302fe0b698dadf2bb6ab4c519defe9e8f8aa561d4a75faef` |
| `sources/calbuco-2015/McNamara-T1.csv` | `0e7c7bfe04af32a1cc03c7c9ae871ccfb040b19299ac60d38817bbf36d850d47` |
| `sources/calbuco-2015/Romero-sections.csv` | `41513a2596dfc971dad896dcae069a24b30f05433aa370f11b5c896ff82829cf` |
| `sources/calbuco-2015/Reckziegel-T1.csv` | `61154b34f54f0722b4111318e9e49a1c496146f1ebe28412785763571ea32fd2` |

## First test, with and without the disputed position

McNamara et al., Table 1 and “Tephra on land”, associate the two Llanquihue cores with a pit EN02, collected later than the KAL sections. The text places the cores 200 m WNW of the pit and describes KAL-12 as about 400 m closer to the vent than the pit. Report distances and initial bearings directly using the printed pit position. Include the separation of the two cores and their distances from KAL-12. Retain the distinction between distance to a section and distance to a shoreline.

Then **discard the pit position**. Let $V,E,C,K$ be the vent, pit, a core and KAL-12. Interpret the text provisionally as horizontal WGS84 geodesic distances in metres, with independent nonnegative allowances $u,v$ on the two approximate statements. The first gives $d(E,C)\le200+u$, the second $d(V,E)-d(V,K)\ge400-v$. Consequently

\[
d(V,C)-d(V,K)\ \ge\ 200-u-v.
\]

This uses no WNW direction. Report the smallest *necessary* sum of allowances from the upper bound on the left, clipped below at zero, and half that sum for equal allowances. Neither paper supplies error limits. Test $u,v\in\{0,50,100,200\}$ m independently. Fifty metres is one possible nearest-hundred convention. These are sensitivities only. The literal 200 m right side applies at zero allowances only. A distance to a different shore point, an average general locality, a route or terrain distance, or using a separate map scale for each statement could invalidate the calculation. Address whether a point in between the two cores would resolve it using a conservative half-separation allowance for a geodesic midpoint. Do not infer a unique mistaken statement.

## Second test, proposed Romero matches

Table 2 gives KAL-18 and KAL-21 distances of 16 and 15 km. Use both orders of all distinct identifiers from the following exploratory set. Inspect distances separately from thickness agreement.

* `R-C1`, `R-C2`, `R-C5` and `R-T1`, `R-T2`, the nearby survey positions and the two 6 May grain stations. A duplicate position is meaningful here.
* `M-KAL-12`, `V-CAL111` and `V-633`, the nearby terrestrial section, another position near C5, and a depth-near alternative for KAL-18.

At a common origin, test both absolute radii and their difference. Give each reported radius the same independent allowance of 0, 0.5 or 1 km, retaining equality. Half a kilometre represents nearest-integer rounding. A passing necessary condition is open, even when all three intervals intersect their targets. In particular it does not assert that a single vent realizes all intersections or that these are independent readings. Treat printed integers as potentially rounded, rather than constraining their difference to be exactly 1 km. A non-horizontal or individually rounded map or road distance need not follow these calculations.

## Geometry and controls for both tests

Use kilometres internally. Include fixed catalog vent $(72.618^\circ W,41.330^\circ S)$ and Romero’s printed $(72^\circ37'W,41^\circ20'S)$ as distinct cases. Around the latter also allow geodesic perturbations of up to 1.2 and 5 km. The first includes half-minute rounding of both coordinates at this latitude. The second is an enlarged stress test. In each case give both exact-as-entered site coordinates and independent printing allowances, 1.2 m for McNamara’s 0.001 minute entries and 7.2 m for the other positions at 0.0001 degree or better. These allowances cover half of the last unit in both coordinates since the length of the straight latitude–longitude interpolation is at most $6450\sqrt{\delta_\phi^2+\cos^2(\phi_{\min})\delta_\lambda^2}$ km using radians, with $\phi_{\min}$ the smallest absolute latitude en route. They say nothing about field accuracy or a typographic error.

For any origin $p$ within $H$ of $p_0$, compare fixed sites $q_1,q_2$. Let $c_i=\|p_0-q_i\|$, $c_{12}=\|q_1-q_2\|$ use 3D Earth-centred coordinates on the ellipsoid, and $c_i'$ use $p$. The squared chord difference is affine in $p$ and

\[
(c'_2)^2-(c'_1)^2\le N=c_2^2-c_1^2+2Hc_{12}.
\]

The sum $c'_1+c'_2$ lies between $L=c_1+c_2-2H>0$ and $U=c_1+c_2+2H$. An upper limit on $c'_2-c'_1$ is $N/L$ for $N\ge0$ or $N/U$ otherwise. To bound $d(p,q_2)-d(p,q_1)$ above, add

\[
\frac{(d(p_0,q_2)+H)^3}{24\cdot6300^2}
\]

and both site allowances. Indeed for a unit-speed WGS84 geodesic of length $g$, the extrinsic curvature is at most $1/6300$ per km because the minimum principal radius exceeds 6300 km. Dotting the tangent with its midpoint value gives at least $1-(s-g/2)^2/(2\cdot6300^2)$, so the chord lies between $g-g^3/(24\cdot6300^2)$ and $g$. Interchange sites for the lower endpoint. Absolute radii use the triangle inequality. Fixed origins may use the actual geodesic difference directly.

Check printed coordinates, direct versus independently evaluated ECEF lengths and nominal and perturbed geodesics. Include a coincident pair, both signs of $N$, invalid $L$, and a perturbed-vent boundary grid at 15° bearings. Compare all guards with at least $10^{-6}$ km extra outward allowance. A failed guard blocks the affected sign. These numerical checks in floating point cannot certify all roundoff. Distinguish them from the real-arithmetic inequalities.

## Figures as a separate consistency check

Record the symbol extents and scale-bar uncertainty in the report, using the Romero manuscript page 42, Figure 1B, and McNamara page 4, Figure 1. Use minimum and maximum Euclidean separations over closed rectangles divided respectively by the longest and shortest scale bars. Conditional on an isotropic, spatially constant scale this checks the implied ranges for KAL-18, KAL-21, DF07, KAL-26, KAL-49 and TLS03, plus the inset KAL-12–EN02 separation. Check a latitude interval as an independent scale diagnostic assuming an upright map. Inspect literal values and allow an additional 0.5 km mismatch for main-map distances. Symbols may be generalized, projection or printing may change scale and approximate locations may have been chosen for legibility. These secondary checks cannot recover geographic coordinates.

Document the search for original positions and any names in other sources separately, with publication, sample, material, and event ambiguities. Preserve all failures and reasons to withhold a join. Keep any separately licensed compilations isolated. Do not copy source maps, tables or workbooks here.
