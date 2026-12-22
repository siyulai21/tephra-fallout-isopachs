# Joint advective settling

**Historical comparison.** Reproduce the retired methods at the [pinned pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f). See the [paired retirement review](model-retirement.md).

**Use for experiments only.** The [settling model](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/src/empirical_isopach/models/settling.py) can turn with distance, recover inner contours and resolve a distal high. It can also put a wide skirt on the wrong flank. Retain [Angular Reach + transport trend](angular-reach.md) for publication and smooth narrow as second choice. Both geological review and held-out prediction must support a change.

## What changes physically

Sum local thicknesses before applying one observation likelihood. The contributions represent effective transport regimes. The observations do not identify phases, wind histories, independent layers or column heights. Different regimes can dominate at different ranges even when each has a fixed mean wind.

Use the [first-passage coordinates and Earth taper](../../src/empirical_isopach/models/README.md#first-passage-to-the-ground), with $x$ the tapered displacement, $r$ the untapered radius, $R=\sqrt{h^2+r^2}$ and $k=\sqrt{|b|^2+s^2}$. A freely transported contribution in cm is

$$
T(x)=\frac{A h(1+kR)}{2\pi\,10^{-5}R^3}\exp(hs-kR+b^Tx).
$$

Here $A$ is the volume in km³ on the untapered plane. Keep one such population so a genuine downwind maximum remains possible. Add two **vent-fed** populations with independent winds. Replace $hs$ by $hk$ and average the drift factor over wind rotations $Q_\phi$ with von Mises concentration $\kappa=12$ and mean angle zero. For $y=xr/(R+h)$ the average is

$$
E_\phi[\exp(y^T Q_\phi b)]
=\frac{I_0(\sqrt{(\kappa+y^Tb)^2+(y_1 b_2-y_2 b_1)^2})}{I_0(\kappa)} .
$$

The wind acts over at most $r^2/(R+h)=R-h$. Hence each vent-fed contribution peaks at the vent, since its exponential factor is at most one and $(1+kR)/R^3$ decreases. This is an empirical near-source modification. For these terms $A$ is a calm reference volume at rate $k$. Integrate the fitted total over Earth to estimate volume. Adding the amplitudes would give the wrong answer.

Add a fourth, freely transported population only with [repeated narrow crosswind contrasts](angular-reach.md#where-narrow-transport-changes-angular-reach) in the training observations. Rotate $x$ counterclockwise by $\gamma(r-300)/(r+300)$ radians with $r$ in km. This turns the plume bearing clockwise for positive angles, preserves the integral on each annulus and leaves other components free to refit. The 300 km pivot and concentration are development choices. A gap, a coastline or one isolated high cannot activate this term. Activation changes the height prior spacing too.

## Fitting and uncertainty

- Fit log cm with the [single wind bed likelihood](../../src/empirical_isopach/models/README.md#frozen-comparison-for-directive-268). Use minima at their reported values, upper limits and intervals as events, and known log variance once. Score held-out minima as exceedance events.
- For $n$ populations use prior heights $H_i$ geometrically spaced from 4 to 60 km. Gaussian penalty centres for $(\log A,\log h,\log s,b_E,b_N)$ are $(0,\log H_i,\log(0.5/H_i),0,0)$ with widths $(5,1.3,1.7,0.3,0.3)$. The optional turning wind has width 1 on each wind coordinate and $\gamma$ has width $\pi/6$ about zero. Centre log scatter on $\log(0.8)$ with width 0.7.
- Also penalize log amplitudes about their mean with width 1.2, heights about zero with scale 100 km and log calm central thickness $\log[A(1+kh)/(2\pi\,10^{-5}h^2)]$ about $\log(60)$ with width 2.3. These assumptions constrain extrapolation without inserting zero-thickness records.
- Use the best converged penalized likelihood from three L-BFGS-B starts. Initial heights span 1–12, 6–60 and 20–200 km. See [initialization and scaling](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/src/empirical_isopach/models/settling.py) for training-only wind starts. Flag any failed start or active bound and retain its fold. The local Gauss–Newton covariance conditions on scatter, mode and support selection. It misses uncertainty between solutions and can understate extrapolation risk.

## Sharing thinning across populations

**Use `advective-settling+vent-taper+shared-thinning` to test suspected upwind overreach.** It contracts the rear with little change in the forward quadrant. It also deepens some underpredictions, especially when sampling hides a real lobe. Retain the [vent taper](#tapering-broad-vent-fed-contributions) as the paired control and keep both publication choices unchanged.

### A directional prior that beds can override

Fit the vent taper on the training rows. Keep its population parameters, turn and scatter fixed. Borrow the soft gap threshold and 3 km core from [Angular Reach](angular-reach.md) and the common inverse-cubic dilution from [Wrapped](../../src/empirical_isopach/models/wrapped_angular/geometry.py). Stretching the entire chart in development lost all three distal 1 cm hits at Calbuco and two 2 cm hits at Mount St. Helens. Instead, apply one multiplier to the summed thickness. This keeps all local population fractions intact. It can only reduce the median.

1. Find the widest circular arc containing at most 5% of distinct off-vent sites in its open interior. Count separate radii on one ray, collapse exact duplicates and require four distinct bearings. Let $w$ be the span, $g$ the outward unit vector at its midpoint (average tied vectors). For $t=\mathrm{clip}(w/120^\circ-1,0,1)$ use $G=t^2(3-2t)$. Thus thinning starts above 120° and reaches full strength at 240°. This generalizes the empty or single-ray gap rule. An all-round survey ending at a shoreline can give $G=0$.
2. Average the three fixed dimensionless drifts $b_i/(k_i+1/h_i)$ to obtain $v$. Add the mean distinct-site unit bearing $m$. If $G=0$, the drift is negligible, or $(v+m)^Tg$ is nonnegative within tolerance, return the pilot unchanged. Otherwise set $u$ to the direction of $(v+m)/|v+m|-g$. This axis balances the pooled fit and survey against the gap. It estimates a direction from the deposit alone.
3. With $q=\sqrt{r^2+c^2}$, $c=3$ km, chart radius limit $R_E$ and antipode-tapered displacement $x$, use

$$
D=3\log\left[1+G(1-c/q)(1-r^2/R_E^2)
\left(\frac{1-x^T u/q}{2}\right)^3\right],\qquad
T_{\rm shared}=T_{\rm taper}\exp(-aD).
$$

The cubic angular weight keeps crosswind loss small. The correction vanishes at the vent and rim and saturates at regional distances. It does not impose a new asymptotic exponential tail. Estimate only $0\le a\le1.5$ with the same weighted bed likelihood and a Gaussian penalty centred on $|v|$ with width $|v|/2$. A zero solution retains the pilot. Flag the upper bound. For positive $a$ append $D^2/(4/|v|^2+\sum_i W_iD_i^2)$ to the log variance using the local mixture curvature $W_i$ with survey weights. This approximation omits pilot–slope covariance and selection uncertainty. The 5% allowance, cubic shape, prior and bounds are development choices. No case or contour has a special setting.

### How much of the rear retreats?

Against [the tapered control](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b49aad0697467f1ca8ac170164122ad07451a01b), the term activates on 27 of 38 complete surveys. Intersect every resolved historical footprint with the ±45° wedges around $-u$ and $u$, including detached patches. Average fractional area reductions over levels within each active eruption and then over eruptions. Across 161 pairs, rear area falls **22.1%**, forward area **0.07%**. These axes come from the estimator. As a separate check across all 38, the mean area fraction in empty survey sectors falls from 8.09% to 7.23%, and that beyond measured reach in occupied sectors from 10.62% to 10.47%.

| Complete surveys | Fixed compass sector and level | Maximum reach in km, taper → shared | Countercheck |
|---|---|---:|---|
| Mount St. Helens 1980 | SW, 1 cm | 17.5 → 13.9 | E 518.2 → 518.1. Beyond 200 km both retain 29/30 at 1 cm and 9/13 at 2 cm. |
| Cerro Hudson | NW, 4 cm | 21.4 → 17.1 | SE remains 157.2. Long tongue and southwest shoulder persist. |
| Vesuvius 1631 | S, 4 cm | 23.2 → 18.4 | W 14.0 → 7.8. The west edge flattens. Southern extrapolation persists. |
| Aso-4 | S, 1 cm | 548.9 → 528.8 | A 249° sparse arc contains thick beds. The fitted strength is only 0.099, yet row 108 still worsens from 14.48 to 11.83 cm against 32 cm. |
| Tajogaite | All levels | Identical | Widest empty arc 13°, sparse arc 50°. Radial truncation alone produces no correction here. |

Review all three map scales with equal standing to prediction. On the fine mesh, vent enclosure holds at 222/223 historical levels, 256/258 extended levels and 114/114 sub-centimetre probes (0.1, 0.25, 0.5 cm). Sets overlap. Mazama still lacks 1024 cm and the supported Enco 128 cm loop misses the vent. Neither fit produces unsupported detached loops. Levels with ≥45° inward turns at 2% perimeter stay at 0, 1 and 8 respectively. Laacher See adds a >20° axis change among elongated pairs. Of the [11 vent-width checks](#did-the-rear-of-the-contour-narrow), only St. Helens 1 cm still widens toward the vent (50.3 → 47.9 km at the vent, 32.0 km a quarter of the way forward). Calbuco retains the distal 1 cm patch and its three qualifying hits beyond 200 km.

### When a real flank is hidden

Freeze the variant after full-survey trials, then refit each training split independently. All 320 paired folds passed numerical checks with 10,461 predictions per model. These reused splits are development evidence. Lower measured negative log predictive density is better. Average folds within eruptions, then eruptions equally.

| Withholding | Loss, taper → shared | 50% coverage | 95% coverage |
|---|---:|---:|---:|
| Geographic blocks | 1.7191 → 1.7375 | 35.2 → 36.0% | 82.6 → 82.5% |
| Quadrants | 2.1767 → 2.2138 | 30.7 → 30.0% | 76.4 → 76.2% |
| Outer quarter | 1.9243 → 1.9273 | 30.3 → 30.3% | 80.9 → 80.5% |

- Historical measured misses rise from 1,088 to 1,095 of 8,633 row–level comparisons, including three additional misses at Shikotsu. Limit and interval conflicts fall from 161 to 160. Among 52 geographically withheld sparse thin locations in 13 eruptions, the eruption-balanced rate of overpredicting by more than twofold falls from 36.1% to 13.4%. The corresponding underprediction rate rises from 34.2% to 44.4%, and mean absolute log error rises from 1.532 to 1.598.
- With the outer quarter hidden, 1 cm hits fall from 455 to 454 of 663 qualifying beds, with 30 thinner inclusions in both fits. Hunga accounts for the loss and has the largest quadrant penalty (+0.634). A marine gap can conceal fallout. St. Helens retains only 3/7 when withheld. At 2 cm both methods cover 340/534 across the catalogue.
- Median-field Earth volumes fall by 0–8.2% (median 1.1%). Grid refinement changes estimates by at most 0.17%. St. Helens falls from 0.933 to 0.929 km³, versus 0.920 by segmented exponential and Weibull and 8.814 by power law on the revised review grid. Hunga still lacks a usable rank band. Keep the tail and coverage warnings. A future test should separate search effort from preservation with independent land and marine transects.

```sh
tephra-isopachs review vesuvius-1631 --model advective-settling+vent-taper+shared-thinning --reference eruptions --output results/shared
tephra-isopachs benchmark --model advective-settling+vent-taper --model advective-settling+vent-taper+shared-thinning --reference eruptions --output shared-pair.csv
```

## Tapering broad vent-fed contributions

**Use `advective-settling+vent-taper` as an optional shape comparison.** A thin line can widen into a circle at the vent without any sharp bend. In the five examples below, the second vent-fed term supplies almost all the thickness at the rear of the affected lines, while narrower transport sets the distal shape. The taper improves that transition. It also weakens some measured flanks and withheld predictions. Retain [the pooled fit](https://github.com/siyulai21/tephra-fallout-isopachs/tree/0251f5174d6adc65eab7fad6985ca17cc435e73f) as `advective-settling`. Neither version changes publication products.

### Conditional fit

1. Fit the [pooled model](#limiting-unsupported-lobes) on the training rows alone. Take $u=b_3/|b_3|$ along the free transport term, $z=h_3(k_3-s_3)$ and $c$ the length of the distinct-site bearing resultant. Set $d=r-x^T u$. This lag is small along the transport direction and largest on the opposite side at a given radius. Tapered coordinates give one value at the antipode. A calm third term needs no correction.
2. For vent terms $i=1,2$ freeze the following from that first fit. The quantile uses all training rows. The two height scales and inverse wind scale prevent a narrow survey alone from collapsing the field.

$$
L_i=\max\{Q_{0.95}(d),h_i/4,h_3,1/|b_3|\},\qquad
g_i=2\,\mathrm{clip}(2c-0.5,0,1)\,
\frac{(h_i-2h_3)_+}{h_i+2h_3}\frac{z}{1+z}.
$$

3. Multiply each vent contribution by $[1+(d/L_i)^2]^{-g_i}$ before summation. This factor is one at the vent, has zero slope there and cannot raise a local thickness at fixed parameters. It leaves balanced surveys ($c\le0.25$) and vent terms with $h_i\le2h_3$ alone. The height ratio is a proxy for breadth. Site coverage can reflect land access, and $u$ is a model direction. Neither establishes wind from field evidence.
4. Refit only log amplitude and log height of terms with $g_i>0$ under the same likelihood, penalties and bounds. Keep all wind parameters, settling ratios, free and turning terms and scatter fixed. Refitting can increase the summed thickness locally. Recompute the full local information with the new fractions, conditional on the taper and scatter. This approximation omits uncertainty in the pilot geometry and the two-stage selection. Check both stages for bounds. A failed conditional fit raises an error. In `support.json`, `settling.vent_taper` reports the direction, km scales and exponents or null for an inactive taper.

We compared alternatives on complete surveys. Adjusting winds during the initial fit lost all nine St. Helens distal 2 cm hits. A tighter scale put Neltume row 8 outside 8 cm. We froze the formula above before opening the paired scores. An exploratory follow-up after scoring let attenuation fade with the squared vertical fraction $h_i^2/(h_i^2+r^2)$ without refitting. That restored a bulb at Pirehueico and increased coarse-grid misses. We discarded it without further holdout selection.

### Did the rear of the contour narrow?

In the equal-area chart measure the first exits from the vent along both normals to $u$ and add them for width. Measure the rear exit along $-u$. To distinguish a bulb from an overall change of size, also cut the vent-containing polygon perpendicular to $u$ at one quarter of its **original maximum forward projection**. Keep that section fixed between fits even on a curving plume. Report the length inside the polygon. This comparison is a visual aid. A change of direction or a second lobe can produce a genuine neck.

| Case and cm | Width at vent, km | Width at quarter span, km | Rear, km |
|---|---:|---:|---:|
| Neltume 8 | 87.4 → 44.3 | 85.7 → 72.3 | 34.0 → 12.0 |
| Mount St. Helens 1980, 1 | 65.8 → 50.3 | 29.5 → 32.0 | 26.4 → 15.5 |
| Pollena 0.25 | 129.6 → 61.6 | 107.6 → 83.3 | 53.3 → 18.4 |
| Pirehueico 0.25 | 126.5 → 81.2 | 94.6 → 115.3 | 45.2 → 25.3 |
| Aniakchak 1931 T1, 0.25 | 58.2 → 44.5 | 48.8 → 49.7 | 24.5 → 14.8 |

Include 0.1 and 0.5 cm at the last three eruptions. Vent width exceeded quarter-span width on 11/11 levels before and 1/11 after. **St. Helens retains a shoulder.** All 11 widths and rear distances shrink even with the axes rotated ±15°. On the original axes the forward first exits grow by 0.1–2.6%. Pirehueico still projects about 690 km east at 0.1 cm, far beyond the roughly 65 km survey. Aniakchak retains an eastern shoulder. Pollena's inner bends remain.

Review all three scales for 38 eruptions. The taper activates in ten complete surveys, including Aira, Cordón Caulle, El Chichón, Kikai and Huilo in addition to the five above. Tajogaite, Hudson, Aso-4 and Vesuvius 1631 retain their previous shapes and limitations. On the [two meshes](#geological-judgment) both fits have zero unsupported detached highs. On the fine grid, vent enclosure stays 222/223 fixed, 256/258 extended and 114/114 thin. Mazama still lacks 1024 cm and Enco's 128 cm high remains displaced. Counts of levels with sharp inward bends stay 0, 1 and 8 respectively. Fixed-level measured misses fall from 1,096 to 1,088 of 8,633 eligible row–level pairs. Thin misses rise from 86 to 87 of 9,396. Empty or beyond-survey area averages 18.7% for both, averaging the 222 paired fixed levels within each eruption first.

### Cost of the shape correction

With all records present, St. Helens keeps 29/30 and 9/13 distal hits at 1 and 2 cm beyond 200 km, including one and zero thinner beds. Southwest 1 cm reach falls from 28 to 17 km and eastern reach stays near 518 km. But row 196 (minimum 2.3 cm) falls from 1.28 to 0.84 cm. Neltume's 14 cm row 8 drops from 10.82 to 8.53 cm. Aniakchak rows 21 and 22 (minima 1 cm) fall from 0.55–0.58 to 0.38–0.39 cm. The [thin controls](#thin-flanks-and-withheld-sites) change little overall, from 0.366 to 0.367 mean absolute log discrepancy.

Both versions pass numerical checks for 38 surveys and 320 common folds each. Recompute the entire pilot and taper per fold. Across 10,461 predictions per model, the [development comparison](#development-comparison) gives the following eruption-weighted measured scores. Lower loss is better. These surveys informed development.

| Holdout | Loss | 50% coverage | 95% coverage |
|---|---:|---:|---:|
| Geographic | 1.706 → 1.719 | 35.1 → 35.2% | 82.6 → 82.6% |
| Quadrants | 2.180 → 2.177 | 30.8 → 30.7% | 76.9 → 76.4% |
| Distal | 1.900 → 1.924 | 30.2 → 30.3% | 80.9 → 80.9% |

Withholding the outer quarter costs one 1 cm hit (456 → 455 of 663) and seven 2 cm hits (347 → 340 of 534), all at Shikotsu. Thinner inclusions stay at 30 and 16. St. Helens keeps 3/7 at 1 cm with no thinner inclusions, but loss rises from 3.283 to 3.854. Distal losses for minima, upper limits and intervals rise from 1.870, 0.503 and 2.954 to 1.883, 0.511 and 2.995. Coverage remains low. These losses preclude a general replacement.

Volume changes extend beyond the named contours. Fine-grid Earth integrals of the median field in km³ fall from 5.91 to 4.78 at Neltume, 0.960 to 0.933 at St. Helens and 0.199 to 0.155 at El Chichón. Neltume's review-grid segmented exponential, power-law and Weibull totals instead rise from 3.23, 43.38 and 3.08 to 3.38, 46.41 and 3.22 km³. Extrapolation dominates some laws. These are sensitivity results with no joint volume interval.

```sh
tephra-isopachs review mocho-neltume --model advective-settling+vent-taper --reference eruptions --output results/taper
tephra-isopachs benchmark --model advective-settling --model advective-settling+vent-taper --reference eruptions --output settling-pair.csv
```

## Limiting unsupported lobes

The experimental `advective-settling` fit now pools winds and tempers displacement. Keep the preceding [joint fit at 59e5e517](https://github.com/siyulai21/tephra-fallout-isopachs/tree/59e5e517e76ac2c63255a8f9758c3a99e948d0ca) as `settling.fit_joint(data, latitude)`. The two versions share populations, observation types, optimizer, starts and the test for a turning wind. Refit each training complement independently. All changes enter the fit before contouring and integration.

1. **Balance clustered bearings.** In the unstretched equal-area chart let $q_i$ be a unit ray to an off-vent training record. Estimate angular density $d_i=\sum_j\exp[12(q_i^Tq_j-1)]$ over off-vent records, counting repeats. Give a vent record the median density. Normalize $d_i^{-0.35}$ to mean one, cap at three and renormalize. Multiply each whole log likelihood and its derivatives by this weight. The cap precedes the final normalization. With only vent observations use equal weights.
2. **Partially pool the first three winds.** Let $v$ be the mean unit ray over distinct off-vent locations, zero for an empty set, and $c=|v|$. For $u_i=b_i/(k_i+1/h_i)$ use penalty residuals $c^2[u_i-(\bar u+v)/2]/0.2$, with $\bar u$ the mean of the three vectors. The scaled drifts stay finite in calm conditions. Concentrated surveys favour a common bearing while balanced surveys have little influence on wind alignment. Site selection can mimic wind. A coastline, preservation bias and an upwind sector can all change $v$. No empty direction supplies a zero thickness.
3. **Control displaced peaks.** For the third contribution $z=h(k-s)$ bounds $\log[T(x)/T(0)]$ from above. Indeed $kR\ge hs+|b|r$, taper can only reduce the maximum drift, and the prefactor decreases with $r$. Penalize $z$ with width $0.75(1+3c^{16})$. This relaxes shrinkage primarily for narrow surveys. Use width 3 when the repeated crosswind test passes. Leave its fourth, turning contribution outside both new wind penalties. Add half the squared norm of all seven residuals to the objective and their Jacobian cross-product to conditional information. Uncertainty ignores the choice of weights and penalties.

The exponents and scales are development choices. On full surveys we tested peak shrinkage, pooling, angular balancing and combinations. Strong height shrinkage degraded thin-flank fits. Uniform displacement shrinkage rounded off the Fuji and Hudson axes. A faster growing penalty still produced detached highs. Broadening the penalty with survey radius increased southern spread at Aso-4. We froze the concentrated-bearing variant before opening its scores on the existing partitions. The catalogue informed development throughout. Independent validation remains open.

### Map comparison against the previous joint fit

On all 38 surveys inspect full, intermediate and proximal frames against the previous joint and published reconstructions. Use the [review protocol](../ADDING_METHOD.md#quantifying-contour-shape) at both mesh densities [described below](#geological-judgment). Keep three overlapping sets separate. The extended set spans the preceding 257 comparison levels and any newly displayed levels. Counts include missing levels in the denominator. A sharp bend is an inward turn of at least 45° at 2% of loop perimeter. An unsupported detached high has no enclosed reading establishing at least the contour thickness.

| Fine mesh | Levels | Vent enclosed, prior → revised | Detached highs without support | Levels with sharp bends | Measured misses |
|---|---:|---:|---:|---:|---:|
| Fixed wrapped | 223 | 221 → 222 | 1 → 0 | 5 → 0 | 1,042 → 1,096 of 8,633 |
| Extended | 258 | 256 → 256 | 2 → 0 | 7 → 1 | 1,138 → 1,182 of 9,350 |
| 0.1, 0.25 and 0.5 cm | 114 | 114 → 114 | 0 → 0 | 43 → 8 | 94 → 86 of 9,396 |

Coarser meshes agree on enclosure, unsupported highs and bends. Fixed-level conflicts with bounds or intervals rise from 144 to 162 on the fine grid. Recurring [convex hull deficits](contour-naturalness.md) of ≥5% fall from 16/183 to 5/184 adjacent fixed levels. Of elongated adjacent pairs, 15/154 still turn at least 10° across 12 eruptions, previously 17/151 across 15. Inspect the 59° change at Askja from 16 to 32 cm. The thin bends remain at Hudson, Mazama and Ilopango.

On 221 fixed levels resolved by both fits, measure the fraction of enclosed area in empty 45° sectors plus area beyond the farthest site within populated sectors. Average levels within each eruption, then weight eruptions equally. This fraction falls from 26.6% to 18.7% on the fine grid, lower in 31/38 cases. This measures extrapolation. It cannot establish where the wind blew or how much fallout crossed an unsurveyed coast.

- **Fewer unsupported extensions.** Southern 1 cm reach falls from 452 to 141 km at Hunga and northern reach from 97 to 23 km at Taupō. The Hudson 4 cm southeast tip retracts from 282 to 157 km, with northwest reach down from 32 to 21 km. Pirehueico loses its unsupported eastern 64 cm island and Tambora loses the separate 32 cm loop. Tambora's outer fan becomes very round, with the largest increase in extrapolated area fraction (+11.6 points).
- **Displaced or lost structure.** Aso-4 shortens southward at 1 cm (1,169 → 549 km) but spreads west (455 → 816 km). Vesuvius 1631 retracts west at 4 cm (24 → 14 km) and also east (60 → 40 km), still extending 23 km south. Tajogaite's coastal sampling limit remains ambiguous. The new 32 cm Cordón Caulle contour encloses the vent. Mazama still lacks 1,024 cm. The extended 128 cm Enco loop now misses the vent while covering all three qualifying measured beds instead of two. It misses the ≥150 cm northeast minimum at row 40 by nearly an order of magnitude.
- **A bend left at An-ei.** The detached 2 cm loop becomes a connected offshore bulge with a narrow waist. Its northeast reach drops from 445 to 199 km. At rows 71 and 72, predicted values fall to 1.00 and 0.62 cm against 2.1 and 3 cm measured. Omitting either row in turn reduces reach to 57 and 54 km respectively. This fit loses real distal information even as the automatic screen clears it.

### Prediction against the previous joint fit

Both fits pass numerical checks for 38 complete surveys and 320 matching folds each. The table follows the [same scoring protocol](#development-comparison), with 10,461 predictions per method across overlapping holdouts. Lower loss is better.

| Measured holdout | Loss, prior → revised | Improved eruptions | 50% coverage | 95% coverage |
|---|---:|---:|---:|---:|
| Geographic | 1.698 → 1.706 | 23/38 | 40.0 → 35.1% | 84.6 → 82.6% |
| Quadrant | 2.192 → 2.180 | 21/37 | 33.2 → 30.8% | 81.6 → 76.9% |
| Outer quarter | 2.028 → 1.900 | 17/38 | 35.6 → 30.2% | 79.8 → 80.9% |

Geographic loss rises by 1.947 at Hunga. Distal gains concentrate at Veiðivötn and Laacher See. Geographic, quadrant and distal losses respectively change by +0.314, +0.150 and −0.270 for minima, −0.003, +0.045 and −0.125 for upper limits and +0.162, −0.215 and −0.316 for intervals.

**What the mean hides.** Pool the 886 outer-quarter measured records once for threshold counts. With all sites available, the 1 cm median covers 596 → 595 of 663 qualifying beds. When withheld it covers 482 → 456 qualifying beds and includes 33 → 30 thinner beds. Askja alone loses 13 hits. At 2 cm withheld hits fall from 371 to 347 of 534 and thinner inclusions from 29 to 16. These counts weight large surveys heavily. They answer a different question from predictive density.

**Mount St. Helens.** With the survey available, the 1 cm line covers 28 → 29 of 30 measured beds ≥1 cm beyond 200 km, with one thinner bed in each fit. Both cover 9/13 at 2 cm with no thinner inclusions and 0/3 at 4 cm. Southwest 1 cm reach shrinks from 41 to 28 km while east reach stays near 518 km. Withholding the outer 52 beds gives 0 → 3 of seven ≥1 cm, with no false positives. Median predicted thickness rises from 0.013 to 0.024 cm against 0.18 cm observed. Loss rises slightly from 3.275 to 3.283. The distal crest is still underestimated.

**Thin flanks.** On the [same six complete-survey controls](#thin-flanks-and-withheld-sites), thin error falls from 0.438 to 0.366, with Ilopango worse (0.54 → 0.59). Thick comparison error rises from 1.298 to 1.328. On the 52 sparse thin locations withheld geographically, overprediction by more than twice the observed value falls from 47.4% to 37.4%, yet absolute log error rises from 1.395 to 1.571. The mean signed log error shifts from +0.081 to −0.479. Faster thinning can go too far.

**Decision.** Keep this as an experimental fit. The revised median Earth integrals span 0.46–1.90 times the published volumes. Mesh refinement changes them by at most 0.17%. Direct volume rises from 315 to 501 km³ at Aso-4 and 1.45 to 3.77 km³ at An-ei. At St. Helens it falls from 1.098 to 0.959 km³, versus 0.943 by segmented exponential, 0.941 by Weibull and 9.938 by power law on the revised field. Hunga still lacks a usable rank band. Neither small numerical errors nor smoother maps justify replacing published estimates. Test directional support against genuinely independent transects, including sparse thick exceptions and marine extensions, before reconsideration.

## Development comparison

This historical comparison covers the single wind and the [first joint model](https://github.com/siyulai21/tephra-fallout-isopachs/pull/288) before wind pooling. The commands run the model at the checked-out revision.

Use the 38 inputs, historical wrapped levels and verified splits at [7f7ed8d1](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f7ed8d1271495856f12df64a043fd0f7432faaf). The control is the regularized single wind at that revision, also available as `settling.fit_single`. We explored alternatives on complete surveys before freezing this candidate for scoring. Two free winds still displaced inner levels. Two vent-fed components alone missed distal highs. Tests of an angular gap deformation on a related variant increased estimated volumes. These are familiar cases, with no independent validation.

Run in fresh destinations at each revision. The review defaults to the published product. Use `--baseline wrapped-angular-covariance` for the archived comparison and `review.support` on the fixed levels visible across the wrapped receipt's three views for matched counts.

```sh
tephra-isopachs benchmark --model advective-settling --reference eruptions --output settling.csv
tephra-isopachs review mount-st-helens-1980 --model advective-settling --reference eruptions --output paired
```

Both versions passed numerical checks on all 38 complete fits and 320 folds, with 10,461 withheld predictions each across overlapping designs. The fourth population activated at Calbuco and Mount St. Helens, and on 14 training complements. Average within folds, then within eruptions, then equally across eligible eruptions. Lower negative log predictive density is better.

| Measured holdout | Single wind | Joint | Improved eruptions | Coverage at 50%, single → joint | Coverage at 95%, single → joint |
|---|---:|---:|---:|---:|---:|
| Geographic | 1.971 | 1.698 | 28/38 | 36.2 → 40.0% | 80.2 → 84.6% |
| Quadrant | 2.277 | 2.192 | 19/37 | 31.0 → 33.2% | 75.7 → 81.6% |
| Outer quarter | 2.425 | 2.028 | 26/38 | 29.9 → 35.6% | 77.5 → 79.8% |

Minimum and interval losses improve on all three designs. Upper-limit loss rises from 0.835 to 0.847 geographically and 0.338 to 0.628 distally, falling from 0.731 to 0.519 by quadrant. Laacher See loses 0.894 geographically and 2.744 distally. Mazama loses 2.343 by quadrant. Coverage still falls well short of nominal.

### Thin flanks and withheld sites

The following controls were selected from observations before fitting. Compute distance on the log scale from each fitted median to the reported value or admissible interval, then average over rows within each case. Thin and thick controls both improve in each case. Thin-side means across cases fall from 2.394 to 0.438 and thick-side means from 2.662 to 1.298. Blank directions supply no wind observation.

| Survey | Thin row IDs | Thick comparisons | Thin error, single → joint | Example in cm, observation → single → joint |
|---|---|---|---:|---|
| Aira–Ōsumi | 26, 45–47 | 17–18 | 2.03 → 0.68 | 26 · 2 → 35.02 → 6.79 |
| Changbaishan B-Tm | 70–71 | 104–105 | 0.67 → 0.00 | 71 · ≤0.64 → 2.46 → 0.30 |
| Ilopango TBJ | 70, 72 | 29, 132 | 2.62 → 0.54 | 72 · 0.35 → 6.21 → 1.02 |
| Laacher See | 4, 104 | 62, 109 | 4.19 → 0.79 | 4 · 0.2–0.3 → 29.66 → 0.49 |
| Mazama | 16, 302 | 206, 297–298 | 2.84 → 0.41 | 302 · 0.50 → 14.79 → 0.83 |
| Shikotsu 1 | 70, 120, 230 | 91–92, 189 | 2.01 → 0.21 | 70 · 15 → 112.52 → 13.74 |

A retrospective check uses [flank contrasts](../../src/empirical_isopach/models/review.py) to group the existing geographic predictions. Select measured locations with at most 10% of off-vent locations within ±45° and thickness at most half the median of ≥5 other measured locations outside that sector within a factor of 1.5 in radius. Average records at a location, then locations per eruption, then eruptions. For 52 locations in 13 eruptions, mean absolute log error falls from 2.112 to 1.395. Predictions above twice the reading rise from 36.5% to 47.4%. The subgroup depends on observed thickness. This is evidence of persistent overprediction on some thin flanks.

### Mount St. Helens 1980

Of 104 measured beds at ≥200 km, 30 reach 1 cm. The single wind covers two, three contributions cover ten, a fourth with zero turn covers 19 and the fitted turn covers 28. These complete-survey fits also cover 0, 9, 2 and 1 thinner beds respectively. With the turn, 9/13 reach 2 cm and 0/3 reach 4 cm in prediction. The model recovers the distal lobe but misses its crest. It predicts 2.17 cm at the 7 cm reading on row 105. The 1 cm southwest reach grows from 7.5 to 41.2 km. At 40 km due southwest, the second vent-fed term supplies 0.91 of 0.95 cm.

**The outer-quarter test fails here.** With 52 beds withheld, both versions miss all seven ≥1 cm. The median of the 52 predictions drops from 0.095 to 0.013 cm against 0.18 cm observed. Loss rises from 2.406 to 3.275 and 95% coverage falls from 80.8% to 67.3%. Geographic loss improves slightly from 1.982 to 1.959. The distal high needs observations to locate it.

### Geological judgment

Inspect [all three scales](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs) alongside the published grids. Use 193 radii and 240 bearings, 720 at Calbuco, Fuji and St. Helens to match primary resolution. Refine both settling versions to 385 radii and twice the bearings. The joint review command uses the finer grid for narrow distal tips and reports the population count and turn in `support.json`. Counts below refer to 223 fixed levels. An unresolved level cannot count as enclosing the vent.

- Resolved levels rise from 184 to 221, and levels enclosing the vent from 161 to 221. Cordón Caulle 32 cm and Mazama 1,024 cm are absent. Detached highs without a qualifying reading fall from four to one, at Pirehueico 64 cm. Missed qualifying observations fall from 1,245 to 1,043 of 8,633 repeated row–level comparisons. Refined grids give 1,245 and 1,042.
- Among adjacent levels with both minor/major ratios below 0.9, 17/151 turn at least 10° across 15 eruptions, against 0/102 for single wind. Some turns are abrupt. The 4 to 8 cm Aso-4 rotation is 64°. Its 1 cm southern reach grows from 721 to 1,169 km. The Aira 4 cm western reach grows from 61 to 65 km despite the improved site fit. Shikotsu’s 8 cm northwest reach contracts from 137 to 48 km.
- At 2% of perimeter, ≥45° inward bends appear on five standard levels, previously zero. Inspect St. Helens 4, Campanian 16, Cordón Caulle 1 and Hunga 1 and 2 cm. Hunga's unsupported southern lobe extends 452 km at 1 cm. The combined [geological screen](contour-naturalness.md) issues no hold. Review of the 257 levels spanning the three fits and wrapped reference finds two more sharply indented levels and a detached Tambora 32 cm high without a qualifying reading. Separately, 43/114 thin levels at 0.1, 0.25 and 0.5 cm have sharp inward bends across 19 eruptions. These counts persist under refinement.
- Direct median Earth volumes range from 0.48 to 2.35 times the published maps. Refinement changes joint volumes by at most 0.52%. Small quadrature errors cannot resolve extrapolation uncertainty. St. Helens gives 1.10 km³ directly, 1.07 by segmented exponential, 1.06 by Weibull and 12.24 by power law with the [same rank selection](wrapped-volume.md). Hunga lacks a usable rank band. Treat these as sensitivity results only.

**Do the new lobes need the data?** A follow-up omission check at Sakurajima An-ei shows why a single count can mislead. The detached northeast 2 cm loop reaches 445 km on the fine grid. Row 71 is its only qualifying observation inside. Omitting 71 leaves a 444 km loop. Omitting 72, a 3 cm reading outside the loop, removes the lobe and reduces northeast reach to 39 km. All three refits including the control pass numerical checks. Treat the high as sensitive to one distant reading.

At Vesuvius 1631 the 4 cm eastern reach grows from 49 to 60 km and the southern reach falls from 27 to 22 km. Its western extension still needs evidence. Taupō’s 1 cm line projects 97 km north beyond the northern stations. Pollena develops a 207 km northeast reach at 2 cm. At Tajogaite the coast cuts the survey short and the joint model misses southern beds. YTT remains overly round. These failures preclude general adoption.

For the subsequent experiment see [limiting unsupported lobes](#limiting-unsupported-lobes).
